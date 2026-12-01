/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "velox/exec/ExchangeRowFilter.h"

#include <folly/testing/TestUtil.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "velox/exec/Exchange.h"
#include "velox/exec/ExchangeSource.h"
#include "velox/exec/FileExchangeSink.h"
#include "velox/exec/FileExchangeSource.h"
#include "velox/exec/Task.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/SerializedPageUtil.h"
#include "velox/exec/tests/utils/TaskMonitor.h"

namespace facebook::velox::exec::test {
namespace {

constexpr int32_t kNumPages = 3;
constexpr int32_t kRowsPerPage = 100;
constexpr int32_t kNumKeys = 7;

// Serves kNumPages pages of kRowsPerPage rows (c0 = page * kRowsPerPage +
// row, k = row % kNumKeys) for a remote task id of the form
// "filtered://<serde>/<kind>/<numParts>/<part>", where kind is 'row' or
// 'key'. Each page gets the filter of part <part> of <numParts>.
class FilteredPageSource : public ExchangeSource {
 public:
  FilteredPageSource(
      const std::string& taskId,
      int destination,
      std::shared_ptr<ExchangeQueue> queue,
      memory::MemoryPool* pool)
      : ExchangeSource(taskId, destination, std::move(queue), pool) {}

  static std::shared_ptr<ExchangeSource> create(
      const std::string& taskId,
      int destination,
      std::shared_ptr<ExchangeQueue> queue,
      memory::MemoryPool* pool) {
    if (taskId.rfind("filtered://", 0) != 0) {
      return nullptr;
    }
    return std::make_shared<FilteredPageSource>(
        taskId, destination, std::move(queue), pool);
  }

  bool shouldRequestLocked() override {
    return !atEnd_ && !requestPending_.exchange(true);
  }

  folly::SemiFuture<Response> request(
      uint32_t /*maxBytes*/,
      std::chrono::microseconds /*maxWait*/) override {
    std::vector<std::string> fields;
    folly::split('/', remoteTaskId_.substr(strlen("filtered://")), fields);
    VELOX_CHECK_EQ(fields.size(), 4);
    const auto& serdeKind = fields[0];
    const bool byKey = fields[1] == "key";
    const auto numParts = folly::to<int32_t>(fields[2]);
    const auto part = folly::to<int32_t>(fields[3]);

    int64_t numBytes{0};
    std::vector<std::unique_ptr<SerializedPageBase>> pages;
    for (auto i = 0; i < kNumPages; ++i) {
      auto page = toSerializedPage(
          makePage(i),
          serdeKind,
          DefaultOutputBufferManager::getInstanceRef(),
          pool_.get());
      if (byKey) {
        page->setRowFilter(
            std::make_shared<KeyHashPartFilter>(
                std::vector<column_index_t>{1}, 17, numParts, part));
      } else {
        page->setRowFilter(
            std::make_shared<RowPartFilter>(i * 31, numParts, part));
      }
      numBytes += static_cast<int64_t>(page->size());
      pages.push_back(std::move(page));
    }
    std::vector<ContinuePromise> promises;
    {
      std::lock_guard<std::mutex> l(queue_->mutex());
      for (auto& page : pages) {
        queue_->enqueueLocked(std::move(page), promises);
      }
      queue_->enqueueLocked(nullptr, promises);
      atEnd_ = true;
      requestPending_ = false;
    }
    for (auto& promise : promises) {
      promise.setValue();
    }
    return folly::makeSemiFuture(Response{numBytes, true, {}});
  }

  folly::SemiFuture<Response> requestDataSizes(
      std::chrono::microseconds /*maxWait*/) override {
    requestPending_ = false;
    return folly::makeSemiFuture(Response{0, atEnd_, {atEnd_ ? 0 : 1 << 20}});
  }

  void close() override {}

  folly::F14FastMap<std::string, int64_t> stats() const override {
    return {};
  }

 private:
  RowVectorPtr makePage(int32_t pageIndex) {
    auto* pool = pool_.get();
    auto values =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), kRowsPerPage, pool);
    auto keys =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), kRowsPerPage, pool);
    for (auto row = 0; row < kRowsPerPage; ++row) {
      values->set(row, pageIndex * kRowsPerPage + row);
      keys->set(row, row % kNumKeys);
    }
    return std::make_shared<RowVector>(
        pool,
        ROW({"c0", "k"}, BIGINT()),
        nullptr,
        kRowsPerPage,
        std::vector<VectorPtr>{values, keys});
  }
};

class ExchangeRowFilterTest : public OperatorTestBase {
 protected:
  void SetUp() override {
    OperatorTestBase::SetUp();
    ExchangeSource::factories().clear();
    ExchangeSource::registerFactory(FilteredPageSource::create);
    ExchangeSource::registerFactory(FileExchangeSourceFactory::toFactory());
  }

  // Reads one remote task through an Exchange and returns the values of c0
  // and k, in order of arrival.
  std::vector<std::pair<int64_t, int64_t>> read(
      const std::string& serdeKind,
      const std::string& remoteTaskId) {
    return read(serdeKind, std::vector<std::string>{remoteTaskId});
  }

  // Reads 'remoteTaskIds' through one Exchange.
  std::vector<std::pair<int64_t, int64_t>> read(
      const std::string& serdeKind,
      const std::vector<std::string>& remoteTaskIds) {
    core::PlanNodeId exchangeId;
    const auto plan = PlanBuilder()
                          .exchange(ROW({"c0", "k"}, BIGINT()), serdeKind)
                          .capturePlanNodeId(exchangeId)
                          .planNode();
    std::vector<std::pair<int64_t, int64_t>> rows;
    std::mutex mutex;
    auto task = Task::create(
        fmt::format("reader-{}", ++numReaders_),
        core::PlanFragment{plan},
        0,
        core::QueryCtx::create(executor_.get()),
        Task::ExecutionMode::kParallel,
        [&](const RowVectorPtr& data, bool /*drained*/, ContinueFuture*) {
          if (data != nullptr) {
            std::lock_guard<std::mutex> l(mutex);
            for (auto i = 0; i < data->size(); ++i) {
              rows.emplace_back(
                  data->childAt(0)->as<SimpleVector<int64_t>>()->valueAt(i),
                  data->childAt(1)->as<SimpleVector<int64_t>>()->valueAt(i));
            }
          }
          return BlockingReason::kNotBlocked;
        });
    task->start(1);
    for (const auto& remoteTaskId : remoteTaskIds) {
      task->addSplit(
          exchangeId,
          exec::Split(std::make_shared<RemoteConnectorSplit>(remoteTaskId)));
    }
    task->noMoreSplits(exchangeId);
    EXPECT_TRUE(TaskMonitor::waitForCompletion(*task));
    return rows;
  }

  int32_t numReaders_{0};
};

TEST_F(ExchangeRowFilterTest, rowPartFilter) {
  const auto data = makeRowVector(
      {makeFlatVector<int64_t>(10, [](auto row) { return row; })});
  const auto selected = [&](uint64_t pageHash,
                            int32_t numParts,
                            int32_t part,
                            int64_t firstRowInPage) {
    SelectivityVector rows(data->size());
    RowPartFilter(pageHash, numParts, part)
        .apply(*data, 0, data->size(), firstRowInPage, rows);
    std::vector<vector_size_t> result;
    rows.applyToSelected(
        [&](auto row) { result.push_back(static_cast<vector_size_t>(row)); });
    return result;
  };
  EXPECT_THAT(selected(0, 3, 0, 0), testing::ElementsAre(0, 3, 6, 9));
  EXPECT_THAT(selected(1, 3, 0, 0), testing::ElementsAre(2, 5, 8));
  // Rows are numbered within the page, not within the batch.
  EXPECT_THAT(selected(0, 3, 0, 1), testing::ElementsAre(2, 5, 8));
  // Part i of N is parts i and i + N of 2N.
  std::vector<vector_size_t> halves = selected(5, 4, 1, 0);
  const auto upper = selected(5, 4, 3, 0);
  halves.insert(halves.end(), upper.begin(), upper.end());
  std::sort(halves.begin(), halves.end());
  EXPECT_EQ(halves, selected(5, 2, 1, 0));
}

TEST_F(ExchangeRowFilterTest, keyHashPartFilter) {
  const auto data = makeRowVector(
      {makeFlatVector<int64_t>(1'000, [](auto row) { return row; }),
       makeFlatVector<int64_t>(1'000, [](auto row) { return row % 50; })});
  constexpr int32_t kNumParts = 4;
  std::vector<int32_t> partOfKey(50, -1);
  int32_t numSelected{0};
  for (auto part = 0; part < kNumParts; ++part) {
    SelectivityVector rows(data->size());
    KeyHashPartFilter({1}, 17, kNumParts, part)
        .apply(*data, 0, data->size(), 0, rows);
    numSelected += rows.countSelected();
    rows.applyToSelected([&](auto row) {
      const auto key = row % 50;
      // Every row of a key falls in the same part.
      EXPECT_TRUE(partOfKey[key] == -1 || partOfKey[key] == part);
      partOfKey[key] = part;
    });
  }
  EXPECT_EQ(numSelected, data->size());
  // A different seed divides the keys differently.
  EXPECT_NE(
      KeyHashPartFilter({1}, 17, kNumParts, 0).hashRow(*data, 1),
      KeyHashPartFilter({1}, 18, kNumParts, 0).hashRow(*data, 1));
}

TEST_F(ExchangeRowFilterTest, conjunctRowFilter) {
  const auto data = makeRowVector(
      {makeFlatVector<int64_t>(12, [](auto row) { return row; })});
  SelectivityVector rows(data->size());
  ConjunctRowFilter({
                        std::make_shared<RowPartFilter>(0, 2, 0),
                        std::make_shared<RowPartFilter>(0, 3, 0),
                    })
      .apply(*data, 0, data->size(), 0, rows);
  std::vector<vector_size_t> selected;
  rows.applyToSelected(
      [&](auto row) { selected.push_back(static_cast<vector_size_t>(row)); });
  EXPECT_THAT(selected, testing::ElementsAre(0, 6));
}

// The parts read through an Exchange are disjoint and cover all rows, with
// columnar (Presto) and row-wise (CompactRow) serialization.
TEST_F(ExchangeRowFilterTest, exchangeReadsParts) {
  std::vector<int64_t> all(kNumPages * kRowsPerPage);
  std::iota(all.begin(), all.end(), 0);
  for (const std::string serdeKind : {"Presto", "CompactRow"}) {
    SCOPED_TRACE(serdeKind);
    for (const std::string kind : {"row", "key"}) {
      SCOPED_TRACE(kind);
      constexpr int32_t kNumParts = 3;
      std::vector<int64_t> union_;
      std::vector<int32_t> partOfKey(kNumKeys, -1);
      for (auto part = 0; part < kNumParts; ++part) {
        const auto rows = read(
            serdeKind,
            fmt::format(
                "filtered://{}/{}/{}/{}", serdeKind, kind, kNumParts, part));
        EXPECT_LT(rows.size(), all.size());
        for (const auto& [value, key] : rows) {
          union_.push_back(value);
          if (kind == "key") {
            EXPECT_TRUE(partOfKey[key] == -1 || partOfKey[key] == part);
            partOfKey[key] = part;
          }
        }
      }
      std::sort(union_.begin(), union_.end());
      EXPECT_EQ(union_, all);
    }
  }
}

TEST_F(ExchangeRowFilterTest, rowOfRowPartFilter) {
  const auto data = makeRowVector(
      {makeFlatVector<int64_t>(120, [](auto row) { return row; })});
  const auto selected =
      [&](int32_t numRowParts, int32_t rowPart, int32_t part) {
        SelectivityVector rows(data->size());
        // Two calls, as the Exchange may apply a page in pieces.
        RowOfRowPartFilter filter(5, 2, part, 11, numRowParts, rowPart);
        filter.apply(*data, 0, 50, 0, rows);
        filter.apply(*data, 50, data->size(), 50, rows);
        std::vector<vector_size_t> result;
        rows.applyToSelected([&](auto row) {
          result.push_back(static_cast<vector_size_t>(row));
        });
        return result;
      };
  std::vector<vector_size_t> all;
  for (auto part = 0; part < 2; ++part) {
    for (auto rowPart = 0; rowPart < 2; ++rowPart) {
      const auto rows = selected(2, rowPart, part);
      // Even, though both levels divide by 2.
      EXPECT_EQ(rows.size(), 30);
      all.insert(all.end(), rows.begin(), rows.end());
    }
    // Row part i of M is row parts i and i + M of 2M.
    auto halves = selected(4, 1, part);
    const auto upper = selected(4, 3, part);
    halves.insert(halves.end(), upper.begin(), upper.end());
    std::sort(halves.begin(), halves.end());
    EXPECT_EQ(halves, selected(2, 1, part));
  }
  std::sort(all.begin(), all.end());
  std::vector<vector_size_t> expected(data->size());
  std::iota(expected.begin(), expected.end(), 0);
  EXPECT_EQ(all, expected);
}

// File exchange parts: chunk ranges and row subsets read through an Exchange
// are disjoint and cover the rows of two files.
TEST_F(ExchangeRowFilterTest, fileExchangeParts) {
  filesystems::registerLocalFileSystem();
  auto directory = folly::test::TemporaryDirectory("file_exchange_parts");
  const auto root = directory.path().string();
  std::vector<file_exchange::ExchangeOutputFile> files;
  for (auto uow = 0; uow < 2; ++uow) {
    FileExchangeSink sink(
        root, "exchange", fmt::format("u{}", uow), 1, false, 2'000);
    for (auto page = 0; page < kNumPages; ++page) {
      auto rows = makeRowVector(
          {makeFlatVector<int64_t>(
               kRowsPerPage,
               [&](auto row) {
                 return (uow * kNumPages + page) * kRowsPerPage + row;
               }),
           makeFlatVector<int64_t>(
               kRowsPerPage, [](auto row) { return row % kNumKeys; })});
      sink.append(
          0,
          toSerializedPage(
              rows,
              "Presto",
              DefaultOutputBufferManager::getInstanceRef(),
              pool_.get())
              ->getIOBuf());
    }
    files.push_back(
        file_exchange::ExchangeOutputFile::deserialize(
            sink.finish().locations.at(0)));
    ASSERT_GT(files.back().chunks.size(), 1);
  }
  std::vector<int64_t> all(2 * kNumPages * kRowsPerPage);
  std::iota(all.begin(), all.end(), 0);
  const auto values = [](const std::vector<std::pair<int64_t, int64_t>>& rows) {
    std::vector<int64_t> result;
    result.reserve(rows.size());
    for (const auto& row : rows) {
      result.push_back(row.first);
    }
    return result;
  };

  // Each chunk alone.
  std::vector<int64_t> union_;
  for (const auto& file : files) {
    for (uint32_t chunk = 0; chunk < file.chunks.size(); ++chunk) {
      auto range = file;
      range.chunkRange = std::make_pair(chunk, chunk + 1);
      const auto rows = values(read("Presto", range.serialize()));
      EXPECT_FALSE(rows.empty());
      union_.insert(union_.end(), rows.begin(), rows.end());
    }
  }
  std::sort(union_.begin(), union_.end());
  EXPECT_EQ(union_, all);

  using Way = file_exchange::ExchangeRowSubset::Way;
  struct Case {
    Way way;
    int32_t numParts;
    int32_t numRowParts;
  };
  for (const auto& [way, numParts, numRowParts] :
       {Case{Way::kRow, 3, 1},
        Case{Way::kRow, 2, 2},
        Case{Way::kHash2, 3, 1},
        Case{Way::kHash2, 2, 3},
        Case{Way::kAll, 1, 3}}) {
    SCOPED_TRACE(
        fmt::format(
            "way {} parts {} row parts {}",
            static_cast<int>(way),
            numParts,
            numRowParts));
    union_.clear();
    std::vector<int32_t> partOfKey(kNumKeys, -1);
    for (auto part = 0; part < numParts; ++part) {
      for (auto rowPart = 0; rowPart < numRowParts; ++rowPart) {
        std::vector<std::string> locations;
        for (auto i = 0; i < files.size(); ++i) {
          auto file = files[i];
          file.subset = file_exchange::ExchangeRowSubset{
              .way = way,
              .numParts = numParts,
              .part = part,
              .numRowParts = numRowParts,
              .rowPart = rowPart,
              .keyChannels = {1},
              .seed = 17,
              .fileHash = static_cast<uint64_t>(i) * 1'000'003};
          locations.push_back(file.serialize());
        }
        const auto rows = read("Presto", locations);
        // The same rows on a second read.
        EXPECT_EQ(rows.size(), read("Presto", locations).size());
        for (const auto& [value, key] : rows) {
          union_.push_back(value);
          if (way == Way::kHash2) {
            EXPECT_TRUE(partOfKey[key] == -1 || partOfKey[key] == part);
            partOfKey[key] = part;
          }
        }
      }
    }
    std::sort(union_.begin(), union_.end());
    EXPECT_EQ(union_, all);
  }
}

} // namespace
} // namespace facebook::velox::exec::test
