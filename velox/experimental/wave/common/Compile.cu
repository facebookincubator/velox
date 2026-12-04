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

#include <fmt/format.h>
#include <gflags/gflags.h>
#include <nvrtc.h>
#include <chrono>
#include "velox/experimental/wave/common/Cuda.h"
#include "velox/experimental/wave/common/CudaUtil.cuh"
#include "velox/experimental/wave/common/Exception.h"

#define JITIFY_PRINT_HEADER_PATHS 1

#include <filesystem>
#include "velox/experimental/wave/jit/Headers.h"
#include "velox/external/jitify/jitify.hpp"
DEFINE_bool(cuda_G, false, "Enable -G for NVRTC");

DEFINE_bool(
    cuda_lineinfo,
    false,
    "Enable -lineinfo for NVRTC so compute-sanitizer and the profiler can "
    "attribute a fault to a source line. Unlike -G this keeps optimization on, "
    "so it can be used with the default -O3 (ptxas rejects -G with -O>0).");

DEFINE_int32(
    cuda_O,
#ifndef NDEBUG
    0
#else
    3
#endif
    ,
    "-O level for NVRTC");

DEFINE_bool(cuda_ptx, false, "Compile to ptx instead of cubin");

DEFINE_bool(
    cuda_fmad,
    false,
    "Let NVRTC contract a multiply and an add into one fused multiply-add. "
    "Off by default, so that floating point results are the same as on CPU, "
    "which rounds after each operation.");

#ifndef VELOX_OSS_BUILD
#include "velox/facebook/NvrtcUtil.h"
#endif

namespace facebook::velox::wave {

void nvrtcCheck(nvrtcResult result) {
  if (result != NVRTC_SUCCESS) {
    waveError(nvrtcGetErrorString(result));
  }
}

class CompiledModuleImpl : public CompiledModule {
 public:
  CompiledModuleImpl(
      CUmodule module,
      std::vector<CUfunction> kernels,
      int64_t compileMs)
      : module_(module), kernels_(std::move(kernels)), compileMs_(compileMs) {}

  ~CompiledModuleImpl() {
    auto result = cuModuleUnload(module_);
    if (result != CUDA_SUCCESS) {
      LOG(ERROR) << "Error in unloading module " << result;
    }
  }

  void launch(
      int32_t kernelIdx,
      int32_t numBlocks,
      int32_t numThreads,
      int32_t shared,
      Stream* stream,
      void** args) override;

  void launchCooperative(
      int32_t kernelIdx,
      int32_t numBlocks,
      int32_t numThreads,
      int32_t shared,
      Stream* stream,
      void** args) override;

  KernelInfo info(int32_t kernelIdx) override;

  int32_t occupancy(
      int32_t kernelIdx,
      int32_t numThreads,
      int32_t dynamicSharedBytes) override;

 private:
  // Opts the kernel in to more than the default 48KB of dynamic shared memory.
  // A launch asking for more than that fails without this.
  void allowLargeDynamicShared(int32_t kernelIdx, int32_t shared);

  CUmodule module_;
  std::vector<CUfunction> kernels_;
  int64_t compileMs_;
};

#include <cerrno>
#include <cstdio>
#include <cstring>

namespace {

void addFlag(
    const char* flag,
    const char* value,
    int32_t length,
    std::vector<std::string>& data) {
  std::string str(flag);
  str.resize(str.size() + length);
  memcpy(str.data() + strlen(flag), value, length);
  data.push_back(std::move(str));
}

#ifdef VELOX_OSS_BUILD
void getDefaultNvrtcOptions(std::vector<std::string>& data) {
  constexpr const char* kUsrLocalCuda = "/usr/local/cuda/include";
  LOG(INFO) << "Using " << kUsrLocalCuda;
  addFlag("-I", kUsrLocalCuda, strlen(kUsrLocalCuda), data);
}
#endif

// Gets compiler options from the environment and appends  them  to 'data'.
void getNvrtcOptions(std::vector<std::string>& data) {
  const char* includes = getenv("WAVE_NVRTC_INCLUDE_PATH");
  if (includes && strlen(includes) > 0) {
    LOG(INFO) << "Found env NVRTC include path: " << includes;
    for (;;) {
      const char* end = strchr(includes, ':');
      if (!end) {
        addFlag("-I", includes, strlen(includes), data);
        break;
      }
      addFlag("-I", includes, end - includes, data);
      includes = end + 1;
    }
  } else {
    getDefaultNvrtcOptions(data);
  }
  const char* flags = getenv("WAVE_NVRTC_FLAGS");
  if (flags && strlen(flags)) {
    for (;;) {
      auto end = strchr(flags, ' ');
      if (!end) {
        addFlag("", flags, strlen(flags), data);
        break;
      }
      addFlag("", flags, end - flags, data);
      flags = end + 1;
    }
  }
}

// Contains header names and file contents as a std::string with a trailing 0.
std::vector<std::string> waveHeaderName;
std::vector<std::string> waveHeaderText;

//  data area of waveheader* as a null terminated string.
std::vector<const char*> waveHeaderNameString;
std::vector<const char*> waveHeaderTextString;
std::mutex initMutex;

std::vector<std::string> waveNvrtcFlags;
std::vector<const char*> waveNvrtcFlagsString;

bool readSystemHeaders(std::map<std::string, std::string>& headers) {
  std::ifstream in("/tmp/wavesystemheaders.txt");
  std::string path;
  while (std::getline(in, path)) {
    std::string size;
    getline(in, size);
    int32_t bytes = atoi(size.c_str());
    std::string text;
    text.resize(bytes);
    in.read(text.data(), bytes);
    headers[path] = text;
  }
  return !headers.empty();
}

void saveSystemHeaders(std::map<std::string, std::string>& map) {
  auto tmpPath = fmt::format("/tmp/h.{}", getpid());
  {
    std::ofstream out(tmpPath);
    for (auto& pair : map) {
      out << pair.first << std::endl
          << pair.second.size() << std::endl
          << pair.second;
    }
  }
  // Use rename(2) instead of system("mv ...") to publish the headers file.
  // system() calls fork(), and forking from a Wave compile-pool thread inside
  // a heavyweight host (NCCL/Thrift/folly executors) can deadlock the child
  // before exec via lock inheritance, hanging warmup() forever (T275179010).
  // rename is a single atomic syscall within the same filesystem (/tmp).
  if (std::rename(tmpPath.c_str(), "/tmp/wavesystemheaders.txt") != 0) {
    LOG(WARNING) << "Failed to rename " << tmpPath
                 << " to /tmp/wavesystemheaders.txt: " << std::strerror(errno);
  }
}

// Adds a trailing zero to make the string.data() a C char*.
void makeNTS(std::string& string) {
  string.resize(string.size() + 1);
  string.back() = 0;
}

void initializeWaveHeaders(
    const std::map<std::string, std::string>& headers,
    const std::string& except) {
  auto resolvedHeaders = headers;
  const auto& jitSafeHeaders = jitify::detail::get_jitsafe_headers_map();
  for (const auto& [name, text] : headers) {
    const auto header = jitSafeHeaders.find(name);
    if (header == jitSafeHeaders.end()) {
      continue;
    }
    // Compare the built-ins: Jitify rewrites captured header contents.
    for (const auto& [alias, source] : jitSafeHeaders) {
      if (source == header->second) {
        resolvedHeaders.emplace(alias, text);
      }
    }
  }
  for (auto& pair : resolvedHeaders) {
    if (pair.first == except) {
      continue;
    }
    waveHeaderName.push_back(pair.first);
    makeNTS(waveHeaderName.back());
    waveHeaderText.push_back(pair.second);
    makeNTS(waveHeaderText.back());
  }
  for (auto i = 0; i < waveHeaderName.size(); ++i) {
    waveHeaderNameString.push_back(waveHeaderName[i].data());
    waveHeaderTextString.push_back(waveHeaderText[i].data());
  }
  std::vector<const char*> names;
  std::vector<const char*> text;
  getRegisteredHeaders(names, text);
  for (auto i = 0; i < names.size(); ++i) {
    waveHeaderNameString.push_back(names[i]);
    waveHeaderTextString.push_back(text[i]);
  }
}

// Uses Jitify to compile a sample program on initialization. This
// gathers the JIT-safe includes from Jitify and Cuda and Cub and
// Velox. This also decides flags architecture flags. The Wave kernel
// cache differs from Jitify in having multiple entry points and doing
// background compilation.
void ensureInit() {
  static std::atomic<bool> inited = false;
  if (inited) {
    return;
  }
  std::lock_guard<std::mutex> l(initMutex);

  if (inited) {
    return;
  }

  // Sample kernel that pulls in system headers used by Wave. Checks that key
  // headers are included and uses compile.
  const char* sampleText =
      "Sample\n"
      "#include <cuda/semaphore>\n"
      "__global__ void \n"
      "sampleKernel(unsigned char** bools, int** mtx, int* sizes) { \n"
      "__shared__ int32_t f;\n"
      "typedef cuda::binary_semaphore<cuda::thread_scope_device> Mutex;\n"
      "if (threadIdx.x == 0) {\n"
      "		     f = 1;\n"
      "reinterpret_cast<Mutex*>(&f)->acquire();\n"
      " assert(f == 0);\n"
      " printf(\"pfaal\"); \n"
      "  atomicAdd(&f, 1);\n"
      "}\n"
      "} \n";

  waveNvrtcFlags.push_back("-std=c++17");
  if (!FLAGS_cuda_fmad) {
    waveNvrtcFlags.push_back("--fmad=false");
  }
  if (FLAGS_cuda_O) {
    char str[10];
    sprintf(str, "-O%d", FLAGS_cuda_O);
    waveNvrtcFlags.push_back("-Xptxas");
    waveNvrtcFlags.push_back(std::string(str));
  }
  if (FLAGS_cuda_G) {
    waveNvrtcFlags.push_back("-G");
  } else if (FLAGS_cuda_lineinfo) {
    // -G subsumes -lineinfo and the two are mutually exclusive; -G also
    // requires -O0, so only reach for -lineinfo when -G is off.
    waveNvrtcFlags.push_back("-lineinfo");
  }
  getNvrtcOptions(waveNvrtcFlags);
  auto device = currentDevice();
  bool hasArch = false;
  for (auto& flag : waveNvrtcFlags) {
    if (strstr(flag.c_str(), "-arch") != nullptr) {
      hasArch = true;
      break;
    }
  }
  if (!hasArch) {
    std::string arch = FLAGS_cuda_ptx ? "compute" : "sm";
    waveNvrtcFlags.push_back(
        fmt::format(
            "--gpu-architecture={}_{}{}", arch, device->major, device->minor));
  }
  ::jitify::detail::detect_and_add_cuda_arch(waveNvrtcFlags);
  std::map<std::string, std::string> headers;
  if (!readSystemHeaders(headers)) {
    static jitify::JitCache kernel_cache;

    auto program = kernel_cache.program(sampleText, {}, waveNvrtcFlags);
    headers = program._impl->_config->sources;
    saveSystemHeaders(headers);
  }
  initializeWaveHeaders(headers, "sample");

  for (auto& str : waveNvrtcFlags) {
    makeNTS(str);
    waveNvrtcFlagsString.push_back(str.data());
  }
  LOG(INFO) << "NVRTC flags: ";
  for (auto i = 0; i < waveNvrtcFlagsString.size(); ++i) {
    LOG(INFO) << waveNvrtcFlagsString[i];
  }
  LOG(INFO) << "device=" << device->toString();
  inited = true;
}

} // namespace

// static
void CompiledModule::initialize() {
  ensureInit();
}

namespace {
// Order-sensitive hash combiner (boost-style).
inline size_t mixHash(size_t seed, std::string_view s) {
  return seed ^
      (std::hash<std::string_view>{}(s) + 0x9e3779b97f4a7c15ULL + (seed << 6) +
       (seed >> 2));
}
} // namespace

size_t kernelCacheSalt() {
  ensureInit();
  // Header contents and target arch are fixed once NVRTC is initialized, so
  // hash them once. waveNvrtcFlags carries the --gpu-architecture flag, so the
  // arch is captured here as part of the flag set; we additionally fold the
  // resolved header name/text pairs that NVRTC pulls in at compile time.
  static const size_t headersAndArch = [] {
    size_t h = 0;
    for (size_t i = 0; i < waveHeaderNameString.size(); ++i) {
      h = mixHash(h, waveHeaderNameString[i]);
      h = mixHash(h, waveHeaderTextString[i]);
    }
    // The architecture is determined in ensureInit() as a --gpu-architecture
    // flag; fold those specific flags into the precomputed component.
    for (const auto& flag : waveNvrtcFlags) {
      if (flag.find("arch") != std::string::npos) {
        h = mixHash(h, flag);
      }
    }
    return h;
  }();

  // Mix the full NVRTC flag set (e.g. -G, -O, -Xptxas) on each call so a change
  // in compile flags reflects in the key even if headers/arch are unchanged.
  size_t h = headersAndArch;
  for (const auto& flag : waveNvrtcFlags) {
    h = mixHash(h, flag);
  }
  return h;
}

std::shared_ptr<CompiledModule> CompiledModule::create(KernelSpec& spec) {
  ensureInit();
  const char** headers = waveHeaderTextString.data();
  const char** headerNames = waveHeaderNameString.data();
  int32_t numHeaders = waveHeaderNameString.size();
  std::vector<const char*> allHeaders;
  std::vector<const char*> allHeaderNames;
  // If spec has extra headers, add them after the system headers.
  if (spec.numHeaders > 0) {
    allHeaderNames = waveHeaderNameString;
    allHeaders = waveHeaderTextString;
    for (auto i = 0; i < spec.numHeaders; ++i) {
      allHeaders.push_back(spec.headers[i]);
      allHeaderNames.push_back(spec.headerNames[i]);
    }
    headers = allHeaders.data();
    headerNames = allHeaderNames.data();
    numHeaders += spec.numHeaders;
  }
  nvrtcProgram prog;
  std::string entryNames;
  for (auto& name : spec.entryPoints) {
    if (!entryNames.empty()) {
      entryNames += ", ";
    }
    entryNames += name;
  }
  auto nvrtcStart = std::chrono::steady_clock::now();
  nvrtcCreateProgram(
      &prog,
      spec.code.c_str(), // buffer
      spec.filePath.c_str(), // name
      numHeaders, // numHeaders
      headers, // headers
      headerNames); // includeNames
  for (auto& name : spec.entryPoints) {
    nvrtcCheck(nvrtcAddNameExpression(prog, name.c_str()));
  }

  auto compileResult = nvrtcCompileProgram(
      prog, // prog
      waveNvrtcFlagsString.size(), // numOptions
      waveNvrtcFlagsString.data()); // options

  size_t logSize;

  nvrtcGetProgramLogSize(prog, &logSize);
  std::string log;
  log.resize(logSize);
  nvrtcGetProgramLog(prog, log.data());

  if (compileResult != NVRTC_SUCCESS) {
    nvrtcDestroyProgram(&prog);
    auto errorMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - nvrtcStart)
                       .count();
    waveError(fmt::format("Cuda compilation error ({}ms): {}", errorMs, log));
  }
  auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - nvrtcStart)
                       .count();
  // Obtain PTX or CUBIN from the program.
  size_t codeSize;
  std::string code;
  if (FLAGS_cuda_ptx) {
    nvrtcCheck(nvrtcGetPTXSize(prog, &codeSize));
    code.resize(codeSize);
    nvrtcCheck(nvrtcGetPTX(prog, code.data()));
  } else {
    nvrtcCheck(nvrtcGetCUBINSize(prog, &codeSize));
    code.resize(codeSize);
    nvrtcCheck(nvrtcGetCUBIN(prog, code.data()));
  }
  std::vector<std::string> loweredNames;
  for (auto& entry : spec.entryPoints) {
    const char* temp;
    nvrtcCheck(nvrtcGetLoweredName(prog, entry.c_str(), &temp));
    loweredNames.push_back(std::string(temp));
  }
  spec.loweredNames = loweredNames;
  if (!spec.cubinPath.empty()) {
    std::string cubin;
    if (FLAGS_cuda_ptx) {
      size_t cubinSize;
      nvrtcCheck(nvrtcGetCUBINSize(prog, &cubinSize));
      cubin.resize(cubinSize);
      nvrtcCheck(nvrtcGetCUBIN(prog, cubin.data()));
    } else {
      cubin = code;
    }
    std::ofstream out(spec.cubinPath, std::ios::binary);
    out.write(cubin.data(), cubin.size());
    // Write lowered names so fromCubin can resolve entry points.
    std::ofstream namesOut(spec.cubinPath + ".names");
    for (auto& name : loweredNames) {
      namesOut << name << "\n";
    }
  }

  nvrtcDestroyProgram(&prog);
  CUjit_option options[] = {
      CU_JIT_INFO_LOG_BUFFER,
      CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
      CU_JIT_ERROR_LOG_BUFFER,
      CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
  char info[1024];
  char error[1024];
  uint32_t infoSize = sizeof(info);
  uint32_t errorSize = sizeof(error);
  void* values[] = {info, &infoSize, error, &errorSize};

  CUmodule module;
  auto loadResult = cuModuleLoadDataEx(
      &module, code.data(), sizeof(values) / sizeof(void*), options, values);
  if (loadResult != CUDA_SUCCESS) {
    LOG(ERROR) << "Load error " << errorSize << " " << infoSize;
    waveError(fmt::format("Error in load module: {} {}", info, error));
  }
  std::vector<CUfunction> funcs;
  for (auto& name : loweredNames) {
    funcs.emplace_back();
    CU_CHECK(cuModuleGetFunction(&funcs.back(), module, name.c_str()));
  }
  return std::make_shared<CompiledModuleImpl>(
      module, std::move(funcs), elapsedMs);
}

// static
std::shared_ptr<CompiledModule> CompiledModule::fromCubin(
    const std::string& cubinPath,
    const KernelSpec& spec) {
  auto loadStart = std::chrono::steady_clock::now();
  CUmodule module;
  auto loadResult = cuModuleLoad(&module, cubinPath.c_str());
  if (loadResult != CUDA_SUCCESS) {
    const char* errStr;
    cuGetErrorString(loadResult, &errStr);
    waveError(
        fmt::format("Error loading CUBIN from {}: {}", cubinPath, errStr));
  }
  std::vector<CUfunction> funcs;
  for (auto& name : spec.loweredNames) {
    funcs.emplace_back();
    CU_CHECK(cuModuleGetFunction(&funcs.back(), module, name.c_str()));
  }
  auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - loadStart)
                       .count();
  return std::make_shared<CompiledModuleImpl>(
      module, std::move(funcs), elapsedMs);
}

void CompiledModuleImpl::allowLargeDynamicShared(
    int32_t kernelIdx,
    int32_t shared) {
  // The default limit is on static and dynamic shared memory together.
  constexpr int32_t kDefaultMaxShared = 48 * 1024;
  int staticShared = 0;
  CU_CHECK(cuFuncGetAttribute(
      &staticShared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, kernels_[kernelIdx]));
  if (staticShared + shared <= kDefaultMaxShared) {
    return;
  }
  CU_CHECK(cuFuncSetAttribute(
      kernels_[kernelIdx],
      CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
      shared));
}

void CompiledModuleImpl::launch(
    int32_t kernelIdx,
    int32_t numBlocks,
    int32_t numThreads,
    int32_t shared,
    Stream* stream,
    void** args) {
  allowLargeDynamicShared(kernelIdx, shared);
  auto result = cuLaunchKernel(
      kernels_[kernelIdx],
      numBlocks,
      1,
      1, // grid dim
      numThreads,
      1,
      1, // block dim
      shared,
      reinterpret_cast<CUstream>(stream->stream()->stream),
      args,
      0);
  CU_CHECK(result);
};

void CompiledModuleImpl::launchCooperative(
    int32_t kernelIdx,
    int32_t numBlocks,
    int32_t numThreads,
    int32_t shared,
    Stream* stream,
    void** args) {
  allowLargeDynamicShared(kernelIdx, shared);
  auto result = cuLaunchCooperativeKernel(
      kernels_[kernelIdx],
      numBlocks,
      1,
      1, // grid dim
      numThreads,
      1,
      1, // block dim
      shared,
      reinterpret_cast<CUstream>(stream->stream()->stream),
      args);
  CU_CHECK(result);
};

KernelInfo CompiledModuleImpl::info(int32_t kernelIdx) {
  KernelInfo info;
  auto f = kernels_[kernelIdx];
  cuFuncGetAttribute(&info.numRegs, CU_FUNC_ATTRIBUTE_NUM_REGS, f);
  cuFuncGetAttribute(
      &info.sharedMemory, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f);
  cuFuncGetAttribute(&info.localMemory, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f);
  cuFuncGetAttribute(
      &info.maxThreadsPerBlock, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f);
  int32_t max;
  cuOccupancyMaxActiveBlocksPerMultiprocessor(&max, f, 256, 0);
  info.maxOccupancy0 = max;
  cuOccupancyMaxActiveBlocksPerMultiprocessor(&max, f, 256, 256 * 32);
  info.maxOccupancy32 = max;
  info.compileMs = compileMs_;
  return info;
}

int32_t CompiledModuleImpl::occupancy(
    int32_t kernelIdx,
    int32_t numThreads,
    int32_t dynamicSharedBytes) {
  // A launch asking for more than the default 48KB needs the opt-in before the
  // driver will report an occupancy for it, and reports 0 otherwise.
  allowLargeDynamicShared(kernelIdx, dynamicSharedBytes);
  int32_t blocks = 0;
  const auto result = cuOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks, kernels_[kernelIdx], numThreads, dynamicSharedBytes);
  if (result != CUDA_SUCCESS) {
    return 0;
  }
  return blocks;
}

} // namespace facebook::velox::wave
