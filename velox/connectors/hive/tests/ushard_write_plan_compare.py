#!/usr/bin/env fbpython
"""Compares harness arm JSONs of one run and prints P6-P9 verdicts as JSON."""

import json
import os
import sys
from typing import Any


def load(run_dir: str, arm: str) -> dict[str, Any] | None:
    path = os.path.join(run_dir, arm + ".json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def per_ushard(arm: dict[str, Any]) -> dict[str, dict[str, int]]:
    out = {}
    for f in arm["files"]:
        key = f["partition"]
        agg = out.setdefault(key, {"rows": 0, "sum": 0, "xor": 0, "files": 0, "bytes": 0})
        agg["rows"] += f["rows"]
        agg["sum"] = (agg["sum"] + int(f["sum"], 16)) % (1 << 64)
        agg["xor"] ^= int(f["xor"], 16)
        agg["files"] += 1
        agg["bytes"] += f["bytes"]
    return out


def files_by_partition(arm: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out = {}
    for f in arm["files"]:
        out.setdefault(f["partition"], []).append(f)
    for files in out.values():
        files.sort(key=lambda f: (f["rows"], f["sum"], f["xor"]))
    return out


def summary(arm: dict[str, Any]) -> dict[str, Any]:
    ops = arm.get("operators", {})
    spill_bytes = sum(o.get("spilledBytes", 0) for o in ops.values())
    spill_files = sum(o.get("spilledFiles", 0) for o in ops.values())
    spill_rows = sum(o.get("spilledRows", 0) for o in ops.values())
    tw = ops.get("TableWrite", {}).get("customStats", {})
    return {
        "status": arm["status"],
        "error": arm.get("error", "")[:300],
        "wallMs": arm["wallMs"],
        "cpuSec": round(arm.get("cpuNanos", 0) / 1e9, 1),
        "peakGiB": round(arm["queryPoolPeakBytes"] / 2**30, 2),
        "spillBytes": spill_bytes,
        "spillRows": spill_rows,
        "spillFiles": spill_files,
        "numPartitions": arm.get("numPartitions"),
        "numFiles": arm.get("numFiles"),
        "totalBytes": arm.get("totalBytes"),
        "totalRows": arm.get("totalRows"),
        "clusteredCloses": tw.get("clusteredPartitionWriterCloses", {}).get("sum"),
        "tableWriteCustomStats": sorted(tw.keys()),
    }


def main() -> None:  # noqa: C901
    run_dir = sys.argv[1]
    with open(os.path.join(run_dir, "input.json")) as f:
        input_rows = json.load(f)["inputRows"]
    arms = {a: load(run_dir, a) for a in ["A0", "A0ref", "A1", "A1U", "B"]}
    arms = {k: v for k, v in arms.items() if v is not None}
    report = {"inputRows": input_rows, "arms": {k: summary(v) for k, v in arms.items()}}
    ok = {k: v for k, v in arms.items() if v["status"] == "ok"}
    base_name = "A0" if "A0" in ok else ("A0ref" if "A0ref" in ok else None)

    # P6
    p6: dict[str, Any] = {"details": {}}
    if base_name and len(ok) >= 2:
        base = ok[base_name]
        base_u = per_ushard(base)
        verdict = "VERIFIED"
        for name, arm in ok.items():
            u = per_ushard(arm)
            same_parts = set(u) == set(base_u)
            same_files = same_parts and all(u[p]["files"] == base_u[p]["files"] for p in u)
            same_rows = same_parts and all(u[p]["rows"] == base_u[p]["rows"] for p in u)
            same_digest = same_parts and all(
                (u[p]["sum"], u[p]["xor"]) == (base_u[p]["sum"], base_u[p]["xor"]) for p in u
            )
            rows_eq_input = arm["totalRows"] == input_rows
            d = {
                "samePartitionSet": same_parts,
                "sameFilesPerPartition": same_files,
                "equalPerUshardRows": same_rows,
                "equalOrderIndependentDigests": same_digest,
                "totalRowsEqualInput": rows_eq_input,
                "numPartitions": len(u),
            }
            p6["details"][name] = d
            if not all(v for k, v in d.items() if k != "numPartitions"):
                verdict = "NOT VERIFIED"
        p6["verdict"] = verdict
        p6["baseline"] = base_name
    else:
        p6["verdict"] = "INCONCLUSIVE"
    report["P6"] = p6

    # P7 and P9 per-file comparisons against the baseline.
    def compare_files(baseline: str, name: str) -> dict[str, Any]:
        base = files_by_partition(ok[baseline])
        other = files_by_partition(ok[name])
        matched = mismatched = 0
        deltas = []
        rel = []
        for p, files in base.items():
            ofiles = other.get(p, [])
            for bf, of in zip(files, ofiles):
                if bf["rolling"] == of["rolling"]:
                    matched += 1
                else:
                    mismatched += 1
                deltas.append(of["bytes"] - bf["bytes"])
                rel.append((of["bytes"] - bf["bytes"]) / bf["bytes"])
        absd = [abs(d) for d in deltas]
        return {
            "filesCompared": len(deltas),
            "rollingDigestEqual": matched,
            "rollingDigestDifferent": mismatched,
            "maxAbsByteDelta": max(absd) if absd else None,
            "meanByteDelta": sum(deltas) / len(deltas) if deltas else None,
            "meanAbsByteDelta": sum(absd) / len(absd) if absd else None,
            "maxAbsRelByteDelta": max(abs(r) for r in rel) if rel else None,
            "meanRelByteDelta": sum(rel) / len(rel) if rel else None,
            "totalBytesRatio": ok[name]["totalBytes"] / ok[baseline]["totalBytes"],
        }

    comps = {}
    if base_name:
        for name in ok:
            if name != base_name:
                comps[name] = compare_files(base_name, name)
    report["perFileVsBaseline"] = comps

    p7: dict[str, Any] = {}
    if base_name and "A1" in comps and ok[base_name]["scanDrivers"] == 1:
        c = comps["A1"]
        p7["verdict"] = "VERIFIED" if c["rollingDigestDifferent"] == 0 and c["filesCompared"] > 0 else "NOT VERIFIED"
        p7["A1"] = {k: c[k] for k in ("filesCompared", "rollingDigestEqual", "rollingDigestDifferent")}
        if "A1U" in comps:
            p7["A1U"] = {k: comps["A1U"][k] for k in ("filesCompared", "rollingDigestEqual", "rollingDigestDifferent")}
    else:
        p7["verdict"] = "INCONCLUSIVE"
    report["P7"] = p7

    p8: dict[str, Any] = {}
    if "A1" in arms:
        a1 = arms["A1"]
        s = summary(a1)
        under = a1["status"] == "ok" and a1["queryPoolPeakBytes"] <= a1["capBytes"]
        closes_ok = s["clusteredCloses"] == (s["numPartitions"] or 0) - 1
        p8["verdict"] = "VERIFIED" if under and closes_ok else "NOT VERIFIED"
        p8["A1"] = {"status": a1["status"], "peakBytes": a1["queryPoolPeakBytes"], "capBytes": a1["capBytes"],
                    "clusteredCloses": s["clusteredCloses"], "numPartitions": s["numPartitions"]}
    else:
        p8["verdict"] = "INCONCLUSIVE"
    if "A0" in arms:
        p8["A0"] = {"status": arms["A0"]["status"], "peakBytes": arms["A0"]["queryPoolPeakBytes"],
                    "capBytes": arms["A0"]["capBytes"], "error": arms["A0"].get("error", "")[:300]}
    report["P8"] = p8

    p9: dict[str, Any] = {"verdict": "INCONCLUSIVE"}
    if comps:
        p9 = {k: {kk: c[kk] for kk in ("totalBytesRatio", "maxAbsByteDelta", "meanByteDelta", "meanAbsByteDelta",
                                        "maxAbsRelByteDelta", "meanRelByteDelta")} for k, c in comps.items()}
        p9["baseline"] = base_name
    report["P9"] = p9
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
