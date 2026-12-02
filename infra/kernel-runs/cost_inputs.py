#!/usr/bin/env python3
"""Inputs of the S5 cost-model fit that live only in run folders, written to committed files (no simulation).

    cost_inputs.py            -> results/tensor_edges_h1.csv, results/trace_dma_h1.json

* results/tensor_edges_h1.csv: per GEMM / FlatAttention run folder named by a results CSV, the HBM edge of every
  preloaded array (preload.h, written by the kernel repo's hbm_layout.py), e.g. `X:west W:south Z_E:west`. The
  model's per-edge HBM term needs it: the stage-1 sweeps put X and Z on the west edge and W on the south edge, the
  transposed and some plan runs put X on the south edge.
* results/trace_dma_h1.json: per traced GEMM run (results/traces_h1.csv, Perfetto trace in the run folder), every
  iDMA transaction inside the kernel window [t0, t0 + Execution period] (t0 from trace_summary_h1.json), grouped by
  kind and tensor: load (HBM -> L1, tensor from the preload.h address range), bcast (L1 -> multicast address),
  red (multicast reduction into L1), store (L1 -> HBM). Per group: count, median duration (ns), median bytes, and
  median bytes after rounding each row of a 2D transfer up to 64-byte DRAM bursts, and the median of
  (duration - burst bytes / 128 B/ns), the part of a transfer not explained by one NoC link. The durations are measured;
  the kinds are inferred from the addresses (multicast window 0x30000000, HBM from 0xc0000000, zero memory
  0x18000000).

Both are read by workload_modeling.cost_fit; the Perfetto traces and run folders stay outside git.
"""
import csv
import json
import re
import statistics
from math import gcd
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
EDGES_CSV = RES / "tensor_edges_h1.csv"
TRACE_JSON = RES / "trace_dma_h1.json"
SOURCES = ("gemm_sweep_h1.csv", "gemm_smallm_h1.csv", "gemm_upstream_h1.csv", "gemm_transpose_h1.csv",
           "gemm_submesh_h1.csv", "plan_runs_h1.csv", "plan_sweep_h1.csv", "attn_sweep_h1.csv")
PRELOAD = re.compile(r"#define (\w+)\s+\(\(uint64_t\)(0x[0-9a-f]+)\)\s+//\s*(\w+),\s*(\d+) B")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
TXN = re.compile(r"Txn \d+ = \{type: (\w+), src: (0x[0-9a-f]+),(?: src_stride: 0x[0-9a-f]+,)? dst: (0x[0-9a-f]+),"
                 r"(?: dst_stride: 0x[0-9a-f]+,)?(?: repeats: (0x[0-9a-f]+),)? size: (0x[0-9a-f]+)")
BURST = 64
LINK = 128.0        # B/ns: NoC link 1024 bit per cycle at 1 GHz (arch_h1.py:75 noc_link_width)


def preload(d: Path) -> dict:
    p = d / "preload.h"
    if not p.exists():
        return {}
    return {m.group(1).replace("_ADDR", "").replace("_EADDR", "_E").replace("_GADDR", "_G"):
            (int(m.group(2), 16), int(m.group(4)), m.group(3)) for m in PRELOAD.finditer(p.read_text())}


def burst_bytes(row: int) -> float:
    """Mean bytes moved for a row of `row` bytes whose start offset is a multiple of gcd(row, 64)."""
    a = gcd(row, BURST)
    return sum(-(-(o + row) // BURST) for o in range(0, BURST, a)) / (BURST // a) * BURST


def kind(src: int, dst: int) -> str:
    if src == 0x18000000:
        return "zero"
    if src >= 0xc0000000 and dst < 0x30000000:
        return "load"
    if dst >= 0xc0000000:
        return "store"
    if src < 0x100000 and 0x30000000 <= dst < 0xc0000000:
        return "bcast"
    if 0x30000000 <= src < 0xc0000000 and dst < 0x100000:
        return "red"
    return "other"


def edges():
    out, seen = [], set()
    for name in SOURCES:
        p = RES / name
        if not p.exists():
            continue
        for r in csv.DictReader(p.open()):
            d = r.get("run_dir")
            if not d or d in seen or r.get("kernel", "gemm" if "attn" not in name else "attn") not in ("gemm", "attn"):
                continue
            seen.add(d)
            pl = preload(Path(d))
            if pl:
                out.append(dict(run_dir=d, edges=" ".join(f"{k}:{v[2]}" for k, v in sorted(pl.items()))))
    with EDGES_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_dir", "edges"])
        w.writeheader()
        w.writerows(out)
    print(f"wrote {EDGES_CSV.relative_to(HERE)} ({len(out)} runs)")


def trace(d: Path, t0_ns: float, period: int) -> dict:
    pl = preload(d)
    groups = {}
    for e in json.load(open(d / "perfetto.json"))["traceEvents"]:
        if e.get("tid") != "idma":
            continue
        ts = e["ts"] * 1000
        if not (t0_ns <= ts < t0_ns + period):
            continue
        for ty, src, dst, rep, size in TXN.findall(ANSI.sub("", e["args"].get("info", ""))):
            src, dst, size = int(src, 16), int(dst, 16), int(size, 16)
            rep = int(rep, 16) if rep else 1
            k = kind(src, dst)
            if k not in ("load", "bcast", "red", "store"):
                continue
            t = ""
            if k in ("load", "store"):
                a = src if k == "load" else dst
                t = next((n for n, (b, sz, _) in pl.items() if b <= a < b + sz), "?")
            groups.setdefault(f"{k}:{t}" if t else k, []).append((e["dur"] * 1000, size * rep, burst_bytes(size) * rep))
    return {g: dict(n=len(v), dur=round(statistics.median(x[0] for x in v), 1),
                    bytes=statistics.median(x[1] for x in v), burst_bytes=statistics.median(x[2] for x in v),
                    dur_minus_link=round(statistics.median(x[0] - x[2] / LINK for x in v), 1))
            for g, v in sorted(groups.items())}


def traces():
    summ = json.loads((RES / "trace_summary_h1.json").read_text())
    out = {}
    for name, v in summ.items():
        if v.get("kernel") != "gemm" or v.get("status") != "ok" or "t0_us" not in v:
            continue
        d = Path(v["dir"])
        if not (d / "perfetto.json").exists():
            continue
        print(f"[{name}]", flush=True)
        out[name] = dict(period_ns=v["period_ns"], events=trace(d, v["t0_us"] * 1000, v["period_ns"]))
    TRACE_JSON.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"wrote {TRACE_JSON.relative_to(HERE)} ({len(out)} traces)")


if __name__ == "__main__":
    edges()
    traces()
