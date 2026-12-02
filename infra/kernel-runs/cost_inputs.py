#!/usr/bin/env python3
"""Inputs of the S5 cost-model fit that live only in run folders, written to committed files (no simulation).

    cost_inputs.py            -> results/tensor_edges_h1.csv, results/trace_dma_h1.json, results/region_runs_h1.csv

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

* results/region_runs_h1.csv: the region runs of plan steps S1 and S3 (kernel branch region-mapping-kernels) and the
  S2 reruns of the row kernels on the full mesh (region 8x8, src s2, the row-kernel model's full-mesh points),
  one row per run folder with the setting as built (kernel_cfg.py: padded sizes, tiles, groups, FlatAttention blocks,
  row-kernel shape and schedule), the region (REGION_RX / REGION_RY), the tensor edges (preload.h), the time and the
  output check. S3: every passing row of results/region_smoke_h1.csv. S1: the sanity runs `san_*` at origin (0, 0)
  (`*o44` / `*o24`, other origins, are left out, D6) that are not splitK (the S1 splitK sanity runs were built
  before the race fix R-C5b, commit c4f8bcc), time and check from the run's .out file. The settings differ from the
  CSV's setting names in the padding (e.g. 50x768x768 for Nosplit x2y1 on 2x1), so the model reads them from here.

All three are read by workload_modeling.cost_fit; the Perfetto traces and run folders stay outside git.
"""
import csv
import json
import os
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


REGION_CSV = RES / "region_runs_h1.csv"
DATA = Path(os.environ.get("SHVLA_DATA", Path.home() / ".cache/softhier-vla")) / "stage1-h1"
CFG = re.compile(r"^\s*self\.(\w+)\s*=\s*([^#\n]+)", re.M)
PLACE = re.compile(r"HBM_PLACE = (\{.*\})")
EXEC = re.compile(r"Execution period is (\d+) ns")
CHECK = re.compile(r"check: .*bad (\d+)")
REGION_FIELDS = ["src", "name", "region", "kernel", "type", "time_ns", "bad", "commit", "edges", "m_size", "n_size",
                 "k_size", "m_tile", "n_tile", "k_tile", "sx", "sy", "groups", "strategy", "hq", "hkv", "q_pad",
                 "kv_pad", "Br", "Bc", "async", "op", "pipeline", "run_dir"]
S1_KERNEL = {"gemm": "gemm", "attn": "attn", "norm": "norm"}
ROW_TYPE = {"norm": "rmsnorm", "lnorm": "layernorm", "acti": "activation", "rope": "rope"}


def _cfg(d: Path) -> dict:
    t = (d / "kernel_cfg.py").read_text()
    out = {k: v.strip().strip("'\"") for k, v in CFG.findall(t)}
    return out


def _region_row(src, name, kernel, typ, d: Path, t_ns, bad) -> dict:
    c = _cfg(d)
    pl = preload(d)
    row = dict(src=src, name=name, region=f"{c.get('region_rx', 8)}x{c.get('region_ry', 8)}", kernel=kernel, type=typ,
               time_ns=t_ns, bad=bad, run_dir=str(d),
               commit=(d / "kernel_repo_commit.txt").read_text().strip()[:7] if (d / "kernel_repo_commit.txt").exists()
               else "",
               edges=" ".join(f"{k}:{v[2]}" for k, v in sorted(pl.items())))
    if kernel == "gemm":
        st = ("splitK" if c["summa_group_splitk"] == "1" else "splitN" if c["summa_group_splitn"] == "1"
              else "Nosplit")
        row.update(m_size=c["m_size"], n_size=c["n_size"], k_size=c["k_size"], m_tile=c["m_tile"],
                   n_tile=c["n_tile"], k_tile=c["k_tile"], sx=c["summa_scale_x"], sy=c["summa_scale_y"],
                   groups=c["summa_group_number"], strategy=st)
    elif kernel == "attn":
        row.update(hq=c["num_head"], hkv=c["num_head_group"], q_pad=c["q_sequence_length"],
                   kv_pad=c["kv_sequence_length"], sx=c["flatten_scale_x"], sy=c["flatten_scale_y"],
                   Br=c["flatten_shape_y"], Bc=c["flatten_shape_x"], **{"async": c["flatten_async"]})
    else:
        op = c.get("op") or c.get("algo", "")
        if kernel == "acti":
            op += "_gate" * (c.get("gate_enable") == "1") + "_bias" * (c.get("bias_enable") == "1")
        row.update(m_size=c["m_size"], n_size=c["n_size"], op=op, pipeline=c.get("pipeline", "0"))
    return row


def region_runs():
    """results/region_runs_h1.csv from the S3 smoke CSV and the S1 sanity run folders (see the module docstring)."""
    out = []
    for r in csv.DictReader((RES / "region_smoke_h1.csv").open()):
        if r["status"] != "ok" or not r["ns"]:
            continue
        out.append(_region_row("s3", f"{r['region']}/{r['type']}", r["kernel"], r["type"], Path(r["run_dir"]),
                               r["ns"], r["bad"]))
    seen = set()
    for r in csv.DictReader((RES / "region_regress_h1.csv").open()):
        k = r["kernel"]
        if k in ("gemm", "attn") or r["status"] != "ok" or r["run_dir"] in seen:
            continue
        seen.add(r["run_dir"])
        d = Path(r["run_dir"])
        typ = ROW_TYPE.get(k) or ("elt_pipeline" if r["cand"] == "pipeline" else "elt_default")
        out.append(_region_row("s2", f"{r['key']}/{r['cand']}", k, typ, d, r["new_ns"], r["bad"]))
    s1 = DATA / "region-s1"
    for d in sorted(s1.glob("san*")):
        if not d.is_dir() or re.search(r"o\d\d", d.name) or "_K_" in d.name:
            continue
        o = d.with_suffix(".out").read_text() if d.with_suffix(".out").exists() else ""
        m, b = EXEC.search(o), CHECK.search(o)
        if not m or not b:
            continue
        kernel = S1_KERNEL[re.match(r"san\d?_(\w+?)_", d.name).group(1)]
        out.append(_region_row("s1", d.name, kernel, {"norm": "rmsnorm"}.get(kernel, kernel), d, m.group(1),
                               b.group(1)))
    with REGION_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REGION_FIELDS)
        w.writeheader()
        w.writerows(out)
    print(f"wrote {REGION_CSV.relative_to(HERE)} ({len(out)} runs)")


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
    import sys
    if "--region" in sys.argv:     # region runs only (the other two files need the pre-region run folders)
        region_runs()
    else:
        edges()
        traces()
        region_runs()
