#!/usr/bin/env python3
"""Kernel HBM bytes per edge from the DRAMSys counters of existing run folders (no new simulation).

    hbm_bytes.py [--force] [--only SUBSTR]... [--print]

For every run folder named by a results CSV (column `run_dir` or `dir`), this reads:
  * run.log: the DRAMSys report per controller at the end of the log (ANSI colour codes stripped),
    `DRAMSysRecordable<i>.controller0  Total Time: <T> ns` (or us / ms: SystemC prints the largest exact unit) and `... AVG BW: <g> Gb/s | ...`. Bytes of
    controller i = g / 8 x T (Gb/s column: resolution 0.005 Gb/s, about +-400 B per controller on a 0.6 ms
    simulation; the GB/s column is too coarse). T is the whole simulation, not the timed window, so the bytes
    include the preload writes and the output-check reads, both outside the timer.
  * arch.py (copied into the run folder): controllers are numbered edge by edge in the order west, north,
    east, south, hbm_chan_placement[e] controllers per edge (H1 [8,0,0,8]: 0-7 west, 8-15 south).
  * preload.h: every preloaded array with its edge and size (`#define X_ADDR (...)  // west, 491520 B`),
    written by the kernel repo's hbm_layout.py. All of them are written once by the preload (inputs, weights,
    the zero output buffer *_EADDR and the golden *_GADDR).
  * the kernel header (<kernel>.h): sizes the output check reads. The check (kernel repo
    implementation/sw/<Kernel>/main.c, common/fp16_check.h) runs after the timer and DMAs, row by row, the
    same number of bytes from the output (*_EADDR) and the golden (*_GADDR):
      gemm  : GEMM_M_VALID rows x GEMM_N_VALID elements (row stride GEMM_N_SIZE; both check paths)
      attn  : BATCH x HEAD_GROUP x Q_SEQ x SPECULATIVE x (NUM_HEAD / HEAD_GROUP) rows x HEAD_DIM
      elt, lnorm, norm : <P>_M_SIZE x <P>_N_SIZE
      acti, rope : <P>_M_SIZE x <P>_N_SIZE if <P>_FP16 is defined (the check is compiled only then), else none
    2 bytes per element (fp16).

kernel bytes on an edge = DRAMSys bytes - preload bytes - check-read bytes on that edge (measured). The read /
write split is not in the DRAMSys report, so it is not given.

Columns per edge (west, south: the H1 edges with channels; another edge with traffic is an error): chan_<e>
(controllers), dramsys_<e>, preload_<e>, check_<e>, kernel_<e>, unique_<e> (bytes of the arrays the kernel
touches on that edge: every preload.h array but the golden, at the run's padded size); kernel_total, unique_total;
res_edge = the largest counter error of one edge: AVG BW is printed to 0.01 Gb/s, so +-0.005 Gb/s per controller
x the simulated time x the controllers of the edge (1.5 to 40 kB). Over the 1,130 parsed runs (2026-12-02),
the lowest kernel_<e> - unique_<e> is -0.99 res_edge.

Status per run: ok; missing log (no run.log, e.g. --trace-only folders); no dramsys (log without the report:
failed or timed-out run); negative (kernel bytes below -res_edge on some edge: the subtraction does not hold);
unknown kernel.

Validation (2026-12-02, one run per kernel type, see LOG.md S0): kernels that read each input once and write
the output once reconcile with the preload sizes within res_edge; the excess elsewhere is real re-reads (GEMM X
or W bands, attention K/V per group, a bias row or LayerNorm gamma / beta per cluster, RoPE's 4-byte position
reads as whole DRAM bursts).

Output: results/hbm_bytes_h1.csv, one row per run folder. Resumable: a folder whose run.log size and mtime
match the existing row is not parsed again (--force re-parses all).
"""
import argparse
import csv
import importlib.util
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = RES / "hbm_bytes_h1.csv"
EDGES = ("west", "north", "east", "south")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
# Total Time is a SystemC sc_time: printed in the largest unit that holds it exactly ("885973 ns", "2573 us")
RE_T = re.compile(r"DRAMSysRecordable(\d+)\.controller0\s+Total Time:\s+([\d.]+)\s*(fs|ps|ns|us|ms|s)\b")
TIME_NS = {"fs": 1e-6, "ps": 1e-3, "ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}
RE_BW = re.compile(r"DRAMSysRecordable(\d+)\.controller0\s+AVG BW:\s+([\d.]+)\s*Gb/s")
RE_PRE = re.compile(r"#define\s+(\w+)\s+\(\(uint64_t\)0x[0-9a-f]+\)\s*//\s*(\w+),\s*(\d+)\s*B")
RE_DEF = re.compile(r"#define\s+(\w+)\s+\(\(uint64_t\)(\d+)\)")
HEADER_KERNEL = {"gemm.h": "gemm", "attn.h": "attn", "elt.h": "elt", "acti.h": "acti", "lnorm.h": "lnorm",
                 "norm.h": "norm", "rope.h": "rope"}
TAIL_BYTES = 64 * 1024      # the DRAMSys report is the last ~70 lines of run.log

FIELDS = (["run_dir", "kernel", "status", "log_size", "log_mtime", "sim_ns"]
          + [f"{q}_{e}" for q in ("chan", "dramsys", "preload", "check", "kernel", "unique") for e in ("west", "south")]
          + ["kernel_total", "unique_total", "res_edge", "out_edge", "note"])


def _tail(path: Path, n: int = TAIL_BYTES) -> str:
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - n))
        return ANSI.sub("", f.read().decode("utf-8", "replace"))


def _arch_placement(d: Path) -> list[int]:
    spec = importlib.util.spec_from_file_location("run_arch", d / "arch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.FlexClusterArch().hbm_chan_placement)


def dramsys_bytes(d: Path) -> tuple[dict, float, list[int]] | None:
    """Bytes per edge from run.log's DRAMSys report, simulated ns, hbm_chan_placement; None without a report."""
    txt = _tail(d / "run.log")
    t = {int(i): float(v) * TIME_NS[u] for i, v, u in RE_T.findall(txt)}
    bw = {int(i): float(v) for i, v in RE_BW.findall(txt)}
    if not t or set(t) != set(bw):
        return None
    place = _arch_placement(d)
    assert sum(place) == len(t), f"{d}: {len(t)} controllers in run.log, hbm_chan_placement {place}"
    out, i = {}, 0
    for e, n in zip(EDGES, place):
        out[e] = sum(bw[j] / 8 * t[j] for j in range(i, i + n))
        i += n
    return out, max(t.values()), place


def preload(d: Path) -> dict[str, tuple[str, int]]:
    """{array define name: (edge, bytes)} from preload.h."""
    return {n: (e, int(b)) for n, e, b in RE_PRE.findall((d / "preload.h").read_text())}


def kernel_of(d: Path) -> str | None:
    for h, k in HEADER_KERNEL.items():
        if (d / h).exists():
            return k
    return None


def check_bytes(d: Path, kern: str) -> int:
    """Bytes the output check reads from each of output and golden (same count from both)."""
    txt = (d / f"{kern}.h").read_text()
    v = {n: int(x) for n, x in RE_DEF.findall(txt)}
    P = kern.upper()
    if kern == "gemm":
        return 2 * v["GEMM_M_VALID"] * v["GEMM_N_VALID"]
    if kern == "attn":
        rows = (v["ATTN_BATCH_SIZE"] * v["ATTN_NUM_HEAD_GROUP"] * v["ATTN_Q_SEQUENCE_LENGTH"]
                * v["ATTN_SPECULATIVE_LENGTH"] * (v["ATTN_NUM_HEAD"] // v["ATTN_NUM_HEAD_GROUP"]))
        return 2 * rows * v["ATTN_HEAD_DIMEMSION"]
    if kern in ("acti", "rope") and not re.search(rf"#define\s+{P}_FP16\b", txt):
        return 0
    return 2 * v[f"{P}_M_SIZE"] * v[f"{P}_N_SIZE"]


def parse(run_dir: str) -> dict:
    d = Path(os.path.expandvars(run_dir))       # run_dir may be "$SHVLA_DATA/..." (region_sweep sets s7b, h1b)
    row = dict(run_dir=run_dir, kernel="", status="", note="")
    log = d / "run.log"
    if not log.exists():
        return dict(row, status="missing log")
    st = log.stat()
    row.update(log_size=st.st_size, log_mtime=int(st.st_mtime))
    kern = kernel_of(d)
    if kern is None or not (d / "preload.h").exists():
        return dict(row, status="unknown kernel")
    row["kernel"] = kern
    ds = dramsys_bytes(d)
    if ds is None:
        return dict(row, status="no dramsys")
    dram, sim_ns, place = ds
    row.update(sim_ns=int(sim_ns), chan_west=place[0], chan_south=place[3],
               # largest rounding error of one edge's DRAMSys bytes: AVG BW printed to 0.01 Gb/s, so +-0.005 Gb/s
               # per controller, times the simulated time
               res_edge=round(max(place) * 0.005 / 8 * sim_ns))
    pre = preload(d)
    pre_e = {e: 0 for e in EDGES}
    uniq_e = {e: 0 for e in EDGES}       # arrays the kernel touches: all but the golden, at the run's (padded) size
    for n, (e, b) in pre.items():
        pre_e[e] += b
        if not n.endswith("_GADDR"):
            uniq_e[e] += b
    chk = check_bytes(d, kern)
    out_name = next(n for n in pre if n.endswith("_EADDR"))
    gold_name = next(n for n in pre if n.endswith("_GADDR"))
    chk_e = {e: 0 for e in EDGES}
    chk_e[pre[out_name][0]] += chk
    chk_e[pre[gold_name][0]] += chk
    other = [e for e in EDGES if e not in ("west", "south") and (dram[e] or pre_e[e])]
    assert not other, f"{run_dir}: traffic on {other}; this table has west and south columns only (H1)"
    neg = []
    for e in ("west", "south"):
        kb = dram[e] - pre_e[e] - chk_e[e]
        row.update({f"dramsys_{e}": round(dram[e]), f"preload_{e}": pre_e[e], f"check_{e}": chk_e[e],
                    f"kernel_{e}": round(kb), f"unique_{e}": uniq_e[e]})
        if kb < -row["res_edge"]:
            neg.append(f"{e} {kb:,.0f} B")
    row["kernel_total"] = row["kernel_west"] + row["kernel_south"]
    row["unique_total"] = uniq_e["west"] + uniq_e["south"]
    row["out_edge"] = pre[out_name][0]
    row["status"] = "negative" if neg else "ok"
    row["note"] = "; ".join(neg)
    return row


def result_dirs() -> list[str]:
    """Every run folder named by a results CSV (column run_dir or dir), in file order, without repeats."""
    seen = {}
    for f in sorted(RES.glob("*.csv")):
        if f == OUT:
            continue
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                d = (r.get("run_dir") or r.get("dir") or "").strip()
                if d:
                    seen.setdefault(d, None)
    return list(seen)


def load(path: Path = OUT) -> dict[str, dict]:
    """The table keyed by run folder (values as strings, as in the CSV)."""
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {r["run_dir"]: r for r in csv.DictReader(f)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--force", action="store_true", help="re-parse every folder")
    ap.add_argument("--only", action="append", default=[], help="only folders containing this text")
    ap.add_argument("--print", action="store_true", help="print the rows parsed in this call")
    ap.add_argument("--out", help="output table instead of results/hbm_bytes_h1.csv (H1b: results/hbm_bytes_h1b.csv with --only stage1-h1b)")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = Path(a.out).resolve()
    old = {} if a.force else load(OUT)
    rows, n_new = {}, 0
    for d in result_dirs():
        if a.only and not any(s in d for s in a.only):
            if d in old:
                rows[d] = old[d]
            continue
        log = Path(os.path.expandvars(d)) / "run.log"
        o = old.get(d)
        if o and log.exists() and o.get("log_size") == str(log.stat().st_size) \
                and o.get("log_mtime") == str(int(log.stat().st_mtime)):
            rows[d] = o
            continue
        if o and not log.exists() and o["status"] == "missing log":
            rows[d] = o
            continue
        rows[d] = parse(d)
        n_new += 1
        if a.print:
            print({k: v for k, v in rows[d].items() if v not in ("", None)})
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for d in sorted(rows):
            w.writerow({k: rows[d].get(k, "") for k in FIELDS})
    st = {}
    for r in rows.values():
        st[r["status"]] = st.get(r["status"], 0) + 1
    print(f"{OUT.relative_to(HERE.parent.parent)}: {len(rows)} run folders ({n_new} parsed now); "
          + ", ".join(f"{k} {v}" for k, v in sorted(st.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
