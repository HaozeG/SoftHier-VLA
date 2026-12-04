#!/usr/bin/env python3
"""Where the time goes inside a kernel: per-cluster unit breakdown of Perfetto traces (stage-1 submesh mapping, S9).

    trace_breakdown.py list           targets and whether a trace exists
    trace_breakdown.py run            trace the missing targets (run_kernel.sh --trace-only), one at a time
    trace_breakdown.py parse          -> results/trace_breakdown_h1.json (committed; the analysis page
                                         docs/analysis/trace-breakdown-h1.md builds from it without the traces)

Targets: the W1 keys of the revised h1_psweep plan (region_pick_h1.csv ref_8x8) that dominate W1 time
(count x measured ns), at 8 x 8 (the h1_psweep pick) and on the 4 x 4 region (region_pick_h1.csv), plus three GEMM
keys on 8 x 4. 8 x 8 picks reuse the stage-1 trace (traces_h1.csv, "plan:" rows) when the pick did not change in
S2b (non-splitK: the region kernel gives the same time, S2); the R-C5b keys (splitK, and the S2b reselection) are
retraced from the fixed-kernel run folder (baseline_s2b_h1.csv run_dir_fixed). Region picks are traced from their
run folder. New traces: $SHVLA_DATA/stage1-h1/traces/s9/<region>/<key>/<cand>/. Environment as region_sweep.py
(`source infra/env.sh`; KREPO = the region kernel checkout; SHVLA_ROOT = the main checkout for the arch file).

Parse (measured: event intervals and the run's Execution period; everything derived from them is inference):
the kernel window is [t0, t0 + T] as in trace_summary.py (t0 = first RedMulE / iDMA / Spatz event, T = the traced
run's Execution period). Per cluster of the region: union busy ns of RedMulE, iDMA, Spatz (any of the pe<n>/spatz
tracks), cluster sync (the cluster_registers "Cluster Sync" events: time inside the hardware barrier), their
overlaps, sync not covered by a unit, and the remainder (scalar control, waiting outside the barrier, idle).
Active cluster = any RedMulE / iDMA / Spatz event in the window. Critical cluster = the active cluster whose last
unit event ends latest. RedMulE calls give padded MACs (M-N-K of each call) and the in-call utilization
(MACs / (cycles x 1,024)). iDMA transfers are grouped as in cost_inputs.trace (load / store per tensor, bcast,
red); HBM transfers are attributed to an edge (preload.h places each tensor on an edge): bytes, mean rate and the share of
the window with at least one transfer of that edge in flight.
The perfetto.json files are read line by line (the 8 x 8 vision attention trace is 0.5 GB).
"""
import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "workload-modeling"))
import cost_inputs as CI  # noqa: E402
from workload_modeling import region as RG  # noqa: E402
from workload_modeling.region import Region  # noqa: E402

RES = HERE / "results"
OUT = RES / "trace_breakdown_h1.json"
DATA = Path(os.environ.get("SHVLA_DATA", Path.home() / ".cache/softhier-vla")) / "stage1-h1"
TRACES = DATA / "traces" / "s9"
MESH_X = RG.FULL.rx
KEYS = ["expert.gemm_50x2048x720", "vision.flatattention_12x1024x1024x64", "vision.gemm_1024x768x3072",
        "vision.gemm_1024x3072x768", "vision.gemm_1024x768x768_zto_pZs", "expert.gemm_50x720x2048",
        "vision.gelu_1024x3072", "expert.gemm_50x960x720_zto", "expert.gemm_50x720x960_xfrom",
        "expert.flatattention_15x50x291x64", "vision.eltwise_bias_1024x3072", "vision.addi_1024x768_pIsOs"]
KEYS_8X4 = ["expert.gemm_50x2048x720", "vision.gemm_1024x768x3072", "vision.gemm_1024x768x768_zto_pZs"]
# traced last: the 4 x 4 vision attention (251 us, the largest trace)
LAST = ("4x4", "vision.flatattention_12x1024x1024x64")
HBM_EDGE_GBPS = 512.0           # 8 channels x 64 GB/s per edge (arch_h1.py hbm_chan_placement [8,0,0,8])
TL_STEPS = 3                    # timeline: this many RedMulE calls of one cluster


# ------------------------------------------------------------------------------------------------ targets
def targets():
    picks = {(r["key"], r["region"]): r for r in csv.DictReader(open(RES / "region_pick_h1.csv"))}
    fixed = {r["key"]: r for r in csv.DictReader(open(RES / "baseline_s2b_h1.csv")) if r["group"] == "h1_psweep"}
    stage1 = {r["name"]: r for r in csv.DictReader(open(RES / "traces_h1.csv"))}
    vid = {r["key"]: r["vid"] for r in csv.DictReader(open(RES / "plan_sweep_pick_w1_h1.csv"))}
    out = []
    for k in KEYS:
        p = picks[(k, "4x4")]
        f = fixed[k]
        assert f["cand"] == p["ref_8x8_cand"] and int(f["ns"]) == int(p["ref_8x8_ns"]), k
        base = dict(key=k, kernel=p["kernel"], count=int(p["count"]), region="8x8", cand=p["ref_8x8_cand"],
                    measured_ns=int(p["ref_8x8_ns"]))
        if f["run_dir_fixed"] and f["attribution"] != "identical":
            src = Path(f["run_dir_fixed"])
            out.append(dict(base, src=str(src), dir=str(TRACES / "8x8" / k / base["cand"]), how="retrace (fixed kernel)",
                            hbm_dirs=[str(src), f["run_dir"]]))
        else:
            name = f"plan:plan_sweep/{vid[k]}/{base['cand']}"
            s = stage1[name]
            assert s["status"] == "ok", name
            out.append(dict(base, src="", dir=s["dir"], how="stage-1 trace",
                            hbm_dirs=[x for x in (f["run_dir_fixed"], f["run_dir"]) if x]))
        for R in ("4x4",) + (("8x4",) if k in KEYS_8X4 else ()):
            p = picks[(k, R)]
            out.append(dict(key=k, kernel=p["kernel"], count=int(p["count"]), region=R, cand=p["cand"],
                            measured_ns=int(p["measured_ns"]), src=p["run_dir"],
                            dir=str(TRACES / R / k / p["cand"]), how="trace (region kernel)", hbm_dirs=[p["run_dir"]]))
    out.sort(key=lambda t: (t["region"], t["key"]) == LAST)
    return out


def cmd_list(a):
    for t in targets():
        have = (Path(t["dir"]) / "perfetto.json").exists()
        print(f"{t['region']:4} {t['key']:42} {t['cand']:34} {t['measured_ns']:>7} {t['how']:24} "
              f"{'have' if have else 'MISSING'}")


def cmd_run(a):
    env = dict(os.environ)
    env.setdefault("SHVLA_SIM_TIMEOUT", "3600")
    arch = env.get("SHVLA_ARCH") or str(Path(env.get("SHVLA_ROOT", HERE.parents[1])) /
                                        "infra/kernel-runs/arch/arch_h1.py")
    for t in targets():
        d = Path(t["dir"])
        if (d / "perfetto.json").exists() or not t["src"]:
            continue
        if a.only and a.only not in f"{t['region']}/{t['key']}":
            continue
        d.mkdir(parents=True, exist_ok=True)
        cfg = Path(t["src"]) / "kernel_cfg.py"
        print(f"[{t['region']}/{t['key']}/{t['cand']}] tracing ...", flush=True)
        t0 = time.time()
        p = subprocess.run([str(HERE / "run_kernel.sh"), t["kernel"], str(cfg), str(d), "--trace-only",
                            "--arch", arch], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        (d / "run_kernel.out").write_text(f"exit {p.returncode}\n{p.stdout}")
        print(f"   {time.time() - t0:.0f} s, exit {p.returncode}", flush=True)


# ------------------------------------------------------------------------------------------------ parse
F_PID = re.compile(r'^\s*"pid": "?([^",]*)"?,?\s*$')
F_TID = re.compile(r'^\s*"tid": "?([^",]*)"?,?\s*$')
F_TS = re.compile(r'^\s*"ts": ([0-9.eE+-]+),?\s*$')
F_DUR = re.compile(r'^\s*"dur": ([0-9.eE+-]+),?\s*$')
F_PH = re.compile(r'^\s*"ph": "(\w)",?\s*$')
F_INFO = re.compile(r'^\s*"info": "(.*)"\s*$')
RM_INFO = re.compile(r"uti = ([0-9.]+).*M-N-K = (\d+)-(\d+)-(\d+)")


def stream_events(path: Path):
    """(cluster, unit, track, start ns, end ns, info) of every 'X' event on a cluster track; unit is redmule, idma,
    spatz or sync. The file is pretty-printed JSON, one field per line; each event starts with its "name" line."""
    cur = {}

    def emit(c):
        if c.get("ph") != "X" or not str(c.get("pid", "")).startswith("cluster_"):
            return None
        tid = c.get("tid", "")
        u = ("redmule" if tid == "redmule" else "idma" if tid == "idma" else "sync" if tid == "cluster sync"
             else "spatz" if tid.endswith("/spatz") else None)
        if u is None:
            return None
        s = float(c["ts"]) * 1000.0
        return (int(c["pid"][8:]), u, tid, s, s + float(c["dur"]) * 1000.0,
                c.get("info", "") if u in ("redmule", "idma") else "")
    with open(path, errors="replace") as f:
        for line in f:
            if '"name":' in line and line.lstrip().startswith('"name"'):
                e = emit(cur) if cur else None
                if e:
                    yield e
                cur = {}
                continue
            for k, rx in (("ph", F_PH), ("ts", F_TS), ("dur", F_DUR), ("pid", F_PID), ("tid", F_TID)):
                if line.lstrip().startswith(f'"{k}"'):
                    m = rx.match(line)
                    if m:
                        cur[k] = m.group(1)
                    break
            else:
                if '"info"' in line:
                    m = F_INFO.match(line)
                    if m:
                        cur["info"] = m.group(1).encode().decode("unicode_escape")
    e = emit(cur) if cur else None
    if e:
        yield e


def union(iv, lo, hi):
    """Merged [s, e) intervals clipped to [lo, hi)."""
    out = []
    for s, e in sorted(iv):
        s, e = max(s, lo), min(e, hi)
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def length(m):
    return sum(e - s for s, e in m)


def inter(a, b):
    """Length of the intersection of two merged interval lists."""
    i = j = 0
    tot = 0.0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s:
            tot += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def period_of(d: Path):
    for n in ("run.log", "runv.log"):
        p = d / n
        if p.exists():
            with open(p, errors="replace") as f:
                for line in f:
                    m = re.search(r"Execution period is (\d+) ns", line)
                    if m:
                        return int(m.group(1))
    return None


def hbm_row(run_dir):
    for r in csv.DictReader(open(RES / "hbm_bytes_h1.csv")):
        if r["run_dir"] == run_dir and r["status"] == "ok":
            return {e: int(r[f"kernel_{e}"]) for e in ("west", "south")}
    return None


def med(xs):
    return round(statistics.median(xs), 1) if xs else None


def analyse(t):
    d = Path(t["dir"])
    R = Region.parse(t["region"])
    inr = [y * MESH_X + x for x, y in R.cluster_xy()]
    T = period_of(d)
    ev = {}
    rm_calls, dma = [], []
    for c, u, tid, s, e, info in stream_events(d / "perfetto.json"):
        ev.setdefault((c, u), []).append((s, e))
        if u == "redmule":
            m = RM_INFO.search(info)
            rm_calls.append((c, s, e, float(m.group(1)), int(m.group(2)) * int(m.group(3)) * int(m.group(4))))
        elif u == "idma":
            dma.append((c, s, e, info))
    t0 = min(s for (c, u), iv in ev.items() if u != "sync" for s, _ in iv)
    t1 = t0 + T
    pl = CI.preload(d)
    clusters = {}
    for c in range(RG.FULL.n_clusters):
        m = {u: union(ev.get((c, u), []), t0, t1) for u in ("redmule", "idma", "spatz", "sync")}
        if not any(m[u] for u in ("redmule", "idma", "spatz")):
            continue
        work = union(m["redmule"] + m["idma"] + m["spatz"], t0, t1)
        allu = union(work + m["sync"], t0, t1)
        last = max(e for u in ("redmule", "idma", "spatz") for _, e in m[u])
        clusters[c] = dict(redmule=length(m["redmule"]), idma=length(m["idma"]), spatz=length(m["spatz"]),
                           sync=length(m["sync"]), rm_dma=inter(m["redmule"], m["idma"]),
                           rm_spatz=inter(m["redmule"], m["spatz"]), dma_spatz=inter(m["idma"], m["spatz"]),
                           work=length(work), sync_only=length(allu) - length(work), rest=T - length(allu),
                           end=last - t0, in_region=c in inr)
    act = [c for c in clusters if clusters[c]["in_region"]]
    crit = max(act, key=lambda c: clusters[c]["end"])
    # typical cluster: the active cluster with the median iDMA busy (on SUMMA GEMMs a cluster that loads nothing)
    typ = sorted(act, key=lambda c: (clusters[c]["idma"], c))[len(act) // 2]
    keys = ("redmule", "idma", "spatz", "sync", "rm_dma", "rm_spatz", "dma_spatz", "work", "sync_only", "rest", "end")
    frac = lambda v: round(v / T, 4)
    median = {k: frac(statistics.median(clusters[c][k] for c in act)) for k in keys}
    critical = {k: frac(clusters[crit][k]) for k in keys}
    # RedMulE calls inside the window
    calls = [x for x in rm_calls if t0 <= x[1] < t1]
    mac = sum(x[4] for x in calls)
    rm_ns = sum(x[2] - x[1] for x in calls)
    uti_printed = sum(x[3] * (x[2] - x[1]) for x in calls) / rm_ns if rm_ns else None
    # iDMA: groups as cost_inputs.trace; HBM transfers per edge (bytes, and the time with >= 1 transfer outstanding)
    groups = {}
    hbm_iv = {"west": [], "south": []}
    hbm_tot = {"west": 0.0, "south": 0.0}
    for c, s, e, info in dma:
        if not (t0 <= s < t1):
            continue
        for ty, src, dst, rep, size in CI.TXN.findall(CI.ANSI.sub("", info)):
            src, dst, size = int(src, 16), int(dst, 16), int(size, 16)
            rep = int(rep, 16) if rep else 1
            k = CI.kind(src, dst)
            if k not in ("load", "bcast", "red", "store"):
                continue
            nm, edge = "", None
            if k in ("load", "store"):
                a_ = src if k == "load" else dst
                hit = next(((n, v[2]) for n, v in pl.items() if v[0] <= a_ < v[0] + v[1]), ("?", None))
                nm, edge = hit
                if re.match(r"(Z|O)_[EG]$", nm) and k == "load":
                    continue            # the output check reading back output / golden
            b = size * rep
            groups.setdefault(f"{k}:{nm}" if nm else k, []).append((e - s, b, CI.burst_bytes(size) * rep, c))
            if edge in hbm_iv:
                hbm_tot[edge] += b
                hbm_iv[edge].append((s, e))
    dma_groups = {g: dict(n=len(v), clusters=len({x[3] for x in v}), dur=med([x[0] for x in v]),
                          bytes=statistics.median(x[1] for x in v),
                          dur_minus_link=med([x[0] - x[2] / CI.LINK for x in v]),
                          gbps=round(statistics.median(x[1] / x[0] for x in v if x[0] > 0), 1))
                  for g, v in sorted(groups.items())}
    # mean = trace bytes / T (the trace's BWU_traffic numerator); outstanding = share of the window with at least one
    # HBM transfer of that edge in flight; rate while outstanding = bytes / outstanding time (what the edge delivers
    # while it has work; far below the peak = latency-bound, near it = bandwidth-bound)
    hbm = {}
    for e_ in hbm_iv:
        out_ns = length(union(hbm_iv[e_], t0, t1))
        hbm[e_] = dict(trace_bytes=round(hbm_tot[e_]), mean_gbps=round(hbm_tot[e_] / T, 1),
                       bwu_trace=round(hbm_tot[e_] / T / HBM_EDGE_GBPS, 4), outstanding=round(out_ns / T, 4),
                       gbps_while_outstanding=round(hbm_tot[e_] / out_ns, 1) if out_ns else None,
                       transfers=len(hbm_iv[e_]))
    # MFU as a product: region RedMulE busy (all clusters of the region, inactive ones at 0) x in-call utilization x
    # logical / padded MACs (= the measured MFU at the traced time, up to the uti rounding)
    lmac = logical_mac(t["key"])
    mfu = None
    if lmac and rm_ns:
        busy_r = rm_ns / (len(inr) * T)
        mfu = dict(logical_mac=lmac, busy_region=round(busy_r, 4), uti_call=round(mac / (1024.0 * rm_ns), 4),
                   pad=round(lmac / mac, 4), product=round(busy_r * mac / (1024.0 * rm_ns) * lmac / mac, 4),
                   measured=round(lmac / (1024.0 * len(inr) * t["measured_ns"]), 4))
    meas = next((h for h in map(hbm_row, t["hbm_dirs"]) if h), None)
    ent = dict(key=t["key"], kernel=t["kernel"], count=t["count"], region=t["region"], cand=t["cand"],
               measured_ns=t["measured_ns"], traced_ns=T, trace_dir=str(d), how=t["how"],
               src_run=t["src"], commit=(d / "kernel_repo_commit.txt").read_text().split()[0]
               if (d / "kernel_repo_commit.txt").exists() else "",
               n_region=len(inr), active_in_region=len(act),
               active_outside_region=len([c for c in clusters if not clusters[c]["in_region"]]),
               critical_cluster=crit, median=median, critical=critical,
               phases=phases(ev, rm_calls, crit, t0, t1),
               redmule=dict(calls=len(calls), padded_mac=mac, call_ns_sum=round(rm_ns),
                            uti_w=round(mac / (1024.0 * rm_ns), 4) if rm_ns else None,
                            uti_printed_w=round(uti_printed, 4) if rm_ns else None,
                            call_ns_median=med([x[2] - x[1] for x in calls])),
               dma=dma_groups, hbm=hbm, typical_cluster=typ, mfu=mfu,
               timeline=timeline(ev, rm_calls, crit, typ, t0, t1))
    if t["kernel"] == "gemm":
        ent["ksteps"] = ksteps(ev, rm_calls, crit, t0, t1)
        ent["model"] = gemm_model(t, d, R)
    if meas:
        ent["hbm_bytes_measured"] = meas
        ent["bwu_measured"] = {e_: round(meas[e_] / t["measured_ns"] / HBM_EDGE_GBPS, 4) for e_ in meas}
    ent["header_region_ok"] = RG.header_region_ok(d, t["kernel"], R)
    return ent


def logical_mac(key):
    """MACs of the operator from its run-key shape: GEMM M x N x K; FlatAttention heads x Sq x Skv x d, twice
    (Q K^T and P V). None for row kernels."""
    m = re.search(r"\.gemm_(\d+)x(\d+)x(\d+)", key)
    if m:
        return int(m[1]) * int(m[2]) * int(m[3])
    m = re.search(r"\.flatattention_(\d+)x(\d+)x(\d+)x(\d+)", key)
    if m:
        return 2 * int(m[1]) * int(m[2]) * int(m[3]) * int(m[4])
    return None


def gemm_model(t, d, R):
    """S5 GEMM model terms of the traced setting (estimate; region_sweep.cmd_traces): per K step t_call, t_dma
    (loads + multicast), fitted c_k; counts; and the per-K-step residual measured - every term except c_k."""
    import region_sweep as RS
    from workload_modeling import cost_model as CM
    c = RS.PR_cfg(d)
    vs, pick = RS.w1()
    e = RS.gemm_edges(vs[pick[t["key"]]["vid"]][1])
    Pm = RS.params()
    m = CM.gemm_terms(*c, RS.G.ARCH, Pm, R, e)
    full = CM.gemm_ns(*c, RS.G.ARCH, Pm, R, e)
    meas = t["measured_ns"]
    return dict(strategy=c[9], tile=list(c[3:6]), group=list(c[6:9]), padded=list(c[:3]),
                t_call=round(m["t_call"], 1), t_dma=round(m["t_dma"], 1), n_kstep=m["n_kstep"],
                n_mnstep=m["n_mnstep"], k_iter=m["k_iter"], t_red=round(m["t_red"], 1), t_hbm=round(m["t_hbm"], 1),
                c_k=Pm.gemm_kstep, c_mn=Pm.gemm_mnstep, c_mn_red=Pm.gemm_mnstep_red, c_0=Pm.gemm_call,
                est_ns=round(full["est_ns"]),
                kstep_residual=round((meas - m["t_pipe0"] - Pm.gemm_call - Pm.gemm_mnstep * m["n_mnstep"]
                                      - Pm.gemm_mnstep_red * m["n_mnstep_red"]) / m["n_kstep"], 1))


def phases(ev, rm_calls, c, t0, t1):
    """One cluster's kernel in phases (ns from the window start): first RedMulE call start (before it: prologue,
    the first loads), last call end, last unit event end (after the last call: epilogue, store / reduction; after
    the last event: the closing barrier and the timer stop)."""
    calls = sorted((s, e) for cc, s, e, *_ in rm_calls if cc == c and t0 <= s < t1)
    last = max(e for u in ("redmule", "idma", "spatz") for _, e in union(ev.get((c, u), []), t0, t1))
    return dict(first_call=round(calls[0][0] - t0, 1) if calls else None,
                last_call_end=round(calls[-1][1] - t0, 1) if calls else None, last_event=round(last - t0, 1),
                n_calls=len(calls))


def ksteps(ev, rm_calls, c, t0, t1):
    """GEMM K steps of one cluster: start-to-start interval of consecutive RedMulE calls, and inside it the RedMulE
    call, the iDMA busy, the cluster sync not overlapped by iDMA / RedMulE, and the rest (median over steps)."""
    calls = sorted((s, e) for cc, s, e, _, _ in rm_calls if cc == c and t0 <= s < t1)
    dm = union(ev.get((c, "idma"), []), t0, t1)
    sy = union(ev.get((c, "sync"), []), t0, t1)
    rows = []
    for (s, e), (s2, _) in zip(calls, calls[1:]):
        step = s2 - s
        d_ = length(union([(a, b) for a, b in dm], s, s2))
        y = union(sy, s, s2)
        busy = union([(s, e)] + [(a, b) for a, b in dm if b > s and a < s2], s, s2)
        y_only = length(y) - inter(y, busy)
        rows.append((step, e - s, d_, y_only, step - length(busy) - y_only, inter([[s, e]], union(dm, s, s2))))
    if not rows:
        return None
    k = ("step", "call", "dma", "sync_only", "rest", "call_dma_overlap")
    return dict(n=len(rows), **{x: med([r[i] for r in rows]) for i, x in enumerate(k)},
                step_p90=round(sorted(r[0] for r in rows)[int(0.9 * (len(rows) - 1))], 1),
                step_sum=round(sum(r[0] for r in rows)))


def timeline(ev, rm_calls, crit, typ, t0, t1):
    """Intervals (ns from the window start) of two clusters' units (the critical and the typical one) over a few
    RedMulE calls of the critical cluster, or the whole window (few calls, row kernels), for the ASCII timeline."""
    calls = sorted(s for cc, s, *_ in rm_calls if cc == crit and t0 <= s < t1)
    if len(calls) > TL_STEPS + 2:
        i = min(2, len(calls) - TL_STEPS - 1)
        lo, hi = calls[i] - 200.0, calls[i + TL_STEPS] - 200.0
    else:
        lo, hi = t0, t1
    out = dict(lo=round(lo - t0, 1), hi=round(hi - t0, 1), clusters={})
    for name, c in (("critical", crit), ("typical", typ)):
        out["clusters"][name] = dict(cluster=c, **{u: [[round(s - t0, 1), round(e - t0, 1)]
                                                      for s, e in union(ev.get((c, u), []), lo, hi)]
                                                   for u in ("redmule", "idma", "spatz", "sync")})
    return out


def cmd_parse(a):
    out = json.loads(OUT.read_text()) if OUT.exists() and not a.force else {}
    for t in targets():
        name = f"{t['region']}/{t['key']}"
        d = Path(t["dir"])
        if not (d / "perfetto.json").exists():
            print(f"[{name}] no trace, skipped", flush=True)
            continue
        if name in out and out[name].get("trace_dir") == str(d) and not a.force:
            continue
        print(f"[{name}] parsing {d / 'perfetto.json'} ...", flush=True)
        t_ = time.time()
        out[name] = analyse(t)
        e = out[name]
        print(f"   {time.time() - t_:.0f} s; traced {e['traced_ns']} vs measured {e['measured_ns']} "
              f"({(e['traced_ns'] / e['measured_ns'] - 1) * 100:+.2f} %), active {e['active_in_region']}/"
              f"{e['n_region']}, redmule median {e['median']['redmule']:.3f}", flush=True)
        OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"wrote {OUT.relative_to(HERE)} ({len(out)} traces)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "run", "parse"])
    ap.add_argument("--only", default="", help="run: only targets whose '<region>/<key>' contains this")
    ap.add_argument("--force", action="store_true", help="parse: re-parse every trace")
    a = ap.parse_args()
    {"list": cmd_list, "run": cmd_run, "parse": cmd_parse}[a.cmd](a)


if __name__ == "__main__":
    main()
