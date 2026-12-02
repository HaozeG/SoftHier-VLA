"""Fit and validation of the S5 cost model (workload_modeling.cost_model) against the checked runs.

    python -m workload_modeling.cost_fit            print the fitted parameters and the validation

Data (all committed, infra/kernel-runs/results/):
  * GEMM runs: gemm_sweep, gemm_smallm, gemm_upstream, gemm_transpose (the "sweep" sources, as in cost-model-h1.md
    section 5) and plan_runs, plan_sweep (the "plan" sources); status ok and bad == 0. Tensor edges per run from
    tensor_edges_h1.csv, measured kernel bytes per edge from hbm_bytes_h1.csv.
  * FlatAttention runs: attn_sweep (training) and plan_sweep attention rows (held out).
  * GEMM traces: trace_dma_h1.json (per traced run, iDMA transfers by kind; cost_inputs.py).

Fit, in this order (every step deterministic, pure Python):
  1. DRAM burst: the burst size in {32, 64, 128} B whose traffic model has the smallest mean |error| against the
     measured kernel bytes of every checked GEMM run (both edges).
  2. DMA latency, multicast latency, reduction latency: medians over the traced GEMM runs of (transfer time -
     bandwidth part of the model), per transfer kind.
  3. GEMM constants (per call, per K step, per output step, per output step with a group reduction): weighted
     least squares on relative error, t_meas ~ t_pipe0 + c . counts, over the training GEMM runs (sweep sources),
     runs whose model is HBM-bound left out of the fit; constants clipped at 0.
  4. FlatAttention constants (per call, per iteration, per row block, Spatz ns per score element): the same on the
     attn_sweep runs (async runs: which of DMA, RedMulE and Spatz sets the pace is decided with the current
     Spatz value, 5 rounds).
Held out: the plan sources (another run source on the plan's padded, head-major shapes) for both kernels, and
leave-one-shape-out over the 21 sweep shapes for GEMM.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import re
import statistics
from pathlib import Path

from . import constants, cost_model as CM, kernel_model as KM
from .region import FULL

REPO = Path(__file__).resolve().parents[3]
RES = REPO / "infra" / "kernel-runs" / "results"
SWEEP_SRC = (("gemm_sweep_h1.csv", "gemm_sweep"), ("gemm_smallm_h1.csv", "gemm_smallm_sweep"),
             ("gemm_upstream_h1.csv", "gemm_upstream"), ("gemm_transpose_h1.csv", "gemm_transpose"))
PLAN_SRC = (("plan_runs_h1.csv", "plan_runs"), ("plan_sweep_h1.csv", "plan_sweep"))
ATTN_SHAPES = {"12x1024x1024x64": (12, 12), "36x1024x1024x64": (36, 36), "15x241x241x64": (15, 5),
               "15x50x291x64": (15, 5), "15x50x241x64": (15, 5)}
TENSOR = {"X": 0, "W": 1, "Z_E": 2}
ATTN_TENSOR = {"Q": 0, "K": 1, "V": 2, "O_E": 3}


def _rows(name):
    p = RES / name
    return list(csv.DictReader(p.open())) if p.exists() else []


def _ok(r):
    return r.get("status") == "ok" and str(r.get("bad") or "0") == "0" and r.get("time_ns")


def _edges(names: dict, default: tuple, s: str | None) -> tuple:
    if not s:
        return default
    out = list(default)
    for tok in s.split():
        k, e = tok.split(":")
        if k in names:
            out[names[k]] = e
    return tuple(out)


def setting(r: dict) -> tuple:
    sx = int(r.get("scale_x") or r.get("scale")); sy = int(r.get("scale_y") or r.get("scale"))
    return (int(r["m_size"]), int(r["n_size"]), int(r["k_size"]), int(r["m_tile"]), int(r["n_tile"]),
            int(r["k_tile"]), sx, sy, int(r["groups"]), r["strategy"])


# ------------------------------------------------------------------------------------------- data
def gemm_runs() -> list[dict]:
    """Checked GEMM runs, one per run folder: src, shape (sweep sources: the operator shape; transposed runs the
    original shape), group (ranking unit: the sweep shape, or the plan variant id), setting, time, edges, bytes."""
    edges = {r["run_dir"]: r["edges"] for r in _rows("tensor_edges_h1.csv")}
    hbm = {r["run_dir"]: r for r in _rows("hbm_bytes_h1.csv")}
    out, seen = [], set()
    for srcs, kind in ((SWEEP_SRC, "sweep"), (PLAN_SRC, "plan")):
        for name, src in srcs:
            for r in _rows(name):
                if r.get("kernel", "gemm") != "gemm" or not _ok(r) or r["run_dir"] in seen:
                    continue
                seen.add(r["run_dir"])
                shape = r.get("orig_shape") or r.get("shape") or r["key"]
                h = hbm.get(r["run_dir"])
                meas = ({e: float(h[f"kernel_{e}"]) for e in ("west", "south")}
                        if h and h["status"] == "ok" else None)
                out.append(dict(src=src, kind=kind, shape=shape, cand=r["cand"],
                                group=shape if kind == "sweep" else r.get("vid") or r["key"],
                                s=setting(r), t=int(r["time_ns"]), r=r, bytes=meas,
                                edges=_edges(TENSOR, CM.EDGES_GEMM, edges.get(r["run_dir"]))))
    return out


def attn_runs() -> list[dict]:
    edges = {r["run_dir"]: r["edges"] for r in _rows("tensor_edges_h1.csv")}
    out = []
    for name, kind in (("attn_sweep_h1.csv", "train"), ("plan_sweep_h1.csv", "plan")):
        for r in _rows(name):
            if r.get("kernel", "attn") != "attn" or not _ok(r):
                continue
            shape = r.get("shape") or re.search(r"flatattention_(\S+)", r["key"]).group(1)
            hq, hkv = ATTN_SHAPES[shape]
            out.append(dict(kind=kind, shape=shape, group=shape if kind == "train" else r["vid"], cand=r["cand"],
                            hq=hq, hkv=hkv, q_pad=int(r["q_pad"]), kv_pad=int(r["kv_pad"]), sx=int(r["sx"]),
                            sy=int(r["sy"]), Br=int(r["Br"]), Bc=int(r["Bc"]), async_=int(r["async"]),
                            work=float(r["work_ratio"]) if r.get("work_ratio") else None, t=int(r["time_ns"]),
                            edges=_edges(ATTN_TENSOR, CM.EDGES_ATTN, edges.get(r["run_dir"])), r=r))
    return out


def attn_args(x: dict) -> tuple:
    return (x["hq"], x["hkv"], x["q_pad"], x["kv_pad"], 64, x["sx"], x["sy"], x["Br"], x["Bc"], x["async_"])


# ------------------------------------------------------------------------------------------- statistics
def _ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v)
    for k, i in enumerate(o):
        r[i] = k
    return r


def spearman(a, b) -> float:
    ra, rb = _ranks(a), _ranks(b); n = len(a)
    return 1 - 6 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (n * (n * n - 1))


def per_group(xs: list[dict], key: str, min_runs: int = 4) -> list[dict]:
    """Per ranking group: Spearman of x[key] with measured time, measured time of the model's first choice over the
    fastest run, measured / model of the fastest run."""
    out = []
    for gname in sorted({x["group"] for x in xs}):
        g = [x for x in xs if x["group"] == gname]
        if len(g) < min_runs:
            continue
        t = [x["t"] for x in g]
        b = min(g, key=lambda x: x["t"])
        out.append(dict(group=gname, n=len(g), rho=spearman([x[key] for x in g], t),
                        top=min(g, key=lambda x: x[key])["t"] / b["t"], ratio=b["t"] / b[key] if isinstance(b[key], (int, float)) and b[key] else None))
    return out


def summary(pg: list[dict], gap: float = 1.06) -> dict:
    return dict(groups=len(pg), mean_rho=statistics.mean(p["rho"] for p in pg) if pg else float("nan"),
                within=sum(p["top"] <= gap for p in pg),
                ratio_min=min(p["ratio"] for p in pg), ratio_med=statistics.median(p["ratio"] for p in pg),
                ratio_max=max(p["ratio"] for p in pg))


def _solve(M, v):
    n = len(v)
    A = [row[:] + [v[i]] for i, row in enumerate(M)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(A[r][c]))
        A[c], A[p] = A[p], A[c]
        if abs(A[c][c]) < 1e-12:
            continue
        for r in range(n):
            if r != c:
                f = A[r][c] / A[c][c]
                A[r] = [a - f * b for a, b in zip(A[r], A[c])]
    return [A[i][n] / A[i][i] if abs(A[i][i]) > 1e-12 else 0.0 for i in range(n)]


def wls(rows: list[tuple[float, float, list[float]]]) -> list[float]:
    """min sum ((t - base - c.x) / t)^2 over c >= 0 (active set: drop a negative coefficient and refit)."""
    k = len(rows[0][2])
    free = list(range(k))
    while True:
        M = [[0.0] * len(free) for _ in free]; v = [0.0] * len(free)
        for t, base, x in rows:
            w = 1.0 / (t * t)
            xs = [x[i] for i in free]
            for i in range(len(free)):
                v[i] += w * xs[i] * (t - base)
                for j in range(len(free)):
                    M[i][j] += w * xs[i] * xs[j]
        sol = _solve(M, v)
        if all(s >= 0 for s in sol) or not free:
            c = [0.0] * k
            for i, s in zip(free, sol):
                c[i] = s
            return c
        free = [f for f, s in zip(free, sol) if s >= 0]


# ------------------------------------------------------------------------------------------- fits
def fit_burst(runs, P0) -> tuple[int, dict]:
    """Step 1. Returns the chosen burst and, per candidate, the mean |relative error| of the per-edge bytes (the mean,
    not the median: the candidates differ on the short or misaligned rows, a minority)."""
    scores = {}
    for b in (32, 64, 128):
        P = dataclasses.replace(P0, burst=b)
        errs = []
        for x in runs:
            if not x["bytes"]:
                continue
            mb = CM.gemm_traffic(*x["s"], P, x["edges"])
            errs += [abs(x["bytes"][e] / mb[e] - 1) for e in mb if mb[e] > 0]
        scores[b] = statistics.mean(errs)
    return min(scores, key=scores.get), scores


_CAND = re.compile(r"(Nosplit|splitN|splitK)_(?:s(\d+)|x(\d+)y(\d+))g(\d+)_t(\d+)x(\d+)x(\d+)")


def _trace_setting(name: str):
    m = _CAND.search(name.split("/")[-1])
    st, s, sx, sy, g, mt, nt, kt = m.groups()
    sx, sy = (int(s), int(s)) if s else (int(sx), int(sy))
    return st, sx, sy, int(g), int(mt), int(nt), int(kt)


def fit_dma(P, sweep_only: bool = False) -> dict:
    """Step 2. Latencies from the traced GEMM runs (one entry per distinct run: plan traces repeat sweep runs).
    sweep_only: leave out the traces of plan runs (names starting `plan:`), for the held-out check."""
    tr = json.loads((RES / "trace_dma_h1.json").read_text())
    if sweep_only:
        tr = {k: v for k, v in tr.items() if not k.startswith("plan:")}
    load, bc, red, red_rows, seen = [], [], [], [], set()
    for name, v in sorted(tr.items()):
        st, sx, sy, g, mt, nt, kt = _trace_setting(name)
        sig = (v["period_ns"], st, sx, sy, g, mt, nt, kt)
        if sig in seen:
            continue
        seen.add(sig)
        ev = v["events"]
        for tname, n in (("X", g * sy), ("W", g * sx)):
            e = ev.get(f"load:{tname}")
            if e:
                bw = e["burst_bytes"]
                edge = CM.EDGES_GEMM[TENSOR[tname]]
                load.append(e["dur"] - max(bw / P.link_bpns, n * bw / P.edge_bpns[edge]))
        if "bcast" in ev:
            bc.append(ev["bcast"]["dur_minus_link"])
        if "red" in ev and st == "splitK":
            e = ev["red"]
            red.append(e["dur"] - e["burst_bytes"] * CM.reduce_factor(sx, sy, g) / P.link_bpns)
            red_rows.append(dict(setting=f"{st}_x{sx}y{sy}g{g}", bytes=e["burst_bytes"], dur=e["dur"],
                                 rho=CM.reduce_factor(sx, sy, g)))
    return dict(dma_lat=statistics.median(load), n_load=len(load), bcast_lat=statistics.median(bc), n_bcast=len(bc),
                red_lat=statistics.median(red), n_red=len(red), n_traces=len(seen), red_rows=red_rows)


GEMM_C = ("gemm_call", "gemm_kstep", "gemm_mnstep", "gemm_mnstep_red")


def fit_gemm(runs, A, P) -> tuple[Params, int]:
    rows = []
    for x in runs:
        t = CM.gemm_terms(*x["s"], A, P, FULL, x["edges"])
        x["_terms"] = t
        rows.append((x, (x["t"], t["t_pipe0"], [1.0, t["n_kstep"], t["n_mnstep"], t["n_mnstep_red"]])))
    used = [r for _, r in rows]
    for _ in range(5):
        c = wls(used)
        Pn = dataclasses.replace(P, **dict(zip(GEMM_C, c)))
        used = [r for x, r in rows if r[1] + sum(a * b for a, b in zip(c, r[2])) >= x["_terms"]["t_hbm"]]
    return Pn, len(used)


ATTN_C = ("attn_call", "attn_iter", "attn_row", "spatz_elem")


def fit_attn(runs, A, P) -> Params:
    Pn = P
    for _ in range(5):
        rows = []
        for x in runs:
            t = CM.attn_terms(*attn_args(x), A, Pn, FULL, x["edges"])
            base = t["t_rows0"]
            if not x["async_"]:
                base += t["n_iter"] * (t["t_kv"] + t["t_comp"])
                sp = t["n_spatz"]
            elif Pn.spatz_elem * t["elems"] > max(t["t_kv"], t["t_comp"]):
                sp = t["n_spatz"]                                    # async, Spatz-bound iteration
            else:
                base += t["n_iter"] * max(t["t_kv"], t["t_comp"])  # async, Spatz hidden
                sp = 0.0
            rows.append((x["t"], base, [1.0, t["n_iter"], t["n_row"], sp]))
        Pn = dataclasses.replace(Pn, **dict(zip(ATTN_C, wls(rows))))
    return Pn


Params = CM.Params


def seed_params(c: constants.Constants | None = None) -> Params:
    """Parameters with every fitted value zeroed (the fit's starting point; measured values from constants)."""
    P = CM.params(c)
    zero = {f.name: 0.0 for f in dataclasses.fields(P) if f.name not in ("link_bpns", "edge_bpns", "burst")}
    return dataclasses.replace(P, **zero)


@dataclasses.dataclass
class Fit:
    burst: int
    burst_scores: dict
    dma: dict
    P: Params            # all fitted values
    n_gemm_train: int
    n_gemm_fit: int      # training runs not HBM-bound (the rows of the least squares)
    n_attn_train: int


def fit(runs=None, aruns=None, c=None) -> Fit:
    c = c or constants.load()
    A = KM.arch(c)
    runs = runs if runs is not None else gemm_runs()
    aruns = aruns if aruns is not None else attn_runs()
    P = seed_params(c)
    burst, scores = fit_burst(runs, P)
    P = dataclasses.replace(P, burst=burst)
    dma = fit_dma(P)
    P = dataclasses.replace(P, dma_lat=dma["dma_lat"], bcast_lat=dma["bcast_lat"], red_lat=dma["red_lat"])
    train = [x for x in runs if x["kind"] == "sweep"]
    P, nfit = fit_gemm(train, A, P)
    atrain = [x for x in aruns if x["kind"] == "train"]
    P = fit_attn(atrain, A, P)
    return Fit(burst, scores, dma, P, len(train), nfit, len(atrain))


def loso(runs, A, P) -> list[dict]:
    """Leave one sweep shape out: refit the GEMM constants without it, score it."""
    train = [x for x in runs if x["kind"] == "sweep"]
    out = []
    for sh in sorted({x["shape"] for x in train if x["src"] != "gemm_transpose"}):
        Pk, _ = fit_gemm([x for x in train if x["shape"] != sh], A, P)
        xs = [x for x in train if x["shape"] == sh and x["src"] != "gemm_transpose"]
        for x in xs:
            x["loso"] = CM.gemm_ns(*x["s"], A, Pk, FULL, x["edges"])["est_ns"]
        out += per_group([dict(x, group=sh) for x in xs], "loso")
    return out


def traffic_errors(runs, P) -> dict:
    """(source, edge) -> relative errors measured / model - 1 of the kernel HBM bytes, every checked GEMM run with
    measured bytes (hbm_bytes_h1.csv) and model bytes on that edge."""
    out = {}
    for x in runs:
        if not x["bytes"]:
            continue
        mb = CM.gemm_traffic(*x["s"], P, x["edges"])
        for e, b in mb.items():
            if b:
                out.setdefault((x["src"], e), []).append(x["bytes"][e] / b - 1)
    return out


_ATTN_TRACE = re.compile(r"(\d+x\d+x\d+x64).*?s(\d)x(\d)_b(\d+)x(\d+)")


def spatz_trace_check(A, P) -> list[float]:
    """Spatz busy time per score element (ns) in each traced attention run (trace_summary_h1.json), one entry per
    distinct run: a cross-check of the fitted attn_spatz_elem. Runs whose name gives no setting are skipped."""
    out, seen = [], set()
    for k, v in json.loads((RES / "trace_summary_h1.json").read_text()).items():
        m = _ATTN_TRACE.search(k)
        if v.get("kernel") != "attn" or "busy_frac" not in v or not m:
            continue
        shape, sx, sy, Br, Bc = m.group(1), *map(int, m.groups()[1:])
        hq, hkv = ATTN_SHAPES[shape]
        q, kv = (int(t) for t in shape.split("x")[1:3])
        if "@" in k:
            qp, kvp = (int(t) for t in k.split("@")[1].split("/")[0].split("x"))
        else:
            qp = q
            while (qp * (hq // hkv)) % Br:
                qp += 1
            kvp = -(-kv // Bc) * Bc
        sig = (v["period_ns"], shape, sx, sy, Br, Bc)
        if sig in seen:
            continue
        seen.add(sig)
        t = CM.attn_terms(hq, hkv, qp, kvp, 64, sx, sy, Br, Bc, 0, A, P)
        act = v["active_by_unit"]["spatz"]
        busy = statistics.mean(v["busy_frac"]["spatz"][i] for i in act) * v["period_ns"]
        out.append(busy / t["n_spatz"])
    return sorted(out)


def plan_heldout_clean(runs, A, P) -> tuple[dict, dict]:
    """The plan-source held-out check with nothing fitted on plan runs: latencies from the sweep-source traces only,
    GEMM constants refitted on top. Returns (latencies, plan summary)."""
    d = fit_dma(P, sweep_only=True)
    Pc = dataclasses.replace(P, dma_lat=d["dma_lat"], bcast_lat=d["bcast_lat"], red_lat=d["red_lat"])
    Pc, _ = fit_gemm([x for x in runs if x["kind"] == "sweep"], A, Pc)
    xs = [dict(x, clean=CM.gemm_ns(*x["s"], A, Pc, FULL, x["edges"])["est_ns"]) for x in runs if x["kind"] == "plan"]
    return d, summary(per_group(xs, "clean"))


def ablations(runs, A, P) -> list[tuple[str, dict, dict]]:
    """Which terms help: (name, sweep summary, plan summary) for the old model, the old model plus fitted sync
    constants (per call, K step, output step; same least squares), the S5 pipeline without its fitted constants,
    the S5 pipeline with the old single-pool HBM term (16 channels, no bursts) instead of the per-edge one, and the
    full S5 model."""
    train = [x for x in runs if x["kind"] == "sweep"]
    rows = []
    for x in train:
        o = KM.gemm_ns(*x["s"], A)
        m_it, n_it, k_it = o["m_iter"], o["n_iter"], o["k_iter"]
        rows.append((x["t"], o["t_comp"], [1.0, m_it * n_it * k_it, m_it * n_it]))
    c = wls(rows)
    P0 = dataclasses.replace(P, gemm_call=0.0, gemm_kstep=0.0, gemm_mnstep=0.0, gemm_mnstep_red=0.0)
    pool = A.hbm_bytes_per_ns
    for x in runs:
        o = KM.gemm_ns(*x["s"], A)
        k = o["m_iter"] * o["n_iter"]
        x["ab_old"] = o["est_ns"]
        x["ab_sync"] = max(o["t_comp"] + c[0] + c[1] * k * o["k_iter"] + c[2] * k, o["t_hbm"])
        x["ab_nosync"] = CM.gemm_ns(*x["s"], A, P0, FULL, x["edges"])["est_ns"]
        n = CM.gemm_ns(*x["s"], A, P, FULL, x["edges"])
        x["ab_pool"] = max(n["t_pipe"], o["t_hbm"] * A.hbm_bytes_per_ns / pool)
        x["ab_new"] = n["est_ns"]
    sw = [x for x in runs if x["kind"] == "sweep" and x["src"] != "gemm_transpose"]
    pl = [x for x in runs if x["kind"] == "plan"]
    names = (("ab_old", "kernel_model (today)"), ("ab_sync", "kernel_model + fitted sync constants"),
             ("ab_nosync", "S5 pipeline (DMA, multicast, reduction, store), no fitted constants"),
             ("ab_pool", "S5 with the single-pool HBM term"), ("ab_new", "S5 (full)"))
    return [(lab, summary(per_group(sw, k)), summary(per_group(pl, k))) for k, lab in names]


def main():
    c = constants.load()
    A = KM.arch(c)
    runs, aruns = gemm_runs(), attn_runs()
    f = fit(runs, aruns, c)
    print("burst", f.burst, {k: round(v, 4) for k, v in f.burst_scores.items()})
    print("dma", {k: round(v, 1) if isinstance(v, float) else v for k, v in f.dma.items()})
    print("params", f.P)
    print("gemm train", f.n_gemm_train, "fit rows", f.n_gemm_fit, "attn train", f.n_attn_train)
    Pc = CM.params(c)
    for x in runs:
        x["new"] = CM.gemm_ns(*x["s"], A, f.P, FULL, x["edges"])["est_ns"]
        x["old"] = KM.gemm_ns(*x["s"], A)["est_ns"]
    sw = [x for x in runs if x["kind"] == "sweep" and x["src"] != "gemm_transpose"]
    for key in ("old", "new"):
        print("sweep", key, summary(per_group(sw, key)))
        print("plan ", key, summary(per_group([x for x in runs if x["kind"] == "plan"], key)))
    print("loso ", summary(loso(runs, A, f.P)))
    for x in aruns:
        x["new"] = CM.attn_ns(*attn_args(x), A, f.P, FULL, x["edges"])["est_ns"]
    for lab, a, b in ablations(runs, A, f.P):
        print(f"{lab:70} sweep rho {a['mean_rho']:.3f} within {a['within']}/{a['groups']} | plan rho {b['mean_rho']:.3f} within {b['within']}/{b['groups']}")
    print("stored params equal fit:", Pc == f.P)


if __name__ == "__main__":
    main()
