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
  3. R-C5b (plan step S5b): the splitK race fix of the region kernels (kernel c4f8bcc: the first core waits for
     RedMulE before the end-of-step global barrier) makes every splitK output step longer. The extra time per splitK
     output step (gemm_mnstep_red) is the median over the distinct S2 rerun pairs (results/region_regress_h1.csv,
     attribution R-C5b: the same setting before and after the fix) of (new - old) / output steps. Every pre-fix splitK
     time is then made post-fix: the S2 rerun time where the run was rerun, otherwise the pre-fix time plus that term
     (estimate; the sweep sources were not rerun).
  4. GEMM constants (per call, per K step, per output step): weighted least squares on relative error,
     t ~ t_pipe0 + c_mn,red S_splitK + c . counts, over the training GEMM runs (sweep sources, post-fix times), runs
     whose model is HBM-bound left out of the fit; constants clipped at 0. (S5a, before the fix: c_mn,red was a fourth
     free constant of this fit, clipped at 0; `fit(..., rc5b=False)` reproduces it.)
  5. FlatAttention constants (per call, per iteration, per row block, Spatz ns per score element): the same on the
     attn_sweep runs (async runs: which of DMA, RedMulE and Spatz sets the pace is decided with the current
     Spatz value, 5 rounds).
  6. Region terms (S5b) on the region runs (results/region_runs_h1.csv: S3 smoke runs on 15 regions, S1 sanity runs
     that are not splitK): edge_link_factor kappa, the grid value in 1, 1.25, ..., 4 with the smallest mean
     |model / measured - 1| over the GEMM and FlatAttention region runs outside the small-group class (small_group;
     all other constants fixed; at FULL kappa has no effect). Row kernels: per type, c and e of t = c + n_loc N e by the same least squares on the S3 runs.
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
from .region import FULL, Region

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
                                s=setting(r), t=int(r["time_ns"]), t_pre=int(r["time_ns"]), t_src="measured",
                                r=r, bytes=meas,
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


def fit_dma(P, sweep_only: bool = False, path: Path | None = None) -> dict:
    """Step 2. Latencies from the traced GEMM runs (one entry per distinct run: plan traces repeat sweep runs).
    sweep_only: leave out the traces of plan runs (names starting `plan:`), for the held-out check. path: another
    trace file of the same format (H1b: results/trace_dma_h1b.json)."""
    tr = json.loads((path or RES / "trace_dma_h1.json").read_text())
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


def fit_gemm(runs, A, P, free_red: bool = False) -> tuple[Params, int]:
    """Step 4. free_red: c_mn,red is a fourth free constant (S5a); otherwise it is kept at P's value (the R-C5b term
    of step 3) and moved into the base of each row."""
    names = GEMM_C if free_red else GEMM_C[:3]
    rows = []
    for x in runs:
        t = CM.gemm_terms(*x["s"], A, P, FULL, x["edges"])
        x["_terms"] = t
        cnt = [1.0, t["n_kstep"], t["n_mnstep"], t["n_mnstep_red"]]
        base = t["t_pipe0"] + (0.0 if free_red else P.gemm_mnstep_red * t["n_mnstep_red"])
        rows.append((x, (x["t"], base, cnt[:len(names)])))
    used = [r for _, r in rows]
    for _ in range(5):
        c = wls(used)
        Pn = dataclasses.replace(P, **dict(zip(names, c)))
        used = [r for x, r in rows if r[1] + sum(a * b for a, b in zip(c, r[2])) >= x["_terms"]["t_hbm"]]
    return Pn, len(used)


# ------------------------------------------------------------------------------------------- R-C5b (S5b)
def s2_pairs(runs) -> list[dict]:
    """Distinct (setting, pre-fix time) pairs of the S2 rerun attributed to R-C5b: the pre-fix run (a plan-source run
    of `runs`), the S2 time with the fixed kernel, the difference and the output steps S = M_it N_it."""
    by_dir = {x["r"]["run_dir"]: x for x in runs}
    out, seen = [], set()
    for r in _rows("region_regress_h1.csv"):
        if r.get("kernel") != "gemm" or "R-C5b" not in r.get("attribution", "") or r.get("status") != "ok":
            continue
        x = by_dir.get(r["old_run_dir"])
        if x is None:
            continue
        sig = (x["s"], int(r["old_ns"]))
        if sig in seen:
            continue
        seen.add(sig)
        m_it, n_it, k_it = KM.iterations(*x["s"])
        out.append(dict(key=r["key"], setting=r["setting"], cand=x["cand"], s=x["s"], old=int(r["old_ns"]),
                        new=int(r["new_ns"]), delta=int(r["new_ns"]) - int(r["old_ns"]), S=m_it * n_it,
                        K=k_it, old_build=r.get("old_kernel", "")))
    return out


def fit_wait(pairs) -> float:
    """Step 3: median over the distinct pairs of (new - old) / S (ns per splitK output step, estimate)."""
    return statistics.median(p["delta"] / p["S"] for p in pairs)


def postfix(runs, wait: float) -> list[dict]:
    """Copies of the runs with post-fix splitK times: the S2 rerun time of a rerun plan run, otherwise the pre-fix
    time plus wait x S (t_src: measured, s2, corrected). Non-splitK runs are unchanged."""
    s2 = {}
    for r in _rows("region_regress_h1.csv"):
        if r.get("kernel") == "gemm" and "R-C5b" in r.get("attribution", "") and r.get("status") == "ok":
            s2[r["old_run_dir"]] = int(r["new_ns"])
    out = []
    for x in runs:
        y = dict(x)
        if x["s"][-1] == "splitK":
            new = s2.get(x["r"]["run_dir"])
            if new is not None:
                y.update(t=new, t_src="s2")
            else:
                m_it, n_it, _ = KM.iterations(*x["s"])
                y.update(t=round(x["t_pre"] + wait * m_it * n_it), t_src="corrected")
        out.append(y)
    return out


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
    zero = {f.name: 0.0 for f in dataclasses.fields(P)
            if f.name not in ("link_bpns", "edge_bpns", "burst", "edge_link_factor", "row")}
    return dataclasses.replace(P, **zero, edge_link_factor=1.0, row=None)


@dataclasses.dataclass
class Fit:
    burst: int
    burst_scores: dict
    dma: dict
    P: Params            # all fitted values
    n_gemm_train: int
    n_gemm_fit: int      # training runs not HBM-bound (the rows of the least squares)
    n_attn_train: int
    pairs: list = dataclasses.field(default_factory=list)   # S2 R-C5b pairs (rc5b fit only)
    runs: list = dataclasses.field(default_factory=list)    # the GEMM runs the fit used (post-fix times if rc5b)


def fit(runs=None, aruns=None, c=None, rc5b: bool = True) -> Fit:
    """The full fit. rc5b=True (S5b, stored in constants.yaml): steps 1-5 with post-fix splitK times. rc5b=False:
    the S5a fit on the pre-fix times (c_mn,red a free constant), kept for the before / after comparison."""
    c = c or constants.load()
    A = KM.arch(c)
    runs = runs if runs is not None else gemm_runs()
    aruns = aruns if aruns is not None else attn_runs()
    P = seed_params(c)
    burst, scores = fit_burst(runs, P)
    P = dataclasses.replace(P, burst=burst)
    dma = fit_dma(P)
    P = dataclasses.replace(P, dma_lat=dma["dma_lat"], bcast_lat=dma["bcast_lat"], red_lat=dma["red_lat"])
    pairs = []
    if rc5b:
        pairs = s2_pairs(runs)
        P = dataclasses.replace(P, gemm_mnstep_red=fit_wait(pairs))
        runs = postfix(runs, P.gemm_mnstep_red)
    train = [x for x in runs if x["kind"] == "sweep"]
    P, nfit = fit_gemm(train, A, P, free_red=not rc5b)
    atrain = [x for x in aruns if x["kind"] == "train"]
    P = fit_attn(atrain, A, P)
    if rc5b:
        rr = region_runs()
        P = dataclasses.replace(P, edge_link_factor=fit_edge_factor(rr, A, P)[0], row=fit_rows(rr))
    return Fit(burst, scores, dma, P, len(train), nfit, len(atrain), pairs, runs)


# ------------------------------------------------------------------------------------------- regions (S5b)
def region_runs() -> list[dict]:
    """Region runs (results/region_runs_h1.csv, written by kernel-runs/cost_inputs.py): src (s3, s1, s2), region,
    kernel type, measured time, the setting as built, tensor edges, measured kernel bytes per edge if any."""
    hbm = {r["run_dir"]: r for r in _rows("hbm_bytes_h1.csv")}
    out = []
    for r in _rows("region_runs_h1.csv"):
        if str(r.get("bad") or "0") != "0":
            continue
        rx, ry = map(int, r["region"].split("x"))
        x = dict(src=r["src"], name=r["name"], region=r["region"], R=Region(0, 0, rx, ry), kernel=r["kernel"],
                 type=r["type"], t=int(r["time_ns"]), r=r)
        if r["kernel"] == "gemm":
            x["s"] = tuple(int(r[k]) for k in ("m_size", "n_size", "k_size", "m_tile", "n_tile", "k_tile", "sx",
                                               "sy", "groups")) + (r["strategy"],)
            x["edges"] = _edges(TENSOR, CM.EDGES_GEMM, r["edges"])
        elif r["kernel"] == "attn":
            x["a"] = (int(r["hq"]), int(r["hkv"]), int(r["q_pad"]), int(r["kv_pad"]), 64, int(r["sx"]), int(r["sy"]),
                      int(r["Br"]), int(r["Bc"]), int(r["async"]))
            x["edges"] = _edges(ATTN_TENSOR, CM.EDGES_ATTN, r["edges"])
        else:
            x.update(rows=int(r["m_size"]), n=int(r["n_size"]), op=r["op"])
        h = hbm.get(r["run_dir"])
        x["bytes"] = ({e: float(h[f"kernel_{e}"]) for e in ("west", "south")}
                      if h and h["status"] == "ok" else None)
        out.append(x)
    return out


def region_model(x: dict, A, P) -> float:
    """Model time of a GEMM or FlatAttention region run."""
    if x["kernel"] == "gemm":
        return CM.gemm_ns(*x["s"], A, P, x["R"], x["edges"])["est_ns"]
    return CM.attn_ns(*x["a"], A, P, x["R"], x["edges"])["est_ns"]


def region_mae(xs, A, P) -> float:
    return statistics.mean(abs(region_model(x, A, P) / x["t"] - 1) for x in xs)


KAPPA_GRID = tuple(1 + 0.25 * i for i in range(13))


def small_group(x: dict) -> bool:
    """Region runs whose group is one cluster or one row with at most 8 active clusters (GEMM), or one cluster
    (attention): the class the model over-predicts for a reason other than the edge term (cost page 5.4)."""
    if x["kernel"] == "attn":
        return x["a"][5] * x["a"][6] == 1
    sx, sy, g = x["s"][6:9]
    return (sx * sy == 1 or sy == 1) and sx * sy * g <= 8


def fit_edge_factor(rr, A, P, exclude_small: bool = True) -> tuple[float, dict]:
    """Step 6a: kappa with the smallest mean |model / measured - 1| over the GEMM and attention region runs (S3, S1),
    leaving out the small-group runs (small_group) whose offset would otherwise be absorbed into kappa.
    Returns (kappa, {kappa: MAE})."""
    xs = [x for x in rr if x["kernel"] in ("gemm", "attn") and x["src"] in ("s3", "s1")
          and not (exclude_small and small_group(x))]
    sc = {k: region_mae(xs, A, dataclasses.replace(P, edge_link_factor=k)) for k in KAPPA_GRID}
    return min(sc, key=sc.get), sc


def row_s3_op(rr) -> dict:
    """The op of each row-kernel type in the S3 runs (one W1 shape per type)."""
    return {x["type"]: x["op"] for x in rr if x["src"] == "s3" and x["kernel"] not in ("gemm", "attn")}


def fit_rows(rr) -> dict:
    """Step 6b: per row-kernel type, (c, e) of t = c + n_loc N e, least squares on relative error over the S3 runs."""
    out = {}
    for typ in CM.ROW_TYPES:
        xs = [x for x in rr if x["src"] == "s3" and x["type"] == typ]
        c, e = wls([(x["t"], 0.0, [1.0, CM.row_rows(typ, x["rows"], x["R"]) * x["n"]]) for x in xs])
        out[typ] = (c, e)
    return out


def loso(runs, A, P, free_red: bool = False) -> list[dict]:
    """Leave one sweep shape out: refit the GEMM constants without it, score it."""
    train = [x for x in runs if x["kind"] == "sweep"]
    out = []
    for sh in sorted({x["shape"] for x in train if x["src"] != "gemm_transpose"}):
        Pk, _ = fit_gemm([x for x in train if x["shape"] != sh], A, P, free_red)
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


def plan_heldout_clean(runs, A, P, free_red: bool = False) -> tuple[dict, dict]:
    """The plan-source held-out check with nothing fitted on plan runs: latencies from the sweep-source traces only,
    GEMM constants refitted on top. Returns (latencies, plan summary)."""
    d = fit_dma(P, sweep_only=True)
    Pc = dataclasses.replace(P, dma_lat=d["dma_lat"], bcast_lat=d["bcast_lat"], red_lat=d["red_lat"])
    Pc, _ = fit_gemm([x for x in runs if x["kind"] == "sweep"], A, Pc, free_red)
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


def full_mesh_validation(runs, A, P, free_red: bool = False) -> dict:
    """The cost-model page's full-mesh numbers for one data set and parameter set: sweep shapes, plan variants, leave
    one shape out (constants refitted), the plan check with nothing fitted on plan runs."""
    xs = [dict(x, new=CM.gemm_ns(*x["s"], A, P, FULL, x["edges"])["est_ns"]) for x in runs]
    sw = [x for x in xs if x["kind"] == "sweep" and x["src"] != "gemm_transpose"]
    pl = [x for x in xs if x["kind"] == "plan"]
    return dict(sweep=summary(per_group(sw, "new")), plan=summary(per_group(pl, "new")),
                loso=summary(loso(runs, A, P, free_red)), clean=plan_heldout_clean(runs, A, P, free_red)[1],
                sweep_pg=per_group(sw, "new"), plan_pg=per_group(pl, "new"))


def main():
    c = constants.load()
    A = KM.arch(c)
    runs, aruns = gemm_runs(), attn_runs()
    old = fit(runs, aruns, c, rc5b=False)
    f = fit(runs, aruns, c)
    print("burst", f.burst, {k: round(v, 4) for k, v in f.burst_scores.items()})
    print("dma", {k: round(v, 1) if isinstance(v, float) else v for k, v in f.dma.items() if k != "red_rows"})
    print("S5a params", old.P)
    print("S5b params", f.P)
    print("pairs", len(f.pairs), "wait", f.P.gemm_mnstep_red)
    for lab, rs, P, fr in (("S5a on pre-fix", runs, old.P, True), ("S5a on post-fix", f.runs, old.P, True),
                           ("S5b on post-fix", f.runs, f.P, False)):
        v = full_mesh_validation(rs, A, P, fr)
        print(f"{lab:18}", {k: (round(v[k]["mean_rho"], 3), v[k]["within"], v[k]["groups"])
                            for k in ("sweep", "plan", "loso", "clean")})
    print("stored params equal fit:", CM.params(c) == f.P)


if __name__ == "__main__":
    main()


# ------------------------------------------------------------------------------------------- region report (S5b)
def _setting_name(x: dict) -> str:
    if x["kernel"] == "gemm":
        Mp, Np, Kp, mt, nt, kt, sx, sy, g, st = x["s"]
        return f"{st}_x{sx}y{sy}g{g}_t{mt}x{nt}x{kt} @{Mp}x{Np}x{Kp}"
    if x["kernel"] == "attn":
        hq, hkv, qp, kvp, _, sx, sy, Br, Bc, a = x["a"]
        return f"attn_s{sx}x{sy}_b{Br}x{Bc}{'_async' if a else ''} @{qp}x{kvp}"
    return f"{x['op'] or x['type']} {x['rows']}x{x['n']}"


def row_anchor(x: dict, rr) -> dict | None:
    """The S2 full-mesh rerun of the same row kernel (type, op, rows, row length) as region run x, if any."""
    return next((y for y in rr if y["src"] == "s2" and y["type"] == x["type"] and y["op"] == x["op"]
                 and y["rows"] == x["rows"] and y["n"] == x["n"]), None)


def region_report(rr, A, P, Pa=None) -> list[dict]:
    """Per region run (S3 and S1; S2 rows are anchors only): measured time, model before the region terms (kappa = 1,
    the S5a stub; row kernels: no model), after (stored parameters), for row kernels the anchored model, and with
    Pa the S5a parameters (pre-fix constants, stub)."""
    Pb = dataclasses.replace(P, edge_link_factor=1.0)
    out = []
    for x in rr:
        if x["src"] == "s2":
            continue
        row = dict(src=x["src"], region=x["region"], type=x["type"], kernel=x["kernel"], setting=_setting_name(x),
                   t=x["t"], n_clusters=x["R"].n_clusters)
        if x["kernel"] in ("gemm", "attn"):
            row.update(before=region_model(x, A, Pb), after=region_model(x, A, P),
                       s5a=region_model(x, A, Pa) if Pa else None,
                       nocap=region_model(x, A, dataclasses.replace(P, edge_link_factor=1e6)))
            if x["kernel"] == "gemm":
                t = CM.gemm_terms(*x["s"], A, P, x["R"], x["edges"])
                row.update(n_kstep=t["n_kstep"], sxsy=x["s"][6] * x["s"][7], g=x["s"][8],
                           active=x["s"][6] * x["s"][7] * x["s"][8], strategy=x["s"][9])
                if x["bytes"]:
                    mb = CM.gemm_traffic(*x["s"], P, x["edges"])
                    row["bytes_err"] = max(abs(x["bytes"][e] / mb[e] - 1) for e in mb if mb[e])
                if x["s"][9] == "splitK":
                    with _rho_one():
                        row["rho1"] = region_model(x, A, P)
                    row["rho"] = CM.reduce_factor(*x["s"][6:9], x["R"])
            else:
                row.update(sxsy=x["a"][5] * x["a"][6], rounds=CM.attn_terms(*x["a"], A, P, x["R"], x["edges"])["rounds"])
        else:
            row.update(before=None, after=CM.row_ns(x["type"], x["rows"], x["n"], P, x["R"]),
                       n_loc=CM.row_rows(x["type"], x["rows"], x["R"]))
            a = row_anchor(x, rr)
            if a:
                row["anchored"] = CM.row_anchored_ns(x["type"], x["rows"], x["n"], a["t"], P, x["R"])
        out.append(row)
    return out


class _rho_one:
    """Context: splitK reduction factor 1 everywhere (sensitivity check of the rho rule on regions)."""
    def __enter__(self):
        self.f = CM.reduce_factor
        CM.reduce_factor = lambda sx, sy, g, region=FULL: 1
    def __exit__(self, *a):
        CM.reduce_factor = self.f


def row_fullmesh_check(rr, P) -> list[dict]:
    """The row model (fitted on one shape per type, S3) on the S2 full-mesh reruns of the same type and op at other
    shapes: how far the per-element cost carries to other shapes (one entry per distinct (type, op, shape, time))."""
    ops = row_s3_op(rr)
    out, seen = [], set()
    for x in rr:
        if x["src"] != "s2" or ops.get(x["type"]) != x["op"]:
            continue
        sig = (x["type"], x["rows"], x["n"], x["t"])
        if sig in seen:
            continue
        seen.add(sig)
        out.append(dict(type=x["type"], name=x["name"], rows=x["rows"], n=x["n"], t=x["t"],
                        model=CM.row_ns(x["type"], x["rows"], x["n"], P, FULL)))
    return out


def kstep_split_fit(runs, A, P) -> list[float]:
    """Does the per-K-step constant depend on the group shape on the full mesh? c_0, c_k0, c_k,x [s_x > 1],
    c_k,y [s_y > 1], c_mn by the step-4 least squares on the sweep sources (post-fix times)."""
    rows = []
    for x in runs:
        if x["kind"] != "sweep":
            continue
        t = CM.gemm_terms(*x["s"], A, P, FULL, x["edges"])
        sx, sy, nk = x["s"][6], x["s"][7], t["n_kstep"]
        rows.append((x["t"], t["t_pipe0"] + P.gemm_mnstep_red * t["n_mnstep_red"],
                     [1.0, nk, nk * (sx > 1), nk * (sy > 1), t["n_mnstep"]]))
    return wls(rows)


def region_ranking(rr, A, models: dict) -> dict:
    """Per S3 region, the three GEMM runs (Nosplit, splitN, splitK of one shape): for each model (name -> callable
    x -> ns), regions where its pick is the measured fastest, within 6 %, and the mean 3-point Spearman."""
    regs = sorted({x["region"] for x in rr if x["src"] == "s3" and x["kernel"] == "gemm"})
    out = {}
    for name, fn in models.items():
        hit = near = 0
        rho, n = [], 0
        for reg in regs:
            g = [x for x in rr if x["src"] == "s3" and x["region"] == reg and x["kernel"] == "gemm"]
            if len(g) < 2:
                continue
            m, t = [fn(x) for x in g], [x["t"] for x in g]
            pick = min(range(len(g)), key=lambda i: m[i])
            n += 1
            hit += t[pick] == min(t)
            near += t[pick] / min(t) <= 1.06
            if len(g) == 3:
                rho.append(spearman(m, t))
        out[name] = dict(regions=n, fastest=hit, within=near, rho=statistics.mean(rho), n_rho=len(rho))
    return out


def joint_small_fit(rr, A, P) -> tuple[float, float, float]:
    """Option, not stored: kappa together with a factor phi on c_k for the small-group runs (grid kappa in KAPPA_GRID,
    phi in 0, 0.25, ..., 1), mean |model / measured - 1| over the GEMM and attention region runs. Returns
    (MAE, kappa, phi)."""
    xs = [x for x in rr if x["kernel"] in ("gemm", "attn") and x["src"] in ("s3", "s1")]

    def model(x, Pv, phi):
        if x["kernel"] == "gemm" and small_group(x):
            t = CM.gemm_ns(*x["s"], A, Pv, x["R"], x["edges"])
            return max(t["t_pipe"] - (1 - phi) * Pv.gemm_kstep * t["n_kstep"], t["t_hbm"])
        return region_model(x, A, Pv)
    best = None
    for k in KAPPA_GRID:
        Pv = dataclasses.replace(P, edge_link_factor=k)
        for phi in (0.0, 0.25, 0.5, 0.75, 1.0):
            m = statistics.mean(abs(model(x, Pv, phi) / x["t"] - 1) for x in xs)
            if best is None or m < best[0]:
                best = (m, k, phi)
    return best
