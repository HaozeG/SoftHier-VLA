"""H1b refit of the S5 cost model (H1b step, owner 2026-12-03: refit rather than reuse H1's ranking).

    SHVLA_HW=h1b python -m workload_modeling.cost_fit_h1b      fit, compare with H1, write results/cost_params_h1b.json

Data: the H1 training runs of workload_modeling.cost_fit, rerun unchanged on H1b (results/runs_h1b.csv set `fit`,
infra/kernel-runs/h1b_manifest.py; matched by the H1 run folder, ref_run_dir): GEMM sweep sources, attn_sweep, region
runs src s3 / s1. Only runs that pass the output check on H1b are used.

Procedure: cost_fit's steps on the H1b times, with these differences (all estimate):
  * steps 1-2 (DRAM burst, DMA / multicast / reduction latencies) keep H1's values: they come from HBM byte counts and
    traced iDMA transfers, which the H1b changes (Spatz count, instruction fetch) do not touch, and the traces were not
    rerun;
  * step 3 (R-C5b) is not needed: every H1b run uses the fixed kernels, so splitK times are measured, not corrected;
    c_mn,red is a fourth free GEMM constant of the step-4 least squares (cost_fit.fit_gemm free_red);
  * steps 4-6 (GEMM constants, FlatAttention constants with the Spatz term, kappa, row kernels) as in cost_fit.
Fit quality is reported for H1 (constants.yaml parameters, H1 times; splitK made post-fix as cost_fit does) and H1b
on the same runs. The JSON holds the fitted values only; cost_model.params() merges them into H1's measured values
when SHVLA_HW=h1b.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import statistics

from . import constants, cost_fit as CF, cost_model as CM, kernel_model as KM
from .region import FULL

MANIFEST = CF.RES / "runs_h1b.csv"
FITTED = ("burst", "dma_lat", "bcast_lat", "red_lat", "gemm_call", "gemm_kstep", "gemm_mnstep", "gemm_mnstep_red",
          "attn_call", "attn_iter", "attn_row", "spatz_elem", "edge_link_factor")


def h1b_times() -> dict:
    """{H1 run folder: H1b measured ns} of the fit set, output check passed."""
    out = {}
    for r in csv.DictReader(open(MANIFEST, newline="")):
        if r["set"] == "fit" and r["status"] == "ok" and r["measured_ns"]:
            out[r["ref_run_dir"]] = int(r["measured_ns"])
    return out


def swap(xs: list[dict], t: dict, key=lambda x: x["r"]["run_dir"]) -> list[dict]:
    out = []
    for x in xs:
        if key(x) in t:
            out.append(dict(x, t=t[key(x)], t_pre=t[key(x)], t_src="h1b"))
    return out


def gemm_err(xs, A, P, region=False) -> list[float]:
    return [CM.gemm_ns(*x["s"], A, P, x["R"] if region else FULL, x["edges"])["est_ns"] / x["t"] - 1 for x in xs]


def attn_err(xs, A, P) -> list[float]:
    return [CM.attn_ns(*CF.attn_args(x), A, P, FULL, x["edges"])["est_ns"] / x["t"] - 1 for x in xs]


def quality(gtrain, atrain, rr, A, P) -> dict:
    """Fit quality on one hardware: GEMM per sweep shape (Spearman, model first choice within 6 %, measured / model of
    the fastest), mean |model / measured - 1| per class, region runs per class, row kernels per type."""
    for x in gtrain:
        x["model"] = CM.gemm_ns(*x["s"], A, P, FULL, x["edges"])["est_ns"]
    for x in atrain:
        x["model"] = CM.attn_ns(*CF.attn_args(x), A, P, FULL, x["edges"])["est_ns"]
    g = CF.summary(CF.per_group([x for x in gtrain if x["src"] != "gemm_transpose"], "model"))
    a = CF.summary(CF.per_group(atrain, "model", min_runs=3))
    mae = lambda e: statistics.mean(abs(v) for v in e) if e else float("nan")  # noqa: E731
    rg = [x for x in rr if x["kernel"] == "gemm" and x["src"] in ("s3", "s1")]
    ra = [x for x in rr if x["kernel"] == "attn" and x["src"] in ("s3", "s1")]
    out = dict(gemm_groups=g["groups"], gemm_rho=g["mean_rho"], gemm_within6=g["within"],
               gemm_ratio=(g["ratio_min"], g["ratio_med"], g["ratio_max"]), gemm_mae=mae(gemm_err(gtrain, A, P)),
               attn_groups=a["groups"], attn_rho=a["mean_rho"], attn_within6=a["within"],
               attn_mae=mae(attn_err(atrain, A, P)),
               region_gemm_mae=mae([CF.region_model(x, A, P) / x["t"] - 1 for x in rg if not CF.small_group(x)]),
               region_gemm_small_mae=mae([CF.region_model(x, A, P) / x["t"] - 1 for x in rg if CF.small_group(x)]),
               region_attn_mae=mae([CF.region_model(x, A, P) / x["t"] - 1 for x in ra]),
               n=dict(gemm=len(gtrain), attn=len(atrain), region_gemm=len(rg), region_attn=len(ra)))
    for typ in CM.ROW_TYPES:
        xs = [x for x in rr if x["src"] == "s3" and x["type"] == typ]
        out[f"row_{typ}_mae"] = mae([CM.row_ns(typ, x["rows"], x["n"], P, x["R"]) / x["t"] - 1 for x in xs])
    return out


def fit_h1b():
    c = constants.load()
    A = KM.arch(c)
    P1 = CM._params(c)                                    # H1 (constants.yaml)
    t = h1b_times()
    runs1 = CF.postfix(CF.gemm_runs(), P1.gemm_mnstep_red)   # H1 times, splitK post-fix (as cost_fit.fit)
    g1 = [x for x in runs1 if x["kind"] == "sweep"]
    a1 = [x for x in CF.attn_runs() if x["kind"] == "train"]
    rr1 = CF.region_runs()
    gb, ab = swap(g1, t), swap(a1, t)
    rrb = [dict(x, t=t[x["r"]["run_dir"]]) for x in rr1 if x["r"]["run_dir"] in t]
    P = CF.seed_params(c)
    P = dataclasses.replace(P, burst=P1.burst, dma_lat=P1.dma_lat, bcast_lat=P1.bcast_lat, red_lat=P1.red_lat)
    P, nfit = CF.fit_gemm(gb, A, P, free_red=True)
    P = CF.fit_attn(ab, A, P)
    P = dataclasses.replace(P, edge_link_factor=CF.fit_edge_factor(rrb, A, P)[0], row=CF.fit_rows(rrb))
    # H1 quality on the same runs that passed on H1b (paired), and on H1's full training set
    keep_g = {x["r"]["run_dir"] for x in gb}
    keep_a = {x["r"]["run_dir"] for x in ab}
    keep_r = {x["r"]["run_dir"] for x in rrb}
    q1 = quality([x for x in g1 if x["r"]["run_dir"] in keep_g], [x for x in a1 if x["r"]["run_dir"] in keep_a],
                 [x for x in rr1 if x["r"]["run_dir"] in keep_r], A, P1)
    qb = quality(gb, ab, rrb, A, P)
    return P1, P, q1, qb, dict(gemm=len(gb), gemm_fit=nfit, attn=len(ab), region=len(rrb), h1b_ok=len(t),
                               gemm_h1=len(g1), attn_h1=len(a1),
                               region_h1=len([x for x in rr1 if x["src"] in ("s3", "s1")]))


def main():
    P1, P, q1, qb, n = fit_h1b()
    js = {f: getattr(P, f) for f in FITTED}
    js["row"] = {k: list(v) for k, v in P.row.items()}
    meta = dict(label="estimate", source="workload_modeling/cost_fit_h1b.py on results/runs_h1b.csv set fit (H1b reruns "
                "of the S5 training runs)", runs=n,
                kept_from_h1=["burst", "dma_lat", "bcast_lat", "red_lat"],
                note="c_mn,red (gemm_mnstep_red) is a free constant here (all splitK runs measured with fixed kernels)",
                quality_h1=q1, quality_h1b=qb)
    out = CF.RES / "cost_params_h1b.json"
    out.write_text(json.dumps(dict(params=js, meta=meta), indent=1, sort_keys=True, default=str) + "\n")
    print(f"runs used: {n}")
    print("\n| parameter | H1 | H1b | H1b / H1 |\n|---|---|---|---|")
    for f in FITTED:
        a, b = getattr(P1, f), getattr(P, f)
        print(f"| {f} | {a:.4g} | {b:.4g} | {b / a if a else float('nan'):.3f} |")
    for typ in CM.ROW_TYPES:
        (c1, e1), (cb, eb) = P1.row[typ], P.row[typ]
        print(f"| row {typ} c / e | {c1:.0f} / {e1:.4f} | {cb:.0f} / {eb:.4f} | {cb / c1 if c1 else float('nan'):.3f} / "
              f"{eb / e1 if e1 else float('nan'):.3f} |")
    print("\n| fit quality (same runs) | H1 | H1b |\n|---|---|---|")
    for k in q1:
        a, b = q1[k], qb[k]
        f = (lambda v: f"{v:.3f}" if isinstance(v, float) else
             ", ".join(f"{u:.2f}" for u in v) if isinstance(v, tuple) else str(v))
        print(f"| {k} | {f(a)} | {f(b)} |")
    print(f"\nwrote {out.relative_to(CF.REPO)}")


if __name__ == "__main__":
    main()
