"""H1b refit of the S5 cost model (H1b step, owner 2026-12-03: refit rather than reuse H1's ranking; owner decision
(2): calibrate, do not fit, where a term is measurable).

    SHVLA_HW=h1b python -m workload_modeling.cost_fit_h1b      calibrate + fit, compare, write results/cost_params_h1b.json

Data: the H1 training runs of workload_modeling.cost_fit, rerun unchanged on H1b (results/runs_h1b.csv set `fit`,
infra/kernel-runs/h1b_manifest.py; matched by the H1 run folder, ref_run_dir): GEMM sweep sources, attn_sweep, region
runs src s3 / s1; only runs that pass the output check on H1b. Traces: results/trace_summary_h1b.json and
trace_dma_h1b.json (infra/kernel-runs/trace_h1b.py; GEMM and FlatAttention runs traced on H1 and rerun traced on H1b).

Two variants (all values estimate):
  calibrated (used for ranking): measured terms are set from the H1b traces, not fitted:
    * DMA / multicast / reduction latencies: cost_fit.fit_dma (medians of transfer time minus bandwidth time), H1's
      value plus the H1b - H1 difference on the same traced runs (paired_latencies);
    * RedMulE call overhead: median over the GEMM traces of RedMulE busy time per call minus the array time (as H1's
      redmule_call_overhead, cost_model_doc.overhead_fit);
    * Spatz time per score element sigma: median over the attention traces of Spatz busy time / score elements (as
      cost_fit.spatz_trace_check);
    * DRAM burst kept from H1 (byte counts do not depend on the instruction fetch or the Spatz count).
    Then least squares only for the pure overhead constants: c_0, c_k, c_mn, c_mn,red (GEMM; c_mn,red free, since every
    H1b splitK run uses the fixed kernels: no R-C5b correction step) and c_a, c_it, c_row (attention, sigma fixed);
    kappa and the row-kernel constants as cost_fit step 6.
  all-fitted: H1's burst, latencies and call overhead, and every constant incl. sigma by least squares (as cost_fit
    steps 4-6, c_mn,red free).
Fit quality is reported for H1 (constants.yaml, H1 times, splitK post-fix as cost_fit does), H1 parameters applied to
the H1b times (transfer baseline), all-fitted and calibrated, on the same runs. The JSON holds the calibrated values
(params, arch.call_overhead_cyc) used by cost_model.params() / kernel_model.arch() when SHVLA_HW=h1b, and the
all-fitted variant under meta.variants.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import statistics

from . import constants, cost_fit as CF, cost_model as CM, kernel_model as KM
from .region import FULL, Region

MANIFEST = CF.RES / "runs_h1b.csv"
TRACE_SUMMARY = CF.RES / "trace_summary_h1b.json"
TRACE_DMA = CF.RES / "trace_dma_h1b.json"
OUT = CF.RES / "cost_params_h1b.json"
FITTED = ("burst", "dma_lat", "bcast_lat", "red_lat", "gemm_call", "gemm_kstep", "gemm_mnstep", "gemm_mnstep_red",
          "attn_call", "attn_iter", "attn_row", "spatz_elem", "edge_link_factor")


def h1b_times(manifest=MANIFEST, set_="fit") -> dict:
    """{H1 run folder: H1b measured ns} of a manifest set, output check passed."""
    out = {}
    for r in csv.DictReader(open(manifest, newline="")):
        if r["set"] == set_ and r["status"] == "ok" and r["measured_ns"]:
            out[r["ref_run_dir"]] = int(r["measured_ns"])
    return out


def swap(xs: list[dict], t: dict) -> list[dict]:
    return [dict(x, t=t[x["r"]["run_dir"]], t_pre=t[x["r"]["run_dir"]], t_src="h1b") for x in xs
            if x["r"]["run_dir"] in t]


# ------------------------------------------------------------------------------------------- calibration
def _gemm_setting(s: dict) -> tuple:
    return tuple(int(s[k]) for k in ("m_size", "n_size", "k_size", "m_tile", "n_tile", "k_tile", "sx", "sy",
                                     "groups")) + (s["strategy"],)


def _busy(v: dict, unit: str) -> float:
    act = v["active_by_unit"][unit]
    return statistics.mean(v["busy_frac"][unit][i] for i in act) * v["period_ns"]


def h1_name(name: str) -> str:
    """H1 trace name (results/traces_h1.csv) of an H1b trace folder name (plan runs: `plan__a__b` = `plan:plan/a/b`)."""
    return name.replace("plan__", "plan:plan/", 1).replace("__", "/") if name.startswith("plan__") else name


def paired_latencies(P) -> dict:
    """DMA / multicast / reduction latencies: H1's values (all H1 GEMM traces) plus the H1b - H1 difference of
    cost_fit.fit_dma over the same traced runs. The H1b trace set is small (12 GEMM traces, a few splitK reductions),
    and fit_dma on a small subset is biased by which settings it holds (on the same runs H1 itself gives a reduction
    latency of -43 ns instead of 16 ns); the paired difference cancels that and keeps only the hardware change."""
    import tempfile
    from pathlib import Path
    tb = json.loads(TRACE_DMA.read_text())
    t1 = json.loads((CF.RES / "trace_dma_h1.json").read_text())
    sub = {n: t1[h1_name(n)] for n in tb if h1_name(n) in t1}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(sub, f)
    d_b, d_1s, d_1 = CF.fit_dma(P, path=TRACE_DMA), CF.fit_dma(P, path=Path(f.name)), CF.fit_dma(P)
    Path(f.name).unlink()
    out = dict(n_paired=len(sub))
    for k, n in (("dma_lat", "n_load"), ("bcast_lat", "n_bcast"), ("red_lat", "n_red")):
        out[k] = d_1[k] + d_b[k] - d_1s[k]
        out[f"{k}_h1b_direct"], out[f"{k}_h1_paired"], out[f"{k}_h1_all"] = d_b[k], d_1s[k], d_1[k]
        out[n], out[f"{n}_h1_all"] = d_b[n], d_1[n]
    return out


def calibrate(A, P) -> dict:
    """Measured terms from the H1b traces: latencies (paired with H1, see paired_latencies), RedMulE call overhead
    (cycles), sigma."""
    dma = paired_latencies(P)
    summ = json.loads(TRACE_SUMMARY.read_text())
    ovh, sig = [], []
    for name, v in sorted(summ.items()):
        if v.get("status") != "ok":
            continue
        s = v["setting"]
        if v["kernel"] == "gemm":
            Mp, Np, Kp, mt, nt, kt, sx, sy, g, st = _gemm_setting(s)
            calls = math.prod(KM.iterations(Mp, Np, Kp, mt, nt, kt, sx, sy, g, st))
            arr = KM.call_ns(mt, nt, kt, A, overhead=False)
            ovh.append(dict(run=name, calls=calls, call_ns=_busy(v, "redmule") / calls, array_ns=arr,
                            overhead_cyc=(_busy(v, "redmule") / calls - arr) * A.clock_ghz))
        else:
            a = (int(s["hq"]), int(s["hkv"]), int(s["q_pad"]), int(s["kv_pad"]), 64, int(s["sx"]), int(s["sy"]),
                 int(s["Br"]), int(s["Bc"]), int(s["async"]))
            t = CM.attn_terms(*a, A, P, Region.parse(s["region"]))
            sig.append(dict(run=name, spatz_busy_ns=round(_busy(v, "spatz")), n_spatz=t["n_spatz"],
                            sigma=_busy(v, "spatz") / t["n_spatz"]))
    return dict(**dma,
                call_overhead_cyc=statistics.median(x["overhead_cyc"] for x in ovh),
                spatz_elem=statistics.median(x["sigma"] for x in sig), overhead_runs=ovh, sigma_runs=sig)


def fit_attn_fixed_sigma(runs, A, P) -> CM.Params:
    """cost_fit.fit_attn with spatz_elem fixed: least squares only for attn_call, attn_iter, attn_row."""
    rows = []
    for x in runs:
        t = CM.attn_terms(*CF.attn_args(x), A, P, FULL, x["edges"])
        base = t["t_rows0"]
        sp = P.spatz_elem * t["elems"]
        if not x["async_"]:
            base += t["n_iter"] * (t["t_kv"] + t["t_comp"] + sp)
        else:
            base += t["n_iter"] * max(t["t_kv"], t["t_comp"], sp)
        rows.append((x["t"], base, [1.0, t["n_iter"], t["n_row"]]))
    return dataclasses.replace(P, **dict(zip(CF.ATTN_C[:3], CF.wls(rows))))


# ------------------------------------------------------------------------------------------- quality
def quality(gtrain, atrain, rr, A, P) -> dict:
    """Fit quality: GEMM per sweep shape (Spearman, model first choice within 6 %, measured / model of the fastest),
    mean |model / measured - 1| per class, region runs per class, row kernels per type."""
    gtrain = [dict(x) for x in gtrain]
    atrain = [dict(x) for x in atrain]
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
               gemm_ratio=(g["ratio_min"], g["ratio_med"], g["ratio_max"]),
               gemm_mae=mae([x["model"] / x["t"] - 1 for x in gtrain]),
               attn_groups=a["groups"], attn_rho=a["mean_rho"], attn_within6=a["within"],
               attn_mae=mae([x["model"] / x["t"] - 1 for x in atrain]),
               region_gemm_mae=mae([CF.region_model(x, A, P) / x["t"] - 1 for x in rg if not CF.small_group(x)]),
               region_gemm_small_mae=mae([CF.region_model(x, A, P) / x["t"] - 1 for x in rg if CF.small_group(x)]),
               region_attn_mae=mae([CF.region_model(x, A, P) / x["t"] - 1 for x in ra]),
               n=dict(gemm=len(gtrain), attn=len(atrain), region_gemm=len(rg), region_attn=len(ra)))
    for typ in CM.ROW_TYPES:
        xs = [x for x in rr if x["src"] == "s3" and x["type"] == typ]
        out[f"row_{typ}_mae"] = mae([CM.row_ns(typ, x["rows"], x["n"], P, x["R"]) / x["t"] - 1 for x in xs])
    return out


def data():
    """(H1 constants, H1 arch, H1 GEMM / attention / region runs with H1 times (splitK post-fix), the same with H1b
    times)."""
    c = constants.load()
    A1 = KM._arch(c)
    P1 = CM._params(c)
    t = h1b_times()
    g1 = [x for x in CF.postfix(CF.gemm_runs(), P1.gemm_mnstep_red) if x["kind"] == "sweep"]
    a1 = [x for x in CF.attn_runs() if x["kind"] == "train"]
    rr1 = CF.region_runs()
    gb, ab = swap(g1, t), swap(a1, t)
    rrb = [dict(x, t=t[x["r"]["run_dir"]]) for x in rr1 if x["r"]["run_dir"] in t]
    return c, A1, P1, g1, a1, rr1, gb, ab, rrb


def fit_variants():
    c, A1, P1, g1, a1, rr1, gb, ab, rrb = data()
    seed = dataclasses.replace(CF.seed_params(c), burst=P1.burst)
    # all-fitted
    Pf = dataclasses.replace(seed, dma_lat=P1.dma_lat, bcast_lat=P1.bcast_lat, red_lat=P1.red_lat)
    Pf, nfit_f = CF.fit_gemm(gb, A1, Pf, free_red=True)
    Pf = CF.fit_attn(ab, A1, Pf)
    Pf = dataclasses.replace(Pf, edge_link_factor=CF.fit_edge_factor(rrb, A1, Pf)[0], row=CF.fit_rows(rrb))
    # calibrated
    cal = calibrate(A1, seed)
    Ac = dataclasses.replace(A1, call_overhead_cyc=cal["call_overhead_cyc"])
    Pc = dataclasses.replace(seed, dma_lat=cal["dma_lat"], bcast_lat=cal["bcast_lat"], red_lat=cal["red_lat"],
                             spatz_elem=cal["spatz_elem"])
    Pc, nfit_c = CF.fit_gemm(gb, Ac, Pc, free_red=True)
    Pc = fit_attn_fixed_sigma(ab, Ac, Pc)
    Pc = dataclasses.replace(Pc, edge_link_factor=CF.fit_edge_factor(rrb, Ac, Pc)[0], row=CF.fit_rows(rrb))
    keep = {x["r"]["run_dir"] for x in gb} | {x["r"]["run_dir"] for x in ab} | {x["r"]["run_dir"] for x in rrb}
    pair = lambda xs: [x for x in xs if x["r"]["run_dir"] in keep]  # noqa: E731
    q = dict(h1=quality(pair(g1), pair(a1), pair(rr1), A1, P1),
             h1_on_h1b=quality(gb, ab, rrb, A1, P1),
             allfit=quality(gb, ab, rrb, A1, Pf),
             calibrated=quality(gb, ab, rrb, Ac, Pc))
    n = dict(gemm=len(gb), gemm_fit_allfit=nfit_f, gemm_fit_calibrated=nfit_c, attn=len(ab), region=len(rrb),
             gemm_h1=len(g1), attn_h1=len(a1), region_h1=len([x for x in rr1 if x["src"] in ("s3", "s1")]))
    return dict(A1=A1, P1=P1, Ac=Ac, Pc=Pc, Pf=Pf, cal=cal, q=q, n=n)


def pjson(P, A) -> dict:
    js = {f: getattr(P, f) for f in FITTED}
    js["row"] = {k: list(v) for k, v in P.row.items()}
    return dict(params=js, arch=dict(call_overhead_cyc=A.call_overhead_cyc))


def main():
    v = fit_variants()
    A1, P1, Ac, Pc, Pf, cal, q, n = (v[k] for k in ("A1", "P1", "Ac", "Pc", "Pf", "cal", "q", "n"))
    out = pjson(Pc, Ac)
    out["meta"] = dict(label="estimate", variant="calibrated",
                       source="workload_modeling/cost_fit_h1b.py on results/runs_h1b.csv set fit and the H1b traces "
                              "(trace_summary_h1b.json, trace_dma_h1b.json)",
                       runs=n, kept_from_h1=["burst"], calibration={k: cal[k] for k in cal if not k.endswith("_runs")},
                       calibration_runs=dict(overhead=cal["overhead_runs"], sigma=cal["sigma_runs"]),
                       variants=dict(allfit=pjson(Pf, A1), h1=pjson(P1, A1)), quality=q)
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
    print(f"runs used: {n}")
    print("\n| parameter | H1 | H1b all-fitted | H1b calibrated | how (calibrated) |\n|---|---|---|---|---|")
    how = dict(burst="kept from H1", dma_lat="trace", bcast_lat="trace", red_lat="trace", spatz_elem="trace")
    for f in FITTED:
        print(f"| {f} | {getattr(P1, f):.4g} | {getattr(Pf, f):.4g} | {getattr(Pc, f):.4g} | {how.get(f, 'fit')} |")
    print(f"| redmule_call_overhead (cycles) | {A1.call_overhead_cyc:.4g} | {A1.call_overhead_cyc:.4g} (H1) | "
          f"{Ac.call_overhead_cyc:.4g} | trace |")
    for typ in CM.ROW_TYPES:
        print(f"| row {typ} c / e | {P1.row[typ][0]:.0f} / {P1.row[typ][1]:.4f} | {Pf.row[typ][0]:.0f} / "
              f"{Pf.row[typ][1]:.4f} | {Pc.row[typ][0]:.0f} / {Pc.row[typ][1]:.4f} | fit |")
    print("\ncalibration runs:")
    for x in cal["overhead_runs"]:
        print(f"  gemm {x['run']}: {x['calls']} calls, {x['call_ns']:.1f} ns per call, array {x['array_ns']:.1f} ns, "
              f"overhead {x['overhead_cyc']:.1f} cycles")
    for x in cal["sigma_runs"]:
        print(f"  attn {x['run']}: Spatz busy {x['spatz_busy_ns']} ns / {x['n_spatz']} elements = {x['sigma']:.4f} ns")
    print(f"  latencies (ns), {cal['n_paired']} traced runs paired with H1 ({cal['n_load']} loads, "
          f"{cal['n_bcast']} multicasts, {cal['n_red']} reductions):")
    for k in ("dma_lat", "bcast_lat", "red_lat"):
        print(f"    {k}: H1 all traces {cal[k + '_h1_all']:.2f}, H1 same runs {cal[k + '_h1_paired']:.2f}, "
              f"H1b {cal[k + '_h1b_direct']:.2f} -> calibrated {cal[k]:.2f}")
    print("\n| fit quality (same runs) | H1 (H1 times) | H1 params on H1b | H1b all-fitted | H1b calibrated |\n"
          "|---|---|---|---|---|")
    f = (lambda v: f"{v:.3f}" if isinstance(v, float) else
         ", ".join(f"{u:.2f}" for u in v) if isinstance(v, tuple) else str(v))
    for k in q["h1"]:
        print(f"| {k} | " + " | ".join(f(q[m][k]) for m in ("h1", "h1_on_h1b", "allfit", "calibrated")) + " |")
    print(f"\nwrote {OUT.relative_to(CF.REPO)}")


if __name__ == "__main__":
    main()
