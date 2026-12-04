#!/usr/bin/env python3
"""Upstream's mapping rule against the S5 model's optimum, per W1 GEMM / FlatAttention key on the 8 x 8 chip.

    upstream_gap.py            writes results/upstream_gap_h1.csv (no simulation; ~3 min, the 8 x 8 pools)

For every W1 key (results/plan_sweep_pick_w1_h1.csv) of kernel gemm or attn:
  pool      the legal candidate pool on 8 x 8 at the plan's padding and HBM placement (region_sweep.pool: the
            S4 / S4b generators, default filters), each candidate with its S5 model time (estimate).
  optimum   the pool's best S5 time: optimal under the S5 model over this pool, not a hardware optimum. The pool's
            limits: tiles 32-256 in steps of 32, scales and groups powers of 2, padded work <= 2.5x, L1 budget,
            the plan's padding (FlatAttention) and the legality filters of workload_modeling.region.
  upstream  soft_hier_je opt() on the run's GEMM shape, fitted to the plan (plan_runs.fit: up to 2 settings, plus
            reshape tile variants), or upstream_rules.attn_opt (stage-1 fixes: padding, head coverage, row tile).
            Upstream simulates its settings and keeps the faster, so its model time is the best S5 time of them.
            A setting outside the pool (attn_opt may pad differently from the plan) is scored with the same model.
  measured  the optimum, if run (same lookup as upstream); upstream: the plan_sweep run of the same setting (same plan variant) on the fixed kernel: the S2b
            rerun, else the S2 rerun, else for splitK the stage-1 time plus c_mn,red x S (cost_fit.postfix,
            estimate), else the stage-1 time (code placement moves these by <= 0.9 %, S2). If that variant has no
            run of the setting (attn_opt's own padding), a run of it in another plan variant of the key (noted).
            Pick: the revised
            h1_psweep W1 pick (S2b overlay, fixed kernel), i.e. the best of our simulated top N, not an optimum.
Model times `estimate`, measured times `measured` unless t_src = corrected.
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gemm_upstream as GU  # noqa: E402
import plan_runs as PR  # noqa: E402
import plan_sweep as P  # noqa: E402
import region_sweep as RS  # noqa: E402
from workload_modeling import cost_fit, cost_model as CM, kernel_model as KM, region as RG  # noqa: E402
from workload_modeling import upstream_rules as UR  # noqa: E402

RES = HERE / "results"
OUT = RES / "upstream_gap_h1.csv"
FIELDS = ["key", "kernel", "count", "pool", "opt_cand", "opt_ns", "opt_run", "opt_meas_ns", "up_cands", "up_cand", "up_ns",
          "up_rank", "up_in_pool", "gap_model", "up_meas_cand", "up_meas_ns", "up_meas_src", "pick_cand",
          "pick_ns", "pick_rank", "pick_meas_ns", "note"]


def _rows(name):
    p = RES / name
    return list(csv.DictReader(open(p, newline=""))) if p.exists() else []


def fixed_times(wait):
    """{run_dir: (time_ns, t_src)} of plan_sweep runs on the fixed kernel (see module docstring)."""
    s2b = {r["old_run_dir"]: int(r["new_ns"]) for r in _rows("region_s2b_h1.csv")
           if r["status"] == "ok" and r["new_ns"]}
    s2 = {r["old_run_dir"]: int(r["new_ns"]) for r in _rows("region_regress_h1.csv")
          if r["status"] == "ok" and r["new_ns"]}
    out = {}
    for r in _rows("plan_sweep_h1.csv"):
        if r["status"] != "ok":
            continue
        d = r["run_dir"]
        if d in s2b:
            out[d] = (s2b[d], "s2b")
        elif d in s2:
            out[d] = (s2[d], "s2")
        elif r["kernel"] == "gemm" and r["strategy"] == "splitK":
            m_it, n_it, _ = KM.iterations(*cost_fit.setting(r))
            out[d] = (round(int(r["time_ns"]) + wait * m_it * n_it), "corrected")
        else:
            out[d] = (int(r["time_ns"]), "stage-1")
    return out


def upstream(kernel, key, run, plan, A, Pm):
    """Upstream's settings as (cand, S5 ns, note) for this run."""
    cfg = run["cfg"]
    if kernel == "gemm":
        out = {}
        for c in GU.opt(cfg["m_size"], cfg["n_size"], cfg["k_size"]):
            for f in PR.fit(c, cfg, RG.FULL, PR.gemm_edges(run)):
                f.setdefault("m_iter", f["m_size"] // (f["scale_y"] * f["m_tile"]))
                if RG.gemm_legal(f, RG.FULL, RG.DEFAULT_FILTERS):
                    out.setdefault(f["cand"], (f["cand"], int(f["est_ns"]), ""))
        return list(out.values())
    so = next(so for so in P.ATTN_OPS if f"{so[0]}." in key and so[1] in run["ops"])
    h, hkv, q, kv = P.attn_heads(plan, *so)
    s = UR.attn_opt(h, hkv, q, kv)
    u = dict(sx=s.sx, sy=s.sy, Br=s.Br, Bc=s.Bc, async_=s.async_, q_pad=s.q_pad, kv_pad=s.kv_pad)
    ns = int(CM.attn_ns(h, hkv, s.q_pad, s.kv_pad, RS.D, s.sx, s.sy, s.Br, s.Bc, s.async_, A, Pm, RG.FULL,
                        RS.attn_edges(run))["est_ns"])
    note = ""
    if (s.q_pad, s.kv_pad) != (cfg["q_pad"], cfg["kv_pad"]):
        note = (f"attn_opt pads q x kv to {s.q_pad} x {s.kv_pad}, the plan to {cfg['q_pad']} x {cfg['kv_pad']} "
                "(another layout)")
    return [(P.attn_name(u), ns, note)]


def rows():
    vs, pick = RS.w1()
    s2 = RS.s2_times()
    A, Pm = RS.G.ARCH, RS.params()
    fixed = fixed_times(Pm.gemm_mnstep_red)
    runs, other = {}, {}      # other: same key, any plan variant (attn_opt's own padding)
    for r in _rows("plan_sweep_h1.csv"):
        if r["status"] == "ok" and r["run_dir"] in fixed:
            runs.setdefault((r["vid"], r["cand"]), []).append(fixed[r["run_dir"]])
            other.setdefault((r["key"], r["cand"]), []).append(fixed[r["run_dir"]])
    out = []
    for key in RS.w1_keys():
        kernel, run, plan, logical, cs = RS.pool(key, "8x8", vs, pick)
        if kernel not in ("gemm", "attn"):
            continue
        vid = pick[key]["vid"]
        by = {c["cand"]: c for c in cs}
        best = cs[0]
        ups = upstream(kernel, key, run, plan, A, Pm)
        u = min(ups, key=lambda x: (x[1], x[0]))
        rank = by[u[0]]["model_rank"] if u[0] in by else 1 + sum(c["model_ns"] < u[1] for c in cs)
        um = [(min(runs[(vid, c)]), c) for c, _, _ in ups if (vid, c) in runs]
        um = min(um, key=lambda x: x[0][0]) if um else None
        notes = [n for _, _, n in ups if n]
        if um is None:
            um = [(min(other[(key, c)]), c) for c, _, _ in ups if (key, c) in other]
            um = min(um, key=lambda x: x[0][0]) if um else None
            if um:
                notes.append("upstream measured in another plan variant of this key (its own padding)")
        p_ns, p_cand, _ = s2[key]
        pc = by.get(p_cand)
        out.append(dict(
            key=key, kernel=kernel, count=pick[key]["count"], pool=len(cs), opt_cand=best["cand"],
            opt_ns=best["model_ns"], opt_run=int((vid, best["cand"]) in runs),
            opt_meas_ns=min(runs[(vid, best["cand"])])[0] if (vid, best["cand"]) in runs else "",
            up_cands=";".join(c for c, _, _ in ups), up_cand=u[0], up_ns=u[1], up_rank=rank,
            up_in_pool=int(u[0] in by), gap_model=f"{u[1] / best['model_ns']:.4f}",
            up_meas_cand=um[1] if um else "", up_meas_ns=um[0][0] if um else "", up_meas_src=um[0][1] if um else "",
            pick_cand=p_cand, pick_ns=pc["model_ns"] if pc else "", pick_rank=pc["model_rank"] if pc else "",
            pick_meas_ns=p_ns, note="; ".join(notes)))
    return out


def main():
    rs = rows()
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rs)
    print(f"wrote {OUT.relative_to(HERE.parents[1])}: {len(rs)} keys")
    for r in rs:
        print(f"{r['key']:<42} gap {r['gap_model']}  up r{r['up_rank']:<3} meas up {r['up_meas_ns'] or '-':>7} "
              f"({r['up_meas_src'] or '-'}) pick {r['pick_meas_ns']:>7} {r['note']}")


if __name__ == "__main__":
    main()
