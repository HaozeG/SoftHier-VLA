#!/usr/bin/env python3
"""H1b cost-model evaluation (owner decisions (1) and (4), 2026-12-03): selection regret and pairwise ranking accuracy.

    SHVLA_HW=h1b h1b_eval.py      -> results/h1b_eval_groups.csv, results/h1b_eval_summary.csv (and a markdown print)

Models (parameters: workload_modeling.cost_fit_h1b.fit_variants, all estimate):
  calibrated   H1b, measured terms from H1b traces, overhead constants by least squares (used for ranking);
  allfit       H1b, every constant by least squares;
  h1           H1 parameters (constants.yaml) applied unchanged to H1b (transfer baseline).
Data (times measured):
  pilot        the S6 pilot rerun on H1b (results/runs_h1b_pilot.csv, 4x4 and 2x4; per (key, region) the S5 top 20 plus
               a random sample of the rest plus seeds, or every candidate for pools <= 80): held out, no H1b fit used it;
  loso_gemm    leave one shape out: the H1b GEMM sweep runs of the fit set (8x8), each shape scored with constants fitted
               without it (calibrated / allfit; h1: H1 constants, nothing refitted);
  loso_attn    the same for the attn_sweep shapes (attention constants refitted without the shape).
Per (data, group = key and region, model): the model's order of the measured candidates (ties by name); regret of the
model pick (t(pick) - t(best)) / t(best); best-of-top-N regret, N = 1..8; hit (pick is the fastest); pairwise accuracy
over candidate pairs whose measured times differ by >= 7 % (pairs closer than that are ties, code-placement noise M1,
counted and excluded). Summary per (data, region, class, model): mean / median / max regret, top-N means, hit rate,
share within 5 %, the W1-weighted aggregate sum count x (t(chosen) - t(best)) / sum count x t(best) (pilot; count =
calls per W1 policy call), and the pairwise accuracy over all pairs.
"""
import csv
import dataclasses
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "workload-modeling"))
import cost_inputs as CI  # noqa: E402
from workload_modeling import cost_fit as CF, cost_fit_h1b as F, cost_model as CM  # noqa: E402
from workload_modeling.region import FULL, Region  # noqa: E402

RES = HERE / "results"
TIE = 0.07
NS = range(1, 9)
MODELS = ("calibrated", "allfit", "h1")


def model_of(x, A, P):
    if x["kernel"] == "gemm":
        return CM.gemm_ns(*x["s"], A, P, x["R"], x["edges"])["est_ns"]
    return CM.attn_ns(*x["a"], A, P, x["R"], x["edges"])["est_ns"]


def as_x(row, t):
    """A cost_inputs._region_row as a model input (as cost_fit.region_runs)."""
    rx, ry = map(int, row["region"].split("x"))
    x = dict(kernel=row["kernel"], R=Region(0, 0, rx, ry), t=t)
    if row["kernel"] == "gemm":
        x["s"] = tuple(int(row[k]) for k in ("m_size", "n_size", "k_size", "m_tile", "n_tile", "k_tile", "sx", "sy",
                                             "groups")) + (row["strategy"],)
        x["edges"] = CF._edges(CF.TENSOR, CM.EDGES_GEMM, row["edges"])
    else:
        x["a"] = (int(row["hq"]), int(row["hkv"]), int(row["q_pad"]), int(row["kv_pad"]), 64, int(row["sx"]),
                  int(row["sy"]), int(row["Br"]), int(row["Bc"]), int(row["async"]))
        x["edges"] = CF._edges(CF.ATTN_TENSOR, CM.EDGES_ATTN, row["edges"])
    return x


def group_metrics(xs, key):
    """xs: [{cand, t, <key>: model ns}]; metrics of one group under one model."""
    tb = min(x["t"] for x in xs)
    order = sorted(xs, key=lambda x: (x[key], x["cand"]))
    top = {n: min(x["t"] for x in order[:n]) / tb - 1 for n in NS}
    ok = tie = tot = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            a, b = xs[i], xs[j]
            if abs(a["t"] - b["t"]) / min(a["t"], b["t"]) < TIE:
                tie += 1
                continue
            tot += 1
            ok += (a[key] - b[key]) * (a["t"] - b["t"]) > 0
    return dict(n=len(xs), best_ns=tb, pick=order[0]["cand"], pick_ns=order[0]["t"], regret=top[1],
                hit=int(order[0]["t"] == tb), **{f"top{n}": top[n] for n in NS}, pairs=tot, pairs_ok=ok,
                pairs_tie=tie)


def pilot_groups(models):
    rows = [r for r in csv.DictReader(open(RES / "runs_h1b_pilot.csv", newline="")) if r["status"] == "ok"]
    groups = {}
    for r in rows:
        rs, key, cand = r["name"].split("/")
        d = Path(os.path.expandvars(r["run_dir"]))
        x = as_x(CI._region_row("pilot", r["name"], r["kernel"], r["kernel"], d, r["measured_ns"], r["bad"]),
                 int(r["measured_ns"]))
        assert x["R"] == Region.parse(rs), (r["name"], x["R"])
        e = dict(cand=cand, t=x["t"])
        for m, (A, P) in models.items():
            e[m] = model_of(x, A, P)
        groups.setdefault(("pilot", rs, key, r["kernel"]), []).append(e)
    return groups


def loso_groups(v, gb, ab):
    """Leave one shape out on the H1b GEMM sweep runs and the attn_sweep runs."""
    groups = {}
    A1, P1, Ac, Pc, Pf = v["A1"], v["P1"], v["Ac"], v["Pc"], v["Pf"]
    shapes = sorted({x["shape"] for x in gb if x["src"] != "gemm_transpose"})
    for sh in shapes:
        tr = [x for x in gb if x["shape"] != sh]
        Pc_k, _ = CF.fit_gemm(tr, Ac, Pc, free_red=True)
        Pf_k, _ = CF.fit_gemm(tr, A1, Pf, free_red=True)
        for x in gb:
            if x["shape"] == sh and x["src"] != "gemm_transpose":
                groups.setdefault(("loso_gemm", "8x8", sh, "gemm"), []).append(dict(
                    cand=x["cand"], t=x["t"],
                    calibrated=CM.gemm_ns(*x["s"], Ac, Pc_k, FULL, x["edges"])["est_ns"],
                    allfit=CM.gemm_ns(*x["s"], A1, Pf_k, FULL, x["edges"])["est_ns"],
                    h1=CM.gemm_ns(*x["s"], A1, P1, FULL, x["edges"])["est_ns"]))
    for sh in sorted({x["shape"] for x in ab}):
        tr = [x for x in ab if x["shape"] != sh]
        Pc_k = F.fit_attn_fixed_sigma(tr, Ac, Pc)
        Pf_k = CF.fit_attn(tr, A1, Pf)
        for x in ab:
            if x["shape"] == sh:
                a = CF.attn_args(x)
                groups.setdefault(("loso_attn", "8x8", sh, "attn"), []).append(dict(
                    cand=x["cand"], t=x["t"], calibrated=CM.attn_ns(*a, Ac, Pc_k, FULL, x["edges"])["est_ns"],
                    allfit=CM.attn_ns(*a, A1, Pf_k, FULL, x["edges"])["est_ns"],
                    h1=CM.attn_ns(*a, A1, P1, FULL, x["edges"])["est_ns"]))
    return groups


def main():
    v = F.fit_variants()
    _, _, _, _, _, _, gb, ab, _ = F.data()
    models = dict(calibrated=(v["Ac"], v["Pc"]), allfit=(v["A1"], v["Pf"]), h1=(v["A1"], v["P1"]))
    count = {r["key"]: int(r["count"]) for r in csv.DictReader(open(RES / "plan_sweep_pick_w1_h1.csv", newline=""))}
    groups = pilot_groups(models)
    groups.update(loso_groups(v, gb, ab))
    gout = []
    for (data, rs, key, kern), xs in sorted(groups.items()):
        if len(xs) < 2:
            continue
        if data == "pilot":
            assert key in count, f"pilot key {key} has no W1 count in plan_sweep_pick_w1_h1.csv"
        for m in MODELS:
            g = group_metrics(xs, m)
            gout.append(dict(data=data, region=rs, key=key, kernel=kern, model=m, count=count.get(key, ""), **g))
    fields = list(gout[0])
    with open(RES / "h1b_eval_groups.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for g in gout:
            w.writerow({k: (round(x, 5) if isinstance(x, float) else x) for k, x in g.items()})
    summ = []
    cells = sorted({(g["data"], g["region"], g["kernel"]) for g in gout})
    cells += sorted({(g["data"], "all", g["kernel"]) for g in gout}) + sorted({(g["data"], "all", "all") for g in gout})
    for data, rs, kern in cells:
        for m in MODELS:
            gs = [g for g in gout if g["data"] == data and g["model"] == m and (rs == "all" or g["region"] == rs)
                  and (kern == "all" or g["kernel"] == kern)]
            if not gs:
                continue
            rg = [g["regret"] for g in gs]
            wts = [g["count"] for g in gs] if data == "pilot" else [1] * len(gs)
            s = dict(data=data, region=rs, kernel=kern, model=m, groups=len(gs),
                     regret_mean=statistics.mean(rg), regret_median=statistics.median(rg), regret_max=max(rg),
                     **{f"top{n}_mean": statistics.mean(g[f"top{n}"] for g in gs) for n in NS},
                     hit_rate=statistics.mean(g["hit"] for g in gs), within5=statistics.mean(r <= 0.05 for r in rg),
                     w1_regret=(sum(w * (g["pick_ns"] - g["best_ns"]) for w, g in zip(wts, gs))
                                / sum(w * g["best_ns"] for w, g in zip(wts, gs))) if data == "pilot" else "",
                     pairs=sum(g["pairs"] for g in gs), pairs_tie=sum(g["pairs_tie"] for g in gs),
                     pair_acc=(sum(g["pairs_ok"] for g in gs) / sum(g["pairs"] for g in gs))
                     if sum(g["pairs"] for g in gs) else "")
            summ.append(s)
    with open(RES / "h1b_eval_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]), lineterminator="\n")
        w.writeheader()
        for s in summ:
            w.writerow({k: (round(x, 5) if isinstance(x, float) else x) for k, x in s.items()})
    pct = lambda x: "-" if x == "" else f"{100 * x:.1f}"  # noqa: E731
    print("| data | region | class | model | groups | S5 #1 regret % mean / median / max | best-of-top-N regret % "
          "(N=1,2,3,4,6,8) | top-1 hit % | within 5 % | W1-weighted regret % | pairwise acc % (pairs, ties) |")
    print("|" + "---|" * 11)
    for s in summ:
        print(f"| {s['data']} | {s['region']} | {s['kernel']} | {s['model']} | {s['groups']} | "
              f"{pct(s['regret_mean'])} / {pct(s['regret_median'])} / {pct(s['regret_max'])} | "
              + ", ".join(pct(s[f'top{n}_mean']) for n in (1, 2, 3, 4, 6, 8)) + f" | {pct(s['hit_rate'])} | "
              f"{pct(s['within5'])} | {pct(s['w1_regret'])} | {pct(s['pair_acc'])} ({s['pairs']}, {s['pairs_tie']}) |")
    print("\nmodel numbers estimate, times measured; wrote results/h1b_eval_groups.csv, results/h1b_eval_summary.csv")


if __name__ == "__main__":
    main()
