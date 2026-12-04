#!/usr/bin/env python3
"""Stage-1 baseline revised for the SummaGEMM splitK race fix (design docs/designs/stage1-submesh-mapping.md, S2b).

    baseline_s2b.py list | run | table

The stage-1 plan picks (h1_plan, h1_plan_w1b: plan_runs.py pick, upstream's rule; h1_psweep, h1_psweep_w1b:
plan_sweep.py pick, the plan-constrained sweep) were measured on kernels with the splitK race R-C5b (kernel fix
c4f8bcc, with R-C5 df8c107). S2 (region_regress.py) reran every pick on the fixed kernels: splitK picks got slower,
so another candidate of the same key may now be the fastest. This driver reselects each key fairly:

  * keys whose pick is not splitK: no other candidate can overtake it (splitK candidates only get slower, the
    others keep their time), so the pick stays;
  * keys whose pick is splitK: T = the pick's time on the fixed kernels (S2 rerun). Every other candidate of the
    key simulated in stage 1 (sweep: same run variant; upstream rule: upstream's settings and fixes for the key)
    with a stage-1 time <= T is rerun on the fixed kernels at 8 x 8: splitK ones because the fix changes their time
    (and maybe their output check: candidates that failed it are rerun too), non-splitK ones because one of them
    may become the pick and the revised value is a fixed-kernel run (non-square groups move by code placement,
    S2). Candidates slower than T in stage 1 cannot win and are not rerun. New pick = the fastest candidate that
    passed the check, by fixed-kernel time where it has one, else its stage-1 time.
  * h1_plan keys whose pick is a recorded fallback (upstream's own settings failed the check in stage 1): those
    failed upstream settings are rerun too, to see whether the race caused the failure; the rule (fastest passing
    candidate, fallback included) is kept.
  * A rerun whose kernel_cfg.py is byte-identical to that of a folder S2 already reran reuses the S2 run.

Revised value of every key: the fixed-kernel time of its pick where there is one (S2 or here), else the stage-1
time (only h1_plan_w1b's vision picks, all non-splitK, which S2 did not rerun). The stage-1 pick files stay as
they are (history; plan_sweep.py / plan_runs.py pick rewrite them from the run CSVs, which are unchanged too).

Outputs:
  results/region_s2b_h1.csv    one row per rerun folder (or reused S2 folder) of this step, with its purpose;
  results/baseline_s2b_h1.csv  one row per group and run key: stage-1 pick and time, revised pick and time,
                               kernel commit, what changed; run_dir = the stage-1 run folder of the revised pick
                               (its identity in plan_runs_h1.csv / plan_sweep_h1.csv), run_dir_fixed = the
                               fixed-kernel run folder the time comes from (empty: stage-1 time). to_constants.py,
                               the explorer and the region plan read it as an overlay on the stage-1 pick files.
Run folders: $SHVLA_DATA/stage1-h1/region-s2b/<old folder below stage1-h1, '/' -> '__'>/. `run` is resumable.
Environment as region_regress.py (KREPO = the region kernel checkout, SHVLA_ROOT = the main checkout; `source
infra/env.sh`). Times are `measured`; composed sums are estimates.
"""
import argparse
import csv
import sys
from pathlib import Path

import region_regress as RR

HERE = RR.HERE
RES = RR.RES
DATA = RR.DATA
RUNS = DATA / "region-s2b"
RERUN_CSV = RES / "region_s2b_h1.csv"
OUT_CSV = RES / "baseline_s2b_h1.csv"
FIX = "c4f8bcc"          # SummaGEMM splitK: wait for RedMulE before the end-of-step barrier (R-C5b)
# group -> (stage-1 pick file, selection, page)
GROUPS = {
    "h1_plan": ("plan_pick_h1.csv", "upstream", "W1"),
    "h1_plan_w1b": ("plan_pick_w1b_h1.csv", "upstream", "W1-b"),
    "h1_psweep": ("plan_sweep_pick_w1_h1.csv", "constrained", "W1"),
    "h1_psweep_w1b": ("plan_sweep_pick_w1b_h1.csv", "constrained", "W1-b"),
}
# repeat of one S2 run on this driver's kernel commit: the S2 and S2b reruns are mixed only if it matches
REPEAT = "plan_sweep/expert.gemm_50x32x720@50x32x720/splitK_x1y2g32_t32x32x32"
RERUN_FIELDS = ["key", "kernel", "cand", "strategy", "purpose", "old_ns", "old_status", "new_ns", "bad", "max_ulp",
                "status", "kernel_commit", "reused_s2", "run_dir", "old_run_dir"]
OUT_FIELDS = ["group", "key", "vid", "kernel", "count", "cand_stage1", "ns_stage1", "cand", "ns", "change",
              "attribution", "reruns", "kernel_commit", "run_dir", "run_dir_fixed", "run_dir_stage1"]


def rd(name):
    p = RES / name
    return list(csv.DictReader(open(p, newline=""))) if p.exists() else []


def splitk(r):
    return r.get("strategy") == "splitK"


def candidates(sel, p, runs):
    """Stage-1 runs of a pick's key that have a time (also those that failed the output check)."""
    if sel == "constrained":
        return [r for r in runs["constrained"] if r["vid"] == p["vid"] and r["time_ns"]]
    return [r for r in runs["upstream"] if r["key"] == p["key"] and r["time_ns"]]


def load_runs():
    return {"upstream": rd("plan_runs_h1.csv"), "constrained": rd("plan_sweep_h1.csv")}


def s2_index():
    """S2 reruns: old folder -> row; kernel_cfg.py text -> old folder (for reuse of identical configs)."""
    s2 = {r["old_run_dir"]: r for r in rd("region_regress_h1.csv")}
    by_cfg = {}
    for d in s2:
        f = Path(d) / "kernel_cfg.py"
        if f.exists():
            by_cfg.setdefault(f.read_text(), d)
    return s2, by_cfg


def reruns_needed():
    """[(old folder, run row, purpose)] in a stable order, and the per-key T used."""
    runs = load_runs()
    s2, _ = s2_index()
    todo = {}
    for g, (fname, sel, _) in GROUPS.items():
        for p in rd(fname):
            cs = candidates(sel, p, runs)
            mine = [r for r in cs if r["run_dir"] == p["run_dir"]]
            assert len(mine) == 1, (g, p["key"])
            if sel == "upstream" and mine[0]["fix"].startswith("upstream opt() setting(s)"):
                # recorded fallback (plan_runs.fallback): upstream's own settings failed the check in stage 1;
                # the race may have caused that, so they are rerun (the pick rule, fastest passing, is kept)
                for r in cs:
                    if r is not mine[0] and splitk(r) and r["status"] != "ok":
                        todo.setdefault(r["run_dir"], (r, f"failed upstream setting ({g} {p['key']}, fallback pick)"))
            if not splitk(mine[0]):
                continue
            x = s2.get(p["run_dir"])
            assert x and x["status"] == "ok", (g, p["key"], "splitK pick without a passing S2 rerun")
            t = int(x["new_ns"])
            for r in cs:
                if r is mine[0] or int(r["time_ns"]) > t:
                    continue
                why = "reselect splitK" if splitk(r) else "reselect non-splitK"
                todo.setdefault(r["run_dir"], (r, f"{why} ({g} {p['key']}, T {t} ns)"))
    rep = str(DATA / REPEAT)
    s2r = s2[rep]
    todo.setdefault(rep, (dict(key=s2r["key"], kernel=s2r["kernel"], cand=s2r["cand"], strategy="splitK",
                               time_ns=s2r["old_ns"], status="ok", run_dir=rep),
                          f"repeat of the S2 rerun ({s2r['new_ns']} ns, kernel aef360b)"))
    return todo


def rerun_table(todo, run=False):
    s2, by_cfg = s2_index()
    rows = []
    items = sorted(todo.items(), key=lambda kv: int(kv[1][0]["time_ns"]))
    n_run = 0
    for i, (old, (r, purpose)) in enumerate(items):
        cfg = (Path(old) / "kernel_cfg.py").read_text()
        reuse = by_cfg.get(cfg) if not purpose.startswith("repeat") else None
        if reuse:
            x = s2[reuse]
            out, t, bad, mu = x["run_dir"], x["new_ns"], x["bad"], x["max_ulp"]
            t = int(t) if t else None
        else:
            out = RUNS / RR.out_dir(old).name
            t, bad, mu = RR.parse_log(out)
            if run and t is None:
                n_run += 1
                rc = RR.run_one(r["kernel"], Path(old), out)
                t, bad, mu = RR.parse_log(out)
                print(f"[{i + 1}/{len(items)}] {r['kernel']:<5} {r['time_ns']:>9} -> {t} ns, bad {bad}, max_ulp {mu}, "
                      f"exit {rc}  {Path(old).parent.name}/{Path(old).name}", flush=True)
        ok = t is not None and str(bad) == "0"
        out = Path(out)
        rows.append(dict(key=r["key"], kernel=r["kernel"], cand=r["cand"], strategy=r.get("strategy", ""),
                         purpose=purpose, old_ns=r["time_ns"], old_status=r["status"],
                         new_ns="" if t is None else t, bad="" if bad is None else bad, max_ulp="" if mu is None else mu,
                         status="ok" if ok else ("not run" if not (out / "run.log").exists() else
                                                 "fail" if t is None else "wrong"),
                         kernel_commit=RR.provenance(out)[0] if out.exists() else "",
                         reused_s2=reuse or "", run_dir=str(out) if out.exists() else "", old_run_dir=old))
    with open(RERUN_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RERUN_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def fixed_times(reruns):
    """old folder -> (status, ns, new folder, kernel commit) on the fixed kernels (S2, then this step)."""
    out = {}
    for r in rd("region_regress_h1.csv"):
        out[r["old_run_dir"]] = (r["status"], int(r["new_ns"]) if r["new_ns"] else None, r["run_dir"],
                                 RR.provenance(Path(r["run_dir"]))[0])
    for r in reruns:
        if r["purpose"].startswith("repeat"):
            continue
        out[r["old_run_dir"]] = (r["status"], int(r["new_ns"]) if r["new_ns"] else None, r["run_dir"],
                                 r["kernel_commit"])
    return out


def revise(reruns):
    runs = load_runs()
    fx = fixed_times(reruns)
    n_rerun = {}
    for r in reruns:
        if not r["purpose"].startswith("repeat"):
            n_rerun[r["old_run_dir"]] = 1
    rows = []
    for g, (fname, sel, _) in GROUPS.items():
        for p in rd(fname):
            cs = candidates(sel, p, runs)
            mine = next(r for r in cs if r["run_dir"] == p["run_dir"])
            best = None
            for r in cs:
                f = fx.get(r["run_dir"])
                if f is not None:
                    if f[0] != "ok":
                        continue
                    t, rd_, kc, src = f[1], f[2], f[3], "fixed"
                elif r["status"] == "ok" and not splitk(r):
                    t, rd_, kc, src = int(r["time_ns"]), r["run_dir"], RR.provenance(Path(r["run_dir"]))[0], "stage1"
                elif r["status"] == "ok" and splitk(mine) and splitk(r):
                    # a splitK candidate not rerun: its stage-1 time is above T, and it only gets slower
                    tp = fx[p["run_dir"]][1]
                    assert int(r["time_ns"]) > tp, (g, p["key"], r["cand"])
                    continue
                elif r["status"] == "ok":
                    # non-splitK pick: splitK candidates were slower in stage 1 and only get slower
                    assert int(r["time_ns"]) >= int(mine["time_ns"]), (g, p["key"], r["cand"])
                    continue
                else:
                    continue
                if best is None or t < best[0] or (t == best[0] and r is mine):
                    best = (t, r, rd_, kc, src)
            t, b, rd_, kc, src = best
            o = int(p["time_ns"])
            if b is not mine:
                change, attr = "pick", "R-C5b reselected"
            elif t != o:
                change = "time"
                attr = "R-C5b" if splitk(mine) else "placement"
            else:
                change, attr = "none", "identical" if src == "fixed" else "not rerun (non-splitK, stage-1 time)"
            reru = sum(1 for r in cs if r["run_dir"] in n_rerun)
            rows.append(dict(group=g, key=p["key"], vid=p.get("vid", ""), kernel=p["kernel"], count=p["count"],
                             cand_stage1=p["cand"], ns_stage1=o, cand=b["cand"], ns=t, change=change, attribution=attr,
                             reruns=reru, kernel_commit=kc, run_dir=b["run_dir"],
                             run_dir_fixed=rd_ if src == "fixed" else "", run_dir_stage1=p["run_dir"]))
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def report(rows):
    for g in GROUPS:
        rs = [r for r in rows if r["group"] == g]
        o = sum(int(r["count"]) * int(r["ns_stage1"]) for r in rs)
        n = sum(int(r["count"]) * int(r["ns"]) for r in rs)
        print(f"{g:<14} composed stage-1 {o / 1e6:.3f} ms -> revised {n / 1e6:.3f} ms ({100 * (n - o) / o:+.2f} %); "
              + ", ".join(f"{c} {sum(r['change'] == c for r in rs)}" for c in ("none", "time", "pick")))
        for st in ("vision", "connector", "prefix", "expert"):
            so = sum(int(r["count"]) * int(r["ns_stage1"]) for r in rs if r["key"].startswith(st + "."))
            sn = sum(int(r["count"]) * int(r["ns"]) for r in rs if r["key"].startswith(st + "."))
            print(f"    {st:<10} {so / 1e6:9.3f} -> {sn / 1e6:9.3f} ms")
        for r in rs:
            if r["change"] == "pick":
                print(f"    pick changed {r['key']}: {r['cand_stage1']} {r['ns_stage1']} ns -> {r['cand']} {r['ns']} ns")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["list", "run", "table"])
    a = ap.parse_args()
    todo = reruns_needed()
    if a.cmd == "list":
        s2, by_cfg = s2_index()
        n_reuse = 0
        for old, (r, why) in sorted(todo.items(), key=lambda kv: int(kv[1][0]["time_ns"])):
            reuse = by_cfg.get((Path(old) / "kernel_cfg.py").read_text()) if not why.startswith("repeat") else None
            n_reuse += bool(reuse)
            print(f"{r['kernel']:<5} {r.get('strategy', ''):<8} {r['time_ns']:>7} {r['status']:<6} "
                  f"{'reuse S2' if reuse else 'run     '} {Path(old).parent.name}/{Path(old).name}  [{why}]")
        print(f"{len(todo)} folders: {len(todo) - n_reuse} to run, {n_reuse} reuse an S2 rerun (identical kernel_cfg.py)")
        return 0
    reruns = rerun_table(todo, run=a.cmd == "run")
    rep = next(r for r in reruns if r["purpose"].startswith("repeat"))
    print(f"repeat check: {rep['purpose']} -> {rep['new_ns']} ns on {rep['kernel_commit']}")
    if any(r["status"] == "not run" for r in reruns):
        print("reruns incomplete")
        return 1
    report(revise(reruns))
    print(f"wrote {RERUN_CSV.relative_to(HERE.parents[1])} ({len(reruns)} rows), {OUT_CSV.relative_to(HERE.parents[1])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
