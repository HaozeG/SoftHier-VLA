#!/usr/bin/env python3
"""Build the H1b run manifest (results/runs_h1b.csv) and a tarball of the configs it runs (H1b step).

    h1b_manifest.py [--tar /tmp/h1b_cfgs.tar]
    h1b_manifest.py --pilot [--tar /tmp/h1b_pilot.tar]   (results/runs_h1b_pilot.csv, see pilot())

Sets (every config is an existing H1 run's kernel_cfg.py, run unchanged on H1b; ref_ns = the H1 time of that run):
  smoke88  the 52 h1_psweep W1 picks at 8 x 8 (the S2b overlay: the fixed-kernel rerun folder of each pick), plus the
           Eltwise default schedule of vision.eltwise_bias_1024x768_pOs (h1_plan pick, S2 rerun), so both Eltwise
           schedules run at 8 x 8;
  smoke44  S7 4 x 4 picks of every kernel class (results/region_pick_h1.csv): async and collective attention, splitN
           and splitK GEMM, LayerNorm, RMSNorm, RoPE, GELU, Eltwise default and pipelined;
  fit      the runs the S5 fit trains on (workload_modeling.cost_fit): GEMM sweep sources (gemm_sweep, gemm_smallm,
           gemm_upstream, gemm_transpose; status ok, bad 0), attn_sweep, and the region runs of results/region_runs_h1.csv
           with src s3 / s1 (kappa and the row-kernel fit); one row per H1 run folder.
Run folders: $SHVLA_DATA/stage1-h1b/<set>/<name>/ (name: the H1 folder below stage1-h1/ for `fit`,
<R>/<key>/<cand> for smoke). The manifest is run with manifest_runs.py.
"""
import argparse
import csv
import os
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = RES / "runs_h1b.csv"
FIELDS = ["set", "name", "kernel", "region", "run_dir", "ref_ns", "ref_run_dir", "note", "measured_ns", "bad",
          "max_ulp", "status", "wall_s", "commit"]
H1 = "stage1-h1/"
KERNEL_OF = {"gemm_sweep_h1.csv": "gemm", "gemm_smallm_h1.csv": "gemm", "gemm_upstream_h1.csv": "gemm",
             "gemm_transpose_h1.csv": "gemm", "attn_sweep_h1.csv": "attn"}
SMOKE44 = ["vision.flatattention_12x1024x1024x64", "prefix.flatattention_15x241x241x64",
           "expert.flatattention_15x50x241x64", "vision.layernorm_1024x768", "prefix.rmsnorm_241x960",
           "prefix.rope_241x960", "vision.gelu_1024x3072", "connector.eltwise_scale_192x960_pOs",
           "vision.eltwise_bias_1024x768_pOs", "prefix.gemm_241x2560x960", "expert.gemm_50x2048x720",
           "vision.gemm_1024x768x768"]


def rows(name):
    return list(csv.DictReader(open(RES / name, newline="")))


def tail(run_dir):
    return run_dir.split(H1, 1)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", default="/tmp/h1b_cfgs.tar")
    ap.add_argument("--pilot", action="store_true", help="write the pilot manifest (results/runs_h1b_pilot.csv) instead")
    a = ap.parse_args()
    out = []
    if a.pilot:
        return pilot(a)

    def add(set_, name, kernel, region, src_dir, ref_ns, note=""):
        cfg = Path(src_dir) / "kernel_cfg.py"
        assert cfg.exists(), cfg
        out.append(dict(set=set_, name=name, kernel=kernel, region=region,
                        run_dir=f"$SHVLA_DATA/stage1-h1b/{set_}/{name}", ref_ns=ref_ns, ref_run_dir=src_dir,
                        note=note, _cfg=cfg))

    s2b = [r for r in rows("baseline_s2b_h1.csv")]
    for r in s2b:
        if r["group"] == "h1_psweep":
            add("smoke88", f"8x8/{r['key']}/{r['cand']}", r["kernel"], "8x8", r["run_dir_fixed"] or r["run_dir"],
                r["ns"], "h1_psweep W1 pick (S2b overlay)")
    r = next(r for r in s2b if r["group"] == "h1_plan" and r["key"] == "vision.eltwise_bias_1024x768_pOs")
    assert r["cand"] == "default"
    add("smoke88", f"8x8/{r['key']}/default", "elt", "8x8", r["run_dir_fixed"] or r["run_dir"], r["ns"],
        "h1_plan pick: Eltwise default schedule at 8x8")
    picks = {p["key"]: p for p in rows("region_pick_h1.csv") if p["region"] == "4x4"}
    for k in SMOKE44:
        p = picks[k]
        add("smoke44", f"4x4/{k}/{p['cand']}", p["kernel"], "4x4", p["run_dir"], p["measured_ns"], "S7 4x4 pick")
    seen = set()
    for name, kern in KERNEL_OF.items():
        for r in rows(name):
            if r.get("status") != "ok" or str(r.get("bad") or "0") != "0" or not r.get("time_ns"):
                continue
            if r["run_dir"] in seen:
                continue
            seen.add(r["run_dir"])
            add("fit", tail(r["run_dir"]), r.get("kernel") or kern, "8x8", r["run_dir"], r["time_ns"], name)
    for r in rows("region_runs_h1.csv"):
        if r["src"] not in ("s3", "s1") or str(r.get("bad") or "0") != "0" or r["run_dir"] in seen:
            continue
        seen.add(r["run_dir"])
        add("fit", tail(r["run_dir"]), r["kernel"], r["region"], r["run_dir"], r["time_ns"],
            f"region_runs_h1.csv src {r['src']}")
    names = [(x["set"], x["name"]) for x in out]
    assert len(names) == len(set(names))
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for x in out:
            w.writerow({k: x.get(k, "") for k in FIELDS})
    with tarfile.open(a.tar, "w") as t:
        for x in out:
            t.add(x["_cfg"], arcname=f"stage1-h1b/{x['set']}/{x['name']}/{x['kernel']}_cfg.py")
    print(f"{OUT.relative_to(HERE)}: {len(out)} rows " +
          str({s: sum(x['set'] == s for x in out) for s in ('smoke88', 'smoke44', 'fit')}) + f"; configs in {a.tar}")
    return 0


def pilot_order(out: list[dict]) -> list[dict]:
    """Cheapest (region, key) group first (sum of H1 times), rows of a group together: the runners take rows in file
    order, so the groups complete one by one and a pilot cut short still holds whole groups for the regret check."""
    cost = {}
    for x in out:
        g = tuple(x["name"].split("/")[:2])
        cost[g] = cost.get(g, 0) + int(x["ref_ns"] or 0)
    return sorted(out, key=lambda x: (cost[tuple(x["name"].split("/")[:2])], x["name"].split("/")[:2]))


def pilot(a):
    """Set pilot: the S6 pilot runs (results/region_pilot_h1.csv set pilot, 4x4 and 2x4: S5 top 20 + random sample +
    seeds per key), rerun on H1b as the held-out check of the refit's region ranking; ref_ns = the H1 time (empty for
    the 13 runs that failed on H1 before S1b). Attention settings illegal on H1b (Br / sy not a multiple of the Spatz
    count 8) are left out. Written to results/runs_h1b_pilot.csv (a separate file, so the running main manifest is not
    touched). Row order: pilot_order."""
    import re
    out, skipped = [], 0
    for r in rows("region_pilot_h1.csv"):
        if r["set"] != "pilot":
            continue
        m = re.match(r"attn_s(\d+)x(\d+)_b(\d+)x(\d+)", r["cand"])
        if m and (int(m.group(3)) // int(m.group(2))) % 8:
            skipped += 1
            continue
        cfg = Path(r["run_dir"]) / "kernel_cfg.py"
        assert cfg.exists(), cfg
        name = f"{r['region']}/{r['key']}/{r['cand']}"
        out.append(dict(set="pilot", name=name, kernel=r["kernel"], region=r["region"],
                        run_dir=f"$SHVLA_DATA/stage1-h1b/pilot/{name}", ref_ns=r["measured_ns"] if r["status"] == "ok" else "",
                        ref_run_dir=r["run_dir"], note=f"S6 {r['sel']}, H1 {r['status']}", _cfg=cfg))
    out = pilot_order(out)
    path = RES / "runs_h1b_pilot.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for x in out:
            w.writerow({k: x.get(k, "") for k in FIELDS})
    with tarfile.open(a.tar, "w") as t:
        for x in out:
            t.add(x["_cfg"], arcname=f"stage1-h1b/{x['set']}/{x['name']}/{x['kernel']}_cfg.py")
    print(f"{path.relative_to(HERE)}: {len(out)} rows ({skipped} attention settings illegal on H1b left out); "
          f"configs in {a.tar}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
