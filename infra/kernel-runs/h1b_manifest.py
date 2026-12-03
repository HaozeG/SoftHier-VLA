#!/usr/bin/env python3
"""Build the H1b run manifest (results/runs_h1b.csv) and a tarball of the configs it runs (H1b step).

    h1b_manifest.py [--tar /tmp/h1b_cfgs.tar]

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
    a = ap.parse_args()
    out = []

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


if __name__ == "__main__":
    raise SystemExit(main())
