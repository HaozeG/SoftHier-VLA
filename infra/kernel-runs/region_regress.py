#!/usr/bin/env python3
"""8 x 8 regression of the region kernels (design docs/designs/stage1-submesh-mapping.md, step S2).

    region_regress.py list | run | table     [--only TEXT]...

Every distinct pick (by run folder) of the h1_psweep pages W1 and W1-b (results/plan_sweep_pick_w1_h1.csv,
plan_sweep_pick_w1b_h1.csv) and of h1_plan (results/plan_pick_h1.csv) is re-run once, with its original
kernel_cfg.py unchanged (default region = the whole chip), on the region kernel branch (KREPO, `region-mapping`).
Run folders: $SHVLA_DATA/stage1-h1/region-s2/<old folder below stage1-h1, '/' -> '__'>/. The built softhier.elf is
copied into the folder after the run (for binary comparisons).

`run` is resumable: a folder whose run.log has a timer line is not run again. `run` and `table` write
results/region_regress_h1.csv: one row per run folder with the settings it serves (setting: W1 / W1-b / plan and
key), old and new ns, delta, the output check of the new run, and the attribution of the delta:
  identical  same ns
  R-C5b      splitK build (summa_group_reduce = 1): the race fix waits for RedMulE before the end-of-step barrier
  placement  other delta (non-square groups C6, Activation / Eltwise operand swap, or code placement M1)
  other      a non-splitK delta above PLACEMENT_MAX (to investigate)
Times are `measured`.

Environment (as S1): KREPO = the region kernel checkout; SHVLA_ROOT = the main checkout (the simulator stamp
records the arch path relative to it, so the arch passed is $SHVLA_ROOT/infra/kernel-runs/arch/arch_h1.py, same
sha256 as this worktree's copy; SHVLA_ARCH overrides); `source infra/env.sh` first.
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT_CSV = RES / "region_regress_h1.csv"
DATA = Path(os.environ.get("SHVLA_DATA", Path.home() / ".cache/softhier-vla")) / "stage1-h1"
RUNS = DATA / "region-s2"
PICKS = (("W1", "plan_sweep_pick_w1_h1.csv"), ("W1-b", "plan_sweep_pick_w1b_h1.csv"), ("plan", "plan_pick_h1.csv"))
PLACEMENT_MAX = 0.10     # |delta| above this on a non-splitK build is not put down to placement
BASE_KERNEL = "3a24d2c"  # kernel commit the region branch starts from
FIELDS = ["key", "kernel", "setting", "cand", "old_ns", "new_ns", "delta_pct", "bad", "max_ulp", "old_max_ulp",
          "status", "attribution", "old_kernel", "old_tree", "run_dir", "old_run_dir"]


def parse_log(d: Path):
    """(ns, bad, max_ulp) from run.log; None where missing."""
    log = (d / "run.log").read_text(errors="replace") if (d / "run.log").exists() else ""
    t = re.search(r"Execution period is (\d+) ns", log)
    bad, mu, n = 0, 0, 0
    for m in re.finditer(r"\[check\] cluster \d+: rows \d+, bad (\d+) \(nan \d+\), max_ulp (\d+)", log):
        bad += int(m.group(1)); mu = max(mu, int(m.group(2))); n += 1
    return (int(t.group(1)) if t else None), (bad if n else None), (mu if n else None)


def picks():
    """old run folder -> dict(kernel, cand, old_ns, settings=[(setting, key, count)])."""
    out = {}
    for tag, f in PICKS:
        for r in csv.DictReader(open(RES / f, newline="")):
            d = r["run_dir"].strip()
            e = out.setdefault(d, dict(kernel=r["kernel"], cand=r["cand"], old_ns=int(r["time_ns"]), settings=[]))
            assert e["old_ns"] == int(r["time_ns"]) and e["kernel"] == r["kernel"], (d, tag)
            e["settings"].append((tag, r["key"], int(r["count"])))
    return out


def out_dir(old: str) -> Path:
    rel = Path(old).resolve().relative_to(DATA.resolve())
    return RUNS / str(rel).replace("/", "__")


def cfg_fields(d: Path) -> dict:
    txt = (d / "kernel_cfg.py").read_text()
    return {k: v for k, v in re.findall(r"self\.(\w+)\s*=\s*(\S+)", txt)}


def provenance(d: Path):
    """(kernel commit, 7 chars, '+dirty' if the kernel worktree had a diff; GVSoC tree) of a run folder."""
    k = (d / "kernel_repo_commit.txt").read_text().split("\n") if (d / "kernel_repo_commit.txt").exists() else ["?"]
    try:
        tree = json.load(open(d / "sim_stamp.json"))["gvsoc_series"]["tree"][:7]
    except (OSError, KeyError, ValueError):
        tree = "?"
    return k[0][:7] + ("+dirty" if any(x.strip() for x in k[1:]) else ""), tree


def attribute(old_dir: Path, old_ns, new_ns):
    """identical / R-C5b / placement / other; ' (old build <sha>)' when the old run was not built from BASE_KERNEL."""
    if new_ns is None:
        return ""
    if new_ns == old_ns:
        return "identical"
    f = cfg_fields(old_dir)
    if f.get("summa_group_reduce") == "1":
        a = "R-C5b"
    else:
        a = "placement" if abs(new_ns - old_ns) <= PLACEMENT_MAX * old_ns else "other"
    ok = provenance(old_dir)[0]
    return a if ok == BASE_KERNEL else f"{a} (old build {ok})"


def run_one(kernel: str, old: Path, out: Path) -> int:
    env = dict(os.environ)
    env.setdefault("KREPO", str(HERE.parents[2] / "region-mapping-kernels"))
    # the simulator stamp records the arch path relative to the main checkout: use that copy (same sha256)
    arch = env.get("SHVLA_ARCH") or str(Path(env["SHVLA_ROOT"]) / "infra/kernel-runs/arch/arch_h1.py")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    p = subprocess.run([str(HERE / "run_kernel.sh"), kernel, str(old / "kernel_cfg.py"), str(out), "--arch", arch],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    (out / "run_kernel.out").write_text(f"exit {p.returncode}\n{p.stdout}")
    elf = Path(env["SOFTHIER_HOME"]) / "sw_build/softhier.elf"
    if p.returncode == 0 and elf.exists():
        shutil.copy(elf, out / "softhier.elf")
    return p.returncode


def table(pk):
    rows = []
    for old, e in pk.items():
        out = out_dir(old)
        t, bad, mu = parse_log(out)
        ot, _, omu = parse_log(Path(old))
        assert ot == e["old_ns"], (old, ot, e["old_ns"])
        okern, otree = provenance(Path(old))
        ok = t is not None and bad == 0
        status = "ok" if ok else ("not run" if not out.exists() else "fail" if t is None else "wrong")
        rows.append(dict(
            key=" ".join(sorted({k for _, k, _ in e["settings"]})), kernel=e["kernel"],
            setting=" ".join(f"{s}x{c}" for s, _, c in e["settings"]), cand=e["cand"], old_ns=e["old_ns"],
            new_ns=t if t is not None else "", delta_pct=f"{100 * (t - e['old_ns']) / e['old_ns']:+.2f}" if t else "",
            bad="" if bad is None else bad, max_ulp="" if mu is None else mu, old_max_ulp="" if omu is None else omu,
            old_kernel=okern, old_tree=otree, status=status, attribution=attribute(Path(old), e["old_ns"], t) if ok else "",
            run_dir=str(out) if out.exists() else "", old_run_dir=old))
    rows.sort(key=lambda r: (r["kernel"], r["key"], r["old_run_dir"]))
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def composed(pk):
    """setting -> (old ms, new ms or None): sum of count x ns over the page's picks (estimate, sums of measured)."""
    out = {}
    for tag, _ in PICKS:
        o = n = 0
        miss = False
        for old, e in pk.items():
            for s, _, c in e["settings"]:
                if s != tag:
                    continue
                t, bad, _ = parse_log(out_dir(old))
                o += c * e["old_ns"]
                if t is None:
                    miss = True
                else:
                    n += c * t
        out[tag] = (o / 1e6, None if miss else n / 1e6)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["list", "run", "table"])
    ap.add_argument("--only", action="append", default=[], help="only old run folders containing this text")
    a = ap.parse_args()
    pk = picks()
    sel = [d for d in pk if not a.only or any(s in d for s in a.only)]
    if a.cmd == "list":
        for d in sel:
            e = pk[d]
            print(f"{e['kernel']:<5} {e['old_ns']:>9}  {' '.join(s for s, _, _ in e['settings']):<14} {d}")
        print(f"{len(sel)} distinct run folders")
        return 0
    if a.cmd == "run":
        todo = [d for d in sel if parse_log(out_dir(d))[0] is None]
        print(f"{len(sel)} selected, {len(sel) - len(todo)} done, {len(todo)} to run", flush=True)
        for i, d in enumerate(sorted(todo, key=lambda d: pk[d]["old_ns"])):
            e = pk[d]
            rc = run_one(e["kernel"], Path(d), out_dir(d))
            t, bad, mu = parse_log(out_dir(d))
            print(f"[{i + 1}/{len(todo)}] {e['kernel']:<5} {e['old_ns']:>9} -> {t} ns, bad {bad}, max_ulp {mu}, "
                  f"exit {rc}  {Path(d).parent.name}/{Path(d).name}", flush=True)
    rows = table(pk)
    cnt = {}
    for r in rows:
        k = r["attribution"] or r["status"]
        cnt[k] = cnt.get(k, 0) + 1
    print(f"{OUT_CSV.relative_to(HERE.parents[1])}: {len(rows)} rows; " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())))
    for tag, (o, n) in composed(pk).items():
        print(f"  {tag:<5} composed old {o:.3f} ms, new " + (f"{n:.3f} ms ({100 * (n - o) / o:+.2f} %)" if n else "incomplete"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
