#!/usr/bin/env python3
"""Region smoke test of the region kernels (design docs/designs/stage1-submesh-mapping.md, step S3).

    region_smoke.py gen   [--wave A|B]... [--region 4x4]... [--force]
    region_smoke.py run   [--wave A|B]... [--region 4x4]... [--type T]...
    region_smoke.py table

For each region R (origin (0, 0); wave A: 8x4, 4x8, 4x4, 4x2, 2x2; wave B: the other 10 power-of-two shapes) and
each kernel type, one W1 run (h1_psweep page W1, results/plan_sweep_pick_w1_h1.csv; the layout plan's padding and
HBM placement) with a configuration legal on R, run once with the output check:

  type        W1 key                                 setting on R
  gemm_nosplit, gemm_splitN, gemm_splitK
              expert.gemm_50x720x720                 plan_sweep.gemm_cands(run, R, filters=frozenset()): the
                                                     kernel_model's best candidate of that strategy (est_ns, estimate)
  attn        expert.flatattention_15x50x241x64      plan_sweep.attn_cands(R): first candidate in the space's order
                                                     that is not async (15 heads: L4 needs an even head count per group)
  rmsnorm     expert.rmsnorm_50x720                  default parameters (D7)
  layernorm   vision.layernorm_1024x768              default parameters (the only LayerNorm shape of W1)
  activation  expert.silu_50x720                     default parameters
  elt_default, elt_pipeline
              expert.eltwise_bias_50x720             default schedule, and ELT_PIPELINE (D7a)
  rope        expert.rope_50x960                     default parameters

GEMM legality filters: the C4, C5, C6 filters of workload_modeling.region are switched off here (filters=frozenset())
since S1 fixed the three kernel bugs (R-C4, R-C5, R-C6); region.SWITCH is not changed. Region fields are set by
plan_sweep.write_cfg(..., region) (region.apply_region_cfg); each run checks that its kernel header defines
REGION_X0 / Y0 / RX / RY as R (region.header_region_ok, S4c; column region_ok), and a run whose header disagrees gets
status `region mismatch`.

`gen` writes every configuration first (one pass, so the candidates come from one state of the model code) into
$SHVLA_DATA/stage1-h1/region-s3/<R>/<type>/ and adds a row per (R, type) to results/region_smoke_h1.csv (status
pending, or `no candidate` with the reason). `run` runs the pending rows (resumable: a row with a time or a final
status is not run again), with SHVLA_SIM_TIMEOUT (default here 1200 s) per simulator process; wall_s is the wall
time of run_kernel.sh. Times `measured`, est_ns `estimate`.

Environment as region_regress.py: KREPO = the region kernel checkout, SHVLA_ROOT = the main checkout (arch path of
the simulator stamp), `source infra/env.sh` first.
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "workload-modeling"))   # workload_modeling.region (header check)
RES = HERE / "results"
OUT_CSV = RES / "region_smoke_h1.csv"
DATA = Path(os.environ.get("SHVLA_DATA", Path.home() / ".cache/softhier-vla")) / "stage1-h1"
RUNS = DATA / "region-s3"
WAVES = {"A": ["8x4", "4x8", "4x4", "4x2", "2x2"],
         "B": ["8x2", "2x8", "8x1", "1x8", "2x4", "4x1", "1x4", "2x1", "1x2", "1x1"]}
TYPES = {  # type -> (W1 key, how)
    "gemm_nosplit": ("expert.gemm_50x720x720", "Nosplit"),
    "gemm_splitN": ("expert.gemm_50x720x720", "splitN"),
    "gemm_splitK": ("expert.gemm_50x720x720", "splitK"),
    "attn": ("expert.flatattention_15x50x241x64", "attn"),
    "rmsnorm": ("expert.rmsnorm_50x720", "default"),
    "layernorm": ("vision.layernorm_1024x768", "default"),
    "activation": ("expert.silu_50x720", "default"),
    "elt_default": ("expert.eltwise_bias_50x720", "default"),
    "elt_pipeline": ("expert.eltwise_bias_50x720", "pipeline"),
    "rope": ("expert.rope_50x960", "default"),
}
FIELDS = ["region", "type", "key", "kernel", "setting", "source", "est_ns", "ns", "bad", "max_ulp", "check", "status",
          "region_ok", "wall_s", "run_dir", "note"]


def load():
    if not OUT_CSV.exists():
        return {}
    with open(OUT_CSV, newline="") as f:
        return {(r["region"], r["type"]): r for r in csv.DictReader(f)}


def save(rows):
    order = {r: i for i, r in enumerate(WAVES["A"] + WAVES["B"])}
    tidx = {t: i for i, t in enumerate(TYPES)}
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for k in sorted(rows, key=lambda k: (order.get(k[0], 99), tidx.get(k[1], 99))):
            w.writerow({x: rows[k].get(x, "") for x in FIELDS})


def regions(a):
    out = list(a.region or [])
    for wv in a.wave or []:
        out += WAVES[wv]
    return out or WAVES["A"]


def gen(a):
    import plan_sweep as P
    import plan_runs as PR
    from workload_modeling import region as RG
    from workload_modeling.region import Region
    _, vs = P.variants("W1")
    pick = {r["key"]: r["vid"] for r in csv.DictReader(open(RES / "plan_sweep_pick_w1_h1.csv", newline=""))}
    rows = load()
    for rs in regions(a):
        R = Region.parse(rs)
        for t, (key, how) in TYPES.items():
            if (rs, t) in rows and not a.force:
                continue
            k, run, plan = vs[pick[key]]
            assert k == key
            row = dict(region=rs, type=t, key=key, kernel=run["kernel"], status="pending")
            logical = PR.logical_shape(plan, key)
            c, note = None, ""
            if run["kernel"] == "gemm":
                cands = [c for c, _ in P.gemm_cands(run, logical, 10 ** 6, R, filters=frozenset())
                         if c["strategy"] == how]
                if cands:
                    c = min(cands, key=lambda c: c["est_ns"])
                    note = f"kernel_model best of {len(cands)} {how} candidates; C4/C5/C6 filters off (fixed in S1)"
                else:
                    note = (f"no {how} candidate on {rs}: needs >= 2 groups (one cluster each at least)"
                            if how != "Nosplit" else f"no Nosplit candidate on {rs}")
            elif run["kernel"] == "attn":
                cfg0 = run["cfg"]
                pre = ""
                try:
                    cands = [c for c, _ in P.attn_cands(plan, key, run, 10 ** 6, {}, R)]
                except ZeroDivisionError:
                    # S4 bug: upstream_rules.attn_opt halves the scale until the (pre-R-C9b) head coverage holds and
                    # reaches 0 when no group count covers the KV heads; take attn_cands' space without the seed
                    h, hkv, q, kv = P.attn_heads(plan, "expert", "cross_qk")
                    cands = [dict(c, source="attention space") for c in
                             P.attn_space(h, hkv, q, kv, R, pad=(cfg0["q_pad"], cfg0["kv_pad"]))]
                    pre = "attn_cands raised ZeroDivisionError in upstream_rules.attn_opt (seed skipped); "
                sync = [c for c in cands if not c.get("async_")]
                if sync:
                    c = sync[0]
                    note = pre + f"first non-async of {len(cands)} candidates (attention space order)"
                else:
                    # attn_space's head coverage (hkv <= G or hkv % G == 0) predates R-C9b (uneven head split);
                    # build a setting legal under the kernel limits only: groups of one cluster (L2), synchronous
                    # (L4), Br = all q rows of a head group (Br / sy multiple of 4 and of 64, L5), Bc = 128
                    hq, hkv = P.attn_heads(plan, "expert", "cross_qk")[:2]
                    Br = cfg0["q_pad"] * hq // hkv
                    c = dict(sx=1, sy=1, Br=Br, Bc=128, async_=0, q_pad=cfg0["q_pad"], kv_pad=cfg0["kv_pad"],
                             source="hand-built (L2, L4, L5)", fix="", region=R)
                    c["cand"] = P.attn_name(c)
                    assert cfg0["kv_pad"] % 128 == 0 and Br % 64 == 0
                    note = (pre + f"S4 attention space empty on {rs} ({len(cands)} candidates): its head-coverage "
                            f"rule (hkv {hkv} <= G or hkv % G == 0) predates R-C9b; hand-built setting, "
                            f"G = {R.n_clusters}, uneven head split")
            else:
                c = dict(cand="default", source="kernel default", fix="", pipeline=int(how == "pipeline"))
                if how == "pipeline":
                    c.update(cand="pipeline", source="ELT_PIPELINE")
            if c is None:
                rows[(rs, t)] = dict(row, status="no candidate", note=note)
                print(f"{rs:<4} {t:<13} no candidate: {note}")
                continue
            out = RUNS / rs / t
            out.mkdir(parents=True, exist_ok=True)
            for old in out.iterdir():
                if old.is_file():
                    old.unlink()
            cfg = out / f"{run['kernel']}_cfg.py"
            P.write_cfg(cfg, key, run, c, logical, R)
            assert RG.region_cfg_written(cfg.read_text(), R), cfg
            rows[(rs, t)] = dict(row, setting=c["cand"], source=c.get("source", ""), est_ns=c.get("est_ns", ""),
                                 run_dir=str(out), note=note)
            print(f"{rs:<4} {t:<13} {c['cand']:<32} {c.get('source', ''):<18} est {c.get('est_ns', '')}")
    save(rows)


def parse_log(d: Path):
    log = (d / "run.log").read_text(errors="replace") if (d / "run.log").exists() else ""
    t = re.search(r"Execution period is (\d+) ns", log)
    bad, mu, n = 0, 0, 0
    for m in re.finditer(r"\[check\] cluster \d+: rows \d+, bad (\d+) \(nan \d+\), max_ulp (\d+)", log):
        bad += int(m.group(1)); mu = max(mu, int(m.group(2))); n += 1
    return (int(t.group(1)) if t else None), (bad if n else None), (mu if n else None), n


def region_ok(d: Path, kernel: str, rs: str) -> str:
    """Column region_ok: the built header's REGION_X0 / Y0 / RX / RY against R (region.header_region_ok)."""
    from workload_modeling import region as RG
    return {True: "yes", False: "NO", None: ""}[RG.header_region_ok(d, kernel, RG.Region.parse(rs))]


def run(a):
    rows = load()
    sel = set(regions(a))
    todo = [k for k, r in rows.items() if k[0] in sel and r["status"] == "pending" and (not a.type or k[1] in a.type)]
    env = dict(os.environ)
    env.setdefault("SHVLA_SIM_TIMEOUT", "1200")
    arch = env.get("SHVLA_ARCH") or str(Path(env["SHVLA_ROOT"]) / "infra/kernel-runs/arch/arch_h1.py")
    order = {r: i for i, r in enumerate(WAVES["A"] + WAVES["B"])}
    todo.sort(key=lambda k: (order.get(k[0], 99), list(TYPES).index(k[1])))
    print(f"{len(todo)} runs, timeout {env['SHVLA_SIM_TIMEOUT']} s", flush=True)
    for i, k in enumerate(todo):
        r = rows[k]
        d = Path(r["run_dir"])
        for f in ("run.log", "build.log", "run_kernel.out"):
            (d / f).unlink(missing_ok=True)
        t0 = time.time()
        p = subprocess.run([str(HERE / "run_kernel.sh"), r["kernel"], str(d / f"{r['kernel']}_cfg.py"), str(d),
                            "--arch", arch], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        wall = time.time() - t0
        (d / "run_kernel.out").write_text(f"exit {p.returncode}\n{p.stdout}")
        t, bad, mu, n = parse_log(d)
        if "build failed" in p.stdout:
            status = "build failed"
        elif t is None:
            status = "timeout" if wall >= int(env["SHVLA_SIM_TIMEOUT"]) - 5 else "run failed"
        elif n == 0:
            status = "no check"
        else:
            status = "ok" if bad == 0 else "wrong"
        rok = region_ok(d, r["kernel"], k[0])
        if rok == "NO":
            status = "region mismatch"
        r.update(ns="" if t is None else t, bad="" if bad is None else bad, max_ulp="" if mu is None else mu,
                 check="" if bad is None else f"{n} clusters, bad {bad}, max_ulp {mu}", status=status,
                 region_ok=rok, wall_s=f"{wall:.0f}")
        save(rows)
        print(f"[{i + 1}/{len(todo)}] {k[0]:<4} {k[1]:<13} {r['setting']:<32} {r['ns'] or '-':>8} ns  {status:<12} "
              f"region {r['region_ok']}  {wall:.0f} s", flush=True)


def table(_a):
    rows = load()
    regs = [r for r in WAVES["A"] + WAVES["B"] if any(k[0] == r for k in rows)]
    print("region " + " ".join(f"{t[:9]:>9}" for t in TYPES))
    for rs in regs:
        cells = []
        for t in TYPES:
            r = rows.get((rs, t))
            s = "" if r is None else r["status"]
            cells.append({"ok": "pass", "no candidate": "n/a", "pending": "..."}.get(s, s[:9] or "-"))
        print(f"{rs:<6} " + " ".join(f"{c:>9}" for c in cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["gen", "run", "table"])
    ap.add_argument("--wave", action="append", choices=sorted(WAVES))
    ap.add_argument("--region", action="append")
    ap.add_argument("--type", action="append", choices=list(TYPES))
    ap.add_argument("--force", action="store_true", help="gen: regenerate rows that exist")
    a = ap.parse_args()
    {"gen": gen, "run": run, "table": table}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
