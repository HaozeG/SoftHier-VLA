#!/usr/bin/env python3
"""Region sweep driver, first version (design docs/designs/stage1-submesh-mapping.md, steps S6 pilot and S7).

    region_sweep.py pools  [--set pilot|gap] [--key K]... [--region R]...
    region_sweep.py gen    [--set pilot|gap] [--mode pilot|top] [--top N] [--key K]... [--region R]...
    region_sweep.py run    [--set ...] [--key K]... [--region R]... [--limit N]
    region_sweep.py table  [--csv results/region_pilot_h1.csv]
    region_sweep.py s7table [--set s7|s7b]
    region_sweep.py h1btable                         (set h1b: picks, composed W1 vs H1, MFU, BWU_traffic)
    region_sweep.py traces [--run]

Per (W1 run key, region R): the legal candidate pool on R, built from the h1_psweep W1 variant of the key (results/
plan_sweep_pick_w1_h1.csv; the layout plan's padding and HBM placement stay as on 8 x 8, §1), with the S4 / S4b
generators and their default filters (plan_sweep.gemm_cands with top = all, plan_sweep.attn_cands with top = all;
both include their seeds). Every candidate of the pool is ranked here by the S5 cost model on R with the run's
tensor edges (GEMM: the generator's est_ns, which since S4c is cost_model.gemm_ns on R with the run's HBM_PLACE edges,
plan_runs.fit; attention: cost_model.attn_ns recomputed here with the run's edges, attn_space ranks with the default
attention edges) and, for comparison, by the baseline order (kernel_model.gemm_ns for GEMM, padded work per busy
cluster for attention). Before S4c the GEMM est_ns of reshaped candidates and seeds lacked the region and the plan's
edges (S6 log row), so S6 recomputed cost_model.gemm_ns here; the values are the same (pool model_ns and ranks of
every pilot and gap target unchanged).
Model times are `estimate`, measured times `measured`.

Selection modes:
  pilot  pool <= EXHAUSTIVE (80): every candidate; else the S5 top PILOT_TOP (20) plus a uniform random sample of
         PILOT_RANDOM (40) of the rest (random.Random(f"{SEED}:{key}:{region}"), fixed), plus the seeds;
  top    (S7) the S5 top N plus the seeds.
Seeds: the generators' seeds (upstream opt() clamped to R, the earlier sweep pick; attention: the plan setting if
legal on R, else upstream attn_opt on R), the h1_psweep 8 x 8 pick if it is in the pool, and the baseline order's
first choice. Column `sel` records why a candidate runs; the statistics of `table` use the full-pool ranks.

The `gap` set closes S3 coverage gaps (async attention on a region, a Nosplit group spanning R, Br / sy = 96).

Runs: $SHVLA_DATA/stage1-h1/region-s6/<R>/<key>/<cand>/ (one binary per run, output check in it), resumable and
idempotent (a row with a final status is not run again; a folder whose run.log has a time is parsed, not rerun).
Results: results/region_pilot_h1.csv (pilot and gap sets; `table` prints the analysis and writes
results/region_pilot_summary_h1.csv); `traces --run` reruns ~6 measured settings with run_kernel.sh --trace-only into
region-s6/traces/ and writes results/region_pilot_traces_h1.json (trace_summary.summarize, cost_inputs.trace, the S5
GEMM terms); the S5 input files (traces_h1.csv, trace_dma_h1.json, region_runs_h1.csv) are not touched. Environment as region_smoke.py: KREPO = the region
kernel checkout, SHVLA_ROOT = the main checkout (arch path), `source infra/env.sh` first.
"""
import argparse
import contextlib
import csv
import fcntl
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gemm_sweep as G  # noqa: E402

G.RANK_MODEL = "s5"
import plan_sweep as P  # noqa: E402

P.ATTN_RANK = "s5"
import plan_runs as PR  # noqa: E402
from workload_modeling import cost_model as CM, kernel_model as KM, region as RG  # noqa: E402
from workload_modeling.region import Region  # noqa: E402

RES = HERE / "results"
OUT_CSV = RES / "region_pilot_h1.csv"
TRACE_JSON = RES / "region_pilot_traces_h1.json"
DATA = Path(os.environ.get("SHVLA_DATA", Path.home() / ".cache/softhier-vla")) / "stage1-h1"
RUNS = DATA / "region-s6"
EXHAUSTIVE, PILOT_TOP, PILOT_RANDOM, SEED = 80, 20, 40, 6
D = 64

# pilot set (S6): regions 4x4 (wave A) and 2x4 (wave B); per stage a GEMM with a large pool and, where cheap, one
# with a small pool, and one attention shape. Cut to stay inside the run budget (measured wall time per run: vision
# attention ~62 s, vision / prefix GEMM 20-28 s, expert 11-14 s): vision attention (its pool on 4x4 / 2x4 has no
# legal async setting, L7, and its synchronous pool costs ~2 h), the second vision and prefix GEMMs, the connector.
PILOT_KEYS = ["vision.gemm_1024x768x768",
              "prefix.gemm_241x2560x960", "prefix.flatattention_15x241x241x64",
              "expert.gemm_50x720x720", "expert.gemm_50x32x720", "expert.flatattention_15x50x241x64"]
PILOT_REGIONS = ["4x4", "2x4"]
# L7 (found in S6): FlatAttention async mode fails the output check whenever sx < 8 (the chip width), on every region
# tried (vision 12x1024x1024x64: 11 settings on 4x4, 1 on 2x4, s4x4 on 8x4) and at 8x8 (L6, s4x8); every async run
# with sx = 8 passes (8x8 pick s8x4; on 8x4 s8x4 and s8x2). So L6 is one case of L7. Inference, not checked in the
# kernel: flatasync_run's multicasts use chip-wide masks (ARCH_NUM_CLUSTER_X / _Y - 1), unlike the collective mode.
# Workaround in S6: on a region below the full chip, async candidates with sx < chip X were dropped from the pool
# (ASYNC_ON_REGION = False); the gap set still ran them (allow_async). The FULL baseline is not changed.
# S1b (kernel d457724) fixed the cause (R-L7: set A O = O*e arguments when Tc > 1; R-L7b: intra-cluster sync when
# sx = 1), so async is allowed on regions again (S7). L4 (async needs an even group count per region) still applies
# through region.attn_legal in the generator. The switch stays for reruns at older kernel commits.
ASYNC_ON_REGION = True
# S7 set: every W1 run key of h1_psweep (plan_sweep_pick_w1_h1.csv) on the wave A regions (§9.2), in run order
# (4x4 and 2x2 first). Results results/region_sweep_h1.csv, runs region-s7/.
S7_REGIONS = ["4x4", "2x2", "8x4", "4x8", "4x2", "8x2"]  # wave A + 8x2 (owner, 2026-12-03)
S7_TOP = 4
# S7b set: the smaller regions, same method as s7 (owner, 2026-12-03; run on a second host, up to 4 slots in parallel).
# Results results/region_sweep_s7b_h1.csv, region_pick_s7b_h1.csv, region_sweep_summary_s7b_h1.csv; runs region-s7b/.
# No S6 reuse. run_dir is written as "$SHVLA_DATA/stage1-h1/region-s7b/..." (expanded when read), so the CSV names
# no host path. `run --set s7b` can run in several processes at once: each claims a pending row under a lock
# (region-s7b/.lock, claim file <run_dir>/.claim with the pid) and merges its result into the CSV under the same lock;
# a process gets its own simulator tree and kernel checkout through SOFTHIER_HOME and KREPO.
# Queued: 2x4, 8x1, 1x8, 4x1, 1x4, 2x1, 1x2, 1x1. Stopped by the owner on 2026-12-03 after the first four regions
# completed; the incomplete ones (1x4 18 of 180 runs, 1x1 4 probes, 2x1 and 1x2 none) were dropped, so the set
# covers the four completed regions only.
S7B_REGIONS = ["2x4", "8x1", "1x8", "4x1"]
# H1b set (owner, 2026-12-03): the same method as S7 on hardware H1b (arch_h1b.py: 8 Spatz units per cluster, simulator
# without patch 0010), regions in priority order, the full chip first (8 x 8 is a region here, not the S2 reference:
# its pool is built like every other region's, with the region-kernel rules, workload_modeling.region HW). Needs
# SHVLA_HW=h1b (legality rules, the refit S5 parameters results/cost_params_h1b.json). Seeds as S7 plus the H1 pick of
# the key on that region (results/region_pick_h1.csv; 8 x 8: the S2b overlay pick). Parallel-safe like s7b; runs
# $SHVLA_DATA/stage1-h1b/region-h1b/<R>/<key>/<cand>; results region_sweep_h1b.csv, region_pick_h1b.csv,
# region_sweep_summary_h1b.csv (h1btable).
# H1b wave 2 (owner request 2026-12-04): the regions H1 has and H1b lacked, in this run order: 4x2, 2x4 (2x4 was a
# pilot region only; the sweep makes it a selectable H1b region), 8x1, 1x8, 4x1.
H1B_REGIONS = ["8x8", "8x4", "4x8", "4x4", "2x2", "8x2",   # 8x2: owner addition 2026-12-04
               "4x2", "2x4", "8x1", "1x8", "4x1"]          # wave 2
DATA_H1B = DATA.parent / "stage1-h1b"
SWEEPS = {"s7": S7_REGIONS, "s7b": S7B_REGIONS, "h1b": H1B_REGIONS}
PARALLEL = ("s7b", "h1b")                           # sets whose `run` is parallel-safe and run_dir portable
# S6 runs reused in S7: same (key, region, cand) with an identical config file, status ok, not async (S1b changed only
# async attention builds with Tc > 1 or sx = 1, and the templates; GEMM and synchronous attention binaries unchanged)
S6_CSV = RES / "region_pilot_h1.csv"
S6_RUNS = DATA / "region-s6"
ROW_TYPE = {"norm": "rmsnorm", "lnorm": "layernorm", "acti": "activation", "rope": "rope"}   # cost_inputs.ROW_TYPE
# gap set: (key, region, what: a candidate name, "async" (S5-best async), "nosplit_span" (S5-best Nosplit group
# spanning R), why)
GAP = [
    ("vision.flatattention_12x1024x1024x64", "4x4", "async", "async attention on a region (S3 gap)"),
    ("vision.flatattention_12x1024x1024x64", "2x4", "async", "async attention on a region (S3 gap)"),
    ("vision.flatattention_12x1024x1024x64", "8x4", "attn_s8x4_b1024x1024_async|attn_s8x2_b512x1024_async|attn_s4x4_b1024x512_async",
     "L7 scope: async with sx = 8 (chip width) and sx = 4 on region 8x4"),
    # spanning Nosplit groups also run in the pilot set: vision.gemm_1024x768x768 Nosplit_x4y4g1 on 4x4 (S5 first
    # choice) and Nosplit_x2y4g1 on 2x4 (upstream seed; the generators build non-square Nosplit groups only from
    # upstream opt()); expert.gemm_50x720x720 has no spanning Nosplit candidate on 4x4 (M = 50 padded to 4 x 32 rows
    # exceeds the 2.5x work cap)
    ("prefix.gemm_241x2560x960", "4x4", "nosplit_span", "Nosplit group spanning R, second shape (S3 gap)"),
    ("prefix.flatattention_15x241x241x64", "4x1", "attn_s2x1_b96x256", "first Br / sy = 96 run (R-C9a remainder)"),
]
FIELDS = ["set", "key", "region", "kernel", "cand", "strategy", "sel", "source", "pool", "model_rank", "model_ns",
          "base_rank", "base_ns", "small_group", "measured_ns", "bad", "max_ulp", "status", "wall_s", "run_dir",
          "note"]
S7_FIELDS = ["set", "key", "stage", "count", "region", "kernel", "cand", "strategy", "sel", "source", "pool",
             "model_rank", "model_ns", "base_rank", "base_ns", "small_group", "measured_ns", "bad", "max_ulp", "status",
             "wall_s", "run_dir", "commit", "reused", "note"]


def outputs(set_):
    """(csv, run root, fields) of a set: pilot and gap share region_pilot_h1.csv, S7 has its own."""
    if set_ == "s7":
        return RES / "region_sweep_h1.csv", DATA / "region-s7", S7_FIELDS
    if set_ == "s7b":
        return RES / "region_sweep_s7b_h1.csv", DATA / "region-s7b", S7_FIELDS
    if set_ == "h1b":
        return RES / "region_sweep_h1b.csv", DATA_H1B / "region-h1b", S7_FIELDS
    return OUT_CSV, RUNS, FIELDS


def portable(p: Path) -> str:
    """run_dir as written to the CSV: below $SHVLA_DATA as the literal "$SHVLA_DATA/..." (s7b), else absolute."""
    try:
        return "$SHVLA_DATA/" + str(p.relative_to(DATA.parent))
    except ValueError:
        return str(p)


def rdir(s: str) -> Path:
    """Run folder of a CSV run_dir (expands $SHVLA_DATA)."""
    return Path(os.path.expandvars(s))


@contextlib.contextmanager
def locked(set_):
    """Exclusive lock of a set's run root (parallel `run` processes)."""
    root = outputs(set_)[1]
    root.mkdir(parents=True, exist_ok=True)
    with open(root / ".lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def claim(d: Path) -> bool:
    """Take <run_dir>/.claim (call under locked()); a claim whose pid is gone is stale and taken over."""
    f = d / ".claim"
    if f.exists():
        try:
            os.kill(int(f.read_text().split()[0]), 0)
            return False
        except (ValueError, IndexError, ProcessLookupError):
            f.unlink()
        except PermissionError:
            return False
    f.write_text(f"{os.getpid()} {os.environ.get('SOFTHIER_HOME', '')}\n")
    return True

_P = None


def params():
    global _P
    _P = _P or CM.params()
    return _P


# ------------------------------------------------------------------------------------------- pool and ranking
def w1():
    _, vs = P.variants("W1")
    pick = {r["key"]: r for r in csv.DictReader(open(RES / "plan_sweep_pick_w1_h1.csv", newline=""))}
    return vs, pick


gemm_edges = PR.gemm_edges
gemm_args = PR.gemm_args


def attn_edges(run):
    pl = run["place"]
    return (pl["Q_addr"], pl["K_addr"], pl["V_addr"], pl["O_eaddr"])


def small_group(kernel, c):
    """cost_fit.small_group: one-cluster or one-row GEMM groups with <= 8 active clusters; one-cluster attention."""
    if kernel == "attn":
        return int(c["sx"]) * int(c["sy"]) == 1
    if kernel != "gemm":
        return False
    sx, sy, g = int(c["scale_x"]), int(c["scale_y"]), int(c["groups"])
    return (sx * sy == 1 or sy == 1) and sx * sy * g <= 8


def pool(key, rs, vs, pick, allow_async=ASYNC_ON_REGION):
    """(kernel, run, plan, logical, candidates) with s5 / baseline ns and full-pool ranks on R (async attention
    settings dropped on a region below the full chip unless allow_async, L7)."""
    k, run, plan = vs[pick[key]["vid"]]
    assert k == key
    R = Region.parse(rs)
    logical = PR.logical_shape(plan, key)
    A, Pm = G.ARCH, params()
    if run["kernel"] == "gemm":
        assert G.RANK_MODEL == "s5"
        cs = [c for c, _ in P.gemm_cands(run, logical, 10 ** 6, R)]      # est_ns: S5 on R, run edges (S4c)
        for c in cs:
            c["model_ns"] = c["est_ns"]
            c["base_ns"] = int(KM.gemm_ns(*gemm_args(c), A)["est_ns"])
            c["base_key"] = (c["base_ns"], c["cand"])
    elif run["kernel"] != "attn":
        # row kernels (D7, D7a): default parameters, Eltwise with both schedules; model = cost_model.row_ns on R
        # (diagnostic only: every candidate runs)
        m, n = int(run["cfg"]["m_size"]), int(run["cfg"]["n_size"])
        cs = [dict(c, strategy="row") for c, _ in P.row_default_cands(run, R)] if RG.row_legal(run["kernel"], n) else []
        for c in cs:
            typ = (("elt_pipeline" if c["pipeline"] else "elt_default") if run["kernel"] == "elt"
                   else ROW_TYPE[run["kernel"]])
            c["model_ns"] = int(CM.row_ns(typ, m, n, Pm, R))
            c["base_ns"] = ""
            c["base_key"] = (c["model_ns"], c["cand"])
    else:
        cs = [c for c, _ in P.attn_cands(plan, key, run, 10 ** 6, {}, R)
              if allow_async or R.is_full or not c.get("async_") or c["sx"] == RG.FULL.rx]
        h, hkv = P.attn_heads(plan, *next(so for so in P.ATTN_OPS if f"{so[0]}." in key and so[1] in run["ops"]))[:2]
        e = attn_edges(run)
        if RG.HW == "h1b":         # attn_space does not know the H1b score-tile rule (region.ATTN_MIN_TILE_H1B)
            cs = [c for c in cs if RG.attn_legal(c, hkv, R)]
        for c in cs:
            assert RG.attn_legal(c, hkv, R), (key, rs, c["cand"])
            c["model_ns"] = int(CM.attn_ns(h, hkv, c["q_pad"], c["kv_pad"], D, c["sx"], c["sy"], c["Br"], c["Bc"],
                                           c["async_"], A, Pm, R, e)["est_ns"])
            active = len(RG.attn_group_heads(hkv, RG.attn_groups(c["sx"], c["sy"], R))) * c["sx"] * c["sy"]
            c["base_ns"] = ""          # padded-work order (attn_space's baseline sort key; padding fixed here)
            c["base_key"] = (round(1 / active, 5), -(c["Br"] // c["sy"]) * (c["Bc"] // c["sx"]), c["cand"])
    seen, uniq = set(), []
    for c in cs:
        if c["cand"] not in seen:
            seen.add(c["cand"])
            uniq.append(c)
    cs = sorted(uniq, key=lambda c: (c["model_ns"], c["cand"]))
    for i, c in enumerate(cs):
        c["model_rank"] = i + 1
    for i, c in enumerate(sorted(cs, key=lambda c: c["base_key"])):
        c["base_rank"] = i + 1
    return run["kernel"], run, plan, logical, cs


def select(key, rs, cs, mode, top, pick, extra=None):
    """{cand: sel tags} of the candidates to run. extra: {cand: tag} of further seeds (set h1b: the H1 pick)."""
    sel = {}

    def tag(c, t):
        sel.setdefault(c["cand"], []).append(t)
    if mode == "pilot" and len(cs) <= EXHAUSTIVE or cs and cs[0].get("strategy") == "row":
        for c in cs:
            tag(c, "exhaustive")
    else:
        n = PILOT_TOP if mode == "pilot" else top
        for c in cs[:n]:
            tag(c, "top")
        if mode == "pilot":
            rng = random.Random(f"{SEED}:{key}:{rs}")
            for c in rng.sample(cs[n:], min(PILOT_RANDOM, len(cs) - n)):
                tag(c, "random")
    for c in cs:
        s = c.get("source", "")
        if s and s not in ("sweep space", "attention space", "kernel default", "ELT_PIPELINE"):
            tag(c, "seed:" + {"upstream opt()": "upstream", "earlier sweep pick": "earlier",
                              "plan setting": "plan", "upstream attn_opt on the region": "upstream"}.get(s, s))
        if c["cand"] == pick[key]["cand"]:
            tag(c, "seed:8x8pick")
        if c["base_rank"] == 1:
            tag(c, "seed:base1")
        if extra and c["cand"] in extra:
            tag(c, extra[c["cand"]])
    return sel


def h1_picks():
    """{(key, region): cand} of the H1 picks: S7 regions (results/region_pick_h1.csv), S7b regions
    (region_pick_s7b_h1.csv if present) and 8 x 8 (the S2b overlay, s2_times)."""
    out = {(k, "8x8"): v[1] for k, v in s2_times().items()}
    for f in ("region_pick_h1.csv", "region_pick_s7b_h1.csv"):
        if (RES / f).exists():
            for r in csv.DictReader(open(RES / f, newline="")):
                if r.get("cand"):
                    out[(r["key"], r["region"])] = r["cand"]
    return out


# ------------------------------------------------------------------------------------------- csv
def load(set_="pilot"):
    path = outputs(set_)[0]
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {(r["key"], r["region"], r["cand"]): r for r in csv.DictReader(f)}


def w1_keys():
    return [r["key"] for r in csv.DictReader(open(RES / "plan_sweep_pick_w1_h1.csv", newline=""))]


def save(rows, set_="pilot"):
    path, _, fields = outputs(set_)
    if set_ in SWEEPS:
        korder = {k: i for i, k in enumerate(w1_keys())}
        rorder = {r: i for i, r in enumerate(SWEEPS[set_])}
        order = sorted(rows, key=lambda k: (rorder.get(k[1], 99), korder.get(k[0], 999),
                                            int(rows[k].get("model_rank") or 0), k[2]))
    else:
        korder = {k: i for i, k in enumerate(PILOT_KEYS)}
        order = sorted(rows, key=lambda k: (rows[k]["set"] != "pilot", korder.get(k[0], 99), k[0], k[1],
                                            int(rows[k].get("model_rank") or 0)))
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for k in order:
            w.writerow({x: rows[k].get(x, "") for x in fields})
    tmp.replace(path)


def targets(a):
    if a.set == "gap":
        out = [(k, r) for k, r, *_ in GAP]
    elif a.set in SWEEPS:
        out = [(k, r) for r in SWEEPS[a.set] for k in w1_keys()]
    else:
        out = [(k, r) for k in PILOT_KEYS for r in PILOT_REGIONS]
    return [(k, r) for k, r in out if (not a.key or k in a.key) and (not a.region or r in a.region)]


def cmd_pools(a):
    vs, pick = w1()
    tot, counts = 0, []
    print(f"{'key':<42} {'R':<4} {'pool':>5}  {'Nosplit':>7} {'splitN':>6} {'splitK':>6} {'attn':>5} {'async':>5}"
          f"  {'select':>6}")
    for key, rs in targets(a):
        kern, run, plan, logical, cs = pool(key, rs, vs, pick)
        st = {s: sum(c.get("strategy") == s for c in cs) for s in ("Nosplit", "splitN", "splitK")}
        na = sum(bool(c.get("async_")) for c in cs) if kern == "attn" else 0
        n = (len(select(key, rs, cs, "pilot", 0, pick)) if a.set == "pilot" else
             len(select(key, rs, cs, "top", a.top, pick)) if a.set in SWEEPS else 1)
        tot += n
        if a.set in SWEEPS:
            counts.append((key, rs, kern, n))
        print(f"{key:<42} {rs:<4} {len(cs):>5}  {st['Nosplit']:>7} {st['splitN']:>6} {st['splitK']:>6} "
              f"{len(cs) if kern == 'attn' else 0:>5} {na:>5}  {n:>6}")
    print(f"total runs selected: {tot}")
    if a.set in SWEEPS:
        estimate_wall(counts)


def wall_class(key, kern):
    """Expected wall time per run (s, estimate) from the S6 pilot (median per class, 4x4 / 2x4; regions below 4x4
    not measured in S6, S3 measured 10-16 s flat over region size for one shape per type)."""
    stage = key.split(".")[0]
    if kern == "attn":
        return 64 if stage == "vision" else 19 if stage == "prefix" else 14
    if kern == "gemm":
        return 27 if stage in ("vision", "connector") else 26 if stage == "prefix" else 12
    return 13


def estimate_wall(counts):
    """Print the S7 wall-time estimate per region (reused S6 runs not subtracted)."""
    per = {}
    for key, rs, kern, n in counts:
        per.setdefault(rs, [0, 0.0])
        per[rs][0] += n
        per[rs][1] += n * wall_class(key, kern)
    print("wall estimate (estimate; S6 medians per class: vision attention 64 s, vision / connector / prefix GEMM "
          "26-27 s, prefix attention 19 s, expert 12-14 s, row kernels 13 s):")
    for rs, (n, w) in per.items():
        print(f"  {rs:<4} {n:>4} runs  {w / 3600:5.2f} h{'  (extrapolated: no S6 data below 4x4)' if rs in ('2x2', '4x2') else ''}")
    print(f"  all  {sum(v[0] for v in per.values()):>4} runs  {sum(v[1] for v in per.values()) / 3600:5.2f} h")


def s6_reusable():
    """{(key, region, cand): S6 row} of S6 runs S7 may reuse: status ok, not async."""
    if not S6_CSV.exists():
        return {}
    out = {}
    for r in csv.DictReader(open(S6_CSV, newline="")):
        if r["status"] == "ok" and not r["cand"].endswith("_async") and r["kernel"] in ("gemm", "attn"):
            out[(r["key"], r["region"], r["cand"])] = r
    return out


def cmd_gen(a):
    vs, pick = w1()
    rows = load(a.set)
    out_csv, runs_root, _ = outputs(a.set)
    s6 = s6_reusable() if a.set == "s7" else {}
    h1p = h1_picks() if a.set == "h1b" else {}
    for key, rs in targets(a):
        kern, run, plan, logical, cs = pool(key, rs, vs, pick, allow_async=a.set == "gap" or ASYNC_ON_REGION)
        R = Region.parse(rs)
        if a.set == "gap":
            what = next(w for k, r, w, _ in GAP if (k, r) == (key, rs))
            why = next(y for k, r, _, y in GAP if (k, r) == (key, rs))
            if what == "nosplit_span":
                m = [c for c in cs if c["strategy"] == "Nosplit" and c["scale_x"] * c["scale_y"] == R.n_clusters]
            elif what == "async":
                m = [c for c in cs if c.get("async_")]
            else:                                   # one or more candidate names, "|"-separated
                m = [c for c in cs if c["cand"] in what.split("|")]
            if not m:
                print(f"{key} {rs}: no candidate for gap '{what}' ({why})")
                rows[(key, rs, f"<{what}>")] = dict(set="gap", key=key, region=rs, kernel=kern, cand=f"<{what}>",
                                                    pool=len(cs), status="no candidate", note=why)
                continue
            sel = {c["cand"]: ["gap:" + ("named" if "|" in what else what)] for c in
                   (m if what not in ("async", "nosplit_span") else m[:1])}
        else:
            extra = None
            if a.set == "h1b":
                # seeds: the H1 pick on this region, and the 8 x 8 pick as revised by S2b (the stage-1 pick of
                # plan_sweep_pick_w1_h1.csv is tagged seed:8x8pick by select as in S7)
                extra = {}
                for c_, t_ in ((h1p.get((key, "8x8")), "seed:8x8pick"), (h1p.get((key, rs)), "seed:h1pick")):
                    if c_:
                        extra[c_] = "+".join(x for x in (extra.get(c_), t_) if x)
                miss = [c_ for c_ in extra if c_ not in {c["cand"] for c in cs}]
                if miss:
                    print(f"{key} {rs}: H1 seed(s) not in the H1b pool: {', '.join(miss)}")
            sel = select(key, rs, cs, "top" if a.set in SWEEPS else a.mode, a.top, pick, extra)
        byname = {c["cand"]: c for c in cs}
        for name, tags in sel.items():
            c = byname[name]
            rk = (key, rs, name)
            old = rows.get(rk)
            if old and old.get("status") not in ("", "pending"):
                old["sel"] = "+".join(sorted(set(old["sel"].split("+")) | set(tags)))
                continue
            out = runs_root / rs / key / name
            out.mkdir(parents=True, exist_ok=True)
            cfg = out / f"{kern}_cfg.py"
            # region fields: apply_region_cfg also drops the region branch template's trailing `self.region_* = None`
            # (found in S6, region.drop_region_overrides; kernel fix S1b); the header is checked after the build
            P.write_cfg(cfg, key, run, c, logical, R)
            assert RG.region_cfg_written(cfg.read_text(), R), cfg
            if a.set in SWEEPS:
                ex = dict(stage=key.split(".")[0], count=pick[key]["count"])
                old6 = s6.get(rk)
                # reuse an S6 run only when its config sets the same final value on every field as the one S7 writes
                # (the S1b templates add a block of `self.region_* = None` defaults that the run's values follow)
                if old6 and cfg_values(Path(old6["run_dir"]) / cfg.name) == cfg_values(cfg):
                    d6 = Path(old6["run_dir"])
                    rows[rk] = dict(set=a.set, key=key, region=rs, kernel=kern, cand=name, **ex,
                                    strategy=c.get("strategy", "attn"), sel="+".join(sorted(set(tags))),
                                    source=c.get("source", ""), pool=len(cs), model_rank=c["model_rank"],
                                    model_ns=c["model_ns"], base_rank=c["base_rank"], base_ns=c["base_ns"],
                                    small_group=int(small_group(kern, c)), measured_ns=old6["measured_ns"],
                                    bad=old6["bad"], max_ulp=old6["max_ulp"], status=old6["status"],
                                    wall_s=old6["wall_s"], run_dir=str(d6), commit=commit_of(d6),
                                    reused="S6",
                                    note="S6 run reused: same config, GEMM / synchronous attention binary "
                                         "unchanged by S1b")
                    for f in out.iterdir():
                        f.unlink()
                    out.rmdir()
                    continue
            else:
                ex = {}
            rows[rk] = dict(set=a.set, **ex, key=key, region=rs, kernel=kern, cand=name, strategy=c.get("strategy", "attn"),
                            sel="+".join(sorted(set(tags) | set((old or {}).get("sel", "").split("+")) - {""})),
                            source=c.get("source", ""), pool=len(cs), model_rank=c["model_rank"],
                            model_ns=c["model_ns"], base_rank=c["base_rank"], base_ns=c["base_ns"],
                            small_group=int(small_group(kern, c)), status="pending",
                            run_dir=portable(out) if a.set in PARALLEL else str(out),
                            note=(old or {}).get("note", "") or ("" if a.set in ("pilot", "s7", "s7b", "h1b") else
                                                                  next(y for k, r, _, y in GAP if (k, r) == (key, rs))))
        n = sum(1 for k in rows if k[:2] == (key, rs))
        nr = sum(1 for k in rows if k[:2] == (key, rs) and rows[k].get("reused"))
        print(f"{key:<42} {rs:<4} pool {len(cs):>5}  rows {n}" + (f" (reused {nr})" if nr else ""))
    save(rows, a.set)


def cfg_values(path: Path) -> dict:
    """Final value of every `self.<field> = <value>` of a kernel config (last assignment wins), comments dropped."""
    out = {}
    for k, v in re.findall(r"^\s*self\.(\w+)\s*=\s*([^#\n]+)", path.read_text(), re.M):
        out[k] = v.strip()
    return out


def commit_of(d: Path) -> str:
    f = d / "kernel_repo_commit.txt"
    return f.read_text().split()[0][:7] if f.exists() else ""


# ------------------------------------------------------------------------------------------- runs
def parse_log(d: Path):
    log = (d / "run.log").read_text(errors="replace") if (d / "run.log").exists() else ""
    t = re.search(r"Execution period is (\d+) ns", log)
    bad, mu, n = 0, 0, 0
    for m in re.finditer(r"\[check\] cluster \d+: rows \d+, bad (\d+) \(nan \d+\), max_ulp (\d+)", log):
        bad += int(m.group(1)); mu = max(mu, int(m.group(2))); n += 1
    return (int(t.group(1)) if t else None), (bad if n else None), (mu if n else None), n


def status_of(t, bad, n, out, wall, timeout):
    if "build failed" in out:
        return "build failed"
    if t is None:
        return "timeout" if wall >= timeout - 5 else "run failed"
    if n == 0:
        return "no check"
    return "ok" if bad == 0 else "wrong"


def cmd_run(a):
    rows = load(a.set)
    sel = set(targets(a)) if (a.key or a.region) else None
    todo = [k for k, r in rows.items() if r["status"] == "pending" and r["set"] == a.set
            and (sel is None or k[:2] in sel)]
    if a.set in SWEEPS:
        korder = {k: i for i, k in enumerate(w1_keys())}
        todo.sort(key=lambda k: (SWEEPS[a.set].index(k[1]), korder[k[0]], int(rows[k]["model_rank"] or 0)))
    else:
        todo.sort(key=lambda k: (int(rows[k]["model_rank"] or 0) > 1, PILOT_KEYS.index(k[0]) if k[0] in PILOT_KEYS
                                 else 99, k[1], int(rows[k]["model_rank"] or 0)))
    if a.limit:
        todo = todo[:a.limit]
    env = dict(os.environ)
    env.setdefault("SHVLA_SIM_TIMEOUT", "2400")
    timeout = int(env["SHVLA_SIM_TIMEOUT"])
    arch = env.get("SHVLA_ARCH") or str(Path(env["SHVLA_ROOT"]) / "infra/kernel-runs/arch" /
                                        ("arch_h1b.py" if a.set == "h1b" else "arch_h1.py"))
    if (a.set == "h1b") != (Path(arch).name == "arch_h1b.py"):
        sys.exit(f"set {a.set} with arch {arch}: set h1b runs on arch_h1b.py only, the other sets never")
    print(f"{len(todo)} runs, timeout {timeout} s, arch {Path(arch).name}", flush=True)
    t_all = time.time()
    par = a.set in PARALLEL                         # parallel-safe: claim under the lock, merge results under it
    for i, k in enumerate(todo):
        if a.stop_if and Path(a.stop_if).exists():
            print(f"stop file {a.stop_if} exists: stopping", flush=True)
            break
        r = rows[k]
        d = rdir(r["run_dir"])
        if par:
            with locked(a.set):
                if load(a.set)[k]["status"] != "pending" or not claim(d):
                    continue
        t, bad, mu, n = parse_log(d)
        if t is not None and n:                     # finished earlier (CSV not saved): parse, do not rerun
            out, wall = (d / "run_kernel.out").read_text() if (d / "run_kernel.out").exists() else "", 0.0
        else:
            for f in ("run.log", "build.log", "run_kernel.out"):
                (d / f).unlink(missing_ok=True)
            t0 = time.time()
            p = subprocess.run([str(HERE / "run_kernel.sh"), r["kernel"], str(d / f"{r['kernel']}_cfg.py"), str(d),
                                "--arch", arch], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
            wall = time.time() - t0
            out = f"exit {p.returncode}\n{p.stdout}"
            (d / "run_kernel.out").write_text(out)
            t, bad, mu, n = parse_log(d)
        st = status_of(t, bad, n, out, wall, timeout)
        if RG.header_region_ok(d, r["kernel"], Region.parse(k[1])) is False:   # header REGION_* != R (S4c)
            st = "region mismatch"
        res = dict(measured_ns="" if t is None else t, bad="" if bad is None else bad,
                   max_ulp="" if mu is None else mu, status=st, wall_s=f"{wall:.0f}" if wall else r.get("wall_s", ""))
        if a.set in SWEEPS:
            res["commit"] = commit_of(d)
        if par:
            with locked(a.set):
                rows = load(a.set)
                r = rows[k]
                r.update(res)
                save(rows, a.set)
                (d / ".claim").unlink(missing_ok=True)
        else:
            r.update(res)
            save(rows, a.set)
        el = time.time() - t_all
        print(f"[{i + 1}/{len(todo)}] {k[1]:<4} {k[0]:<42} {k[2]:<34} {r['measured_ns'] or '-':>8} ns "
              f"(model {r['model_ns']:>8}) {r['status']:<10} {wall:4.0f} s  eta {el / (i + 1) * (len(todo) - i - 1) / 60:5.0f} min",
              flush=True)


# ------------------------------------------------------------------------------------------- analysis
def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    if len(a) < 3:
        return float("nan")
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float("nan")


NS = (1, 2, 4, 8, 12, 16, 20)


def analyse(rows):
    """Per (key, region) of the pilot set: statistics over the checked runs."""
    groups = {}
    for r in rows.values():
        if r["set"] == "pilot":
            groups.setdefault((r["key"], r["region"]), []).append(r)
    out = []
    for (key, rs), rr in groups.items():
        ok = [r for r in rr if r["status"] == "ok"]
        if not ok:
            continue
        for r in ok:
            r["_t"], r["_m"], r["_mr"], r["_br"] = (int(r["measured_ns"]), int(r["model_ns"]), int(r["model_rank"]),
                                                    int(r["base_rank"]))
        best = min(ok, key=lambda r: r["_t"])
        m1 = next((r for r in ok if r["_mr"] == 1), None)
        b1 = next((r for r in ok if r["_br"] == 1), None)
        rnd = [r for r in ok if "random" in r["sel"]]
        exh = any("exhaustive" in r["sel"] for r in rr)
        gaps = {}
        for n in NS:
            inn = [r for r in ok if r["_mr"] <= n]
            gaps[n] = (min(r["_t"] for r in inn) / best["_t"] - 1) * 100 if inn else float("nan")
        sg = [r["_t"] / r["_m"] for r in ok if r["small_group"] == "1"]
        nsg = [r["_t"] / r["_m"] for r in ok if r["small_group"] != "1"]
        kern = rr[0]["kernel"]
        out.append(dict(
            key=key, region=rs, kernel=kern, pool=int(rr[0]["pool"]), sim=len(rr), ok=len(ok),
            fail=len([r for r in rr if r["status"] not in ("ok", "pending")]), exhaustive=int(exh),
            best_cand=best["cand"], best_ns=best["_t"], best_model_rank=best["_mr"], best_base_rank=best["_br"],
            m1_cand=m1["cand"] if m1 else "", m1_gap=(m1["_t"] / best["_t"] - 1) * 100 if m1 else float("nan"),
            b1_cand=b1["cand"] if b1 else "", b1_gap=(b1["_t"] / best["_t"] - 1) * 100 if b1 else float("nan"),
            rho_all=spearman([r["_m"] for r in ok], [r["_t"] for r in ok]),
            rho_rand=spearman([r["_m"] for r in rnd], [r["_t"] for r in rnd]) if not exh else float("nan"),
            rho_top20=spearman([r["_m"] for r in ok if r["_mr"] <= 20], [r["_t"] for r in ok if r["_mr"] <= 20]),
            rho_base=spearman([r["_br"] for r in ok], [r["_t"] for r in ok]),
            **{f"gap_top{n}": gaps[n] for n in NS},
            ratio_small=statistics.median(sg) if sg else float("nan"), n_small=len(sg),
            ratio_other=statistics.median(nsg) if nsg else float("nan"), n_other=len(nsg)))
    return out


def s2_times():
    """8x8 reference: the S2 rerun time (new_ns) of each W1 pick, matched by the pick's run folder. With the S2b
    overlay (results/baseline_s2b_h1.csv, baseline_s2b.py): the revised h1_psweep W1 pick and its fixed-kernel time
    (the S2 rerun, or for a reselected key the S2b rerun of the new pick)."""
    from workload_modeling import baseline_rev as BR
    if (RES / BR.OVERLAY).exists():
        return {p["key"]: (int(p["time_ns"]), p["cand"], int(p["time_ns_stage1"])) for p in BR.picks("h1_psweep")}
    rr = {r["old_run_dir"]: r for r in csv.DictReader(open(RES / "region_regress_h1.csv", newline=""))}
    out = {}
    for r in csv.DictReader(open(RES / "plan_sweep_pick_w1_h1.csv", newline="")):
        x = rr.get(r["run_dir"])
        out[r["key"]] = (int(x["new_ns"]) if x and x["new_ns"] else None, r["cand"], int(r["time_ns"]))
    return out


def fmt(x, p=1):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else (f"{x:+.{p}f}" if isinstance(x, float)
                                                                              else str(x))


def cmd_table(a):
    rows = load()
    st = analyse(rows)
    s2 = s2_times()
    korder = {k: i for i, k in enumerate(PILOT_KEYS)}
    st.sort(key=lambda s: (korder.get(s["key"], 99), s["region"]))
    print("## Pilot per (key, region)  (times measured; model ranks over the full pool; gaps vs fastest simulated)")
    print("| key | R | pool | sim (ok/fail) | fastest (S5 rank, base rank) | S5 #1 gap % | base #1 gap % | Spearman S5 "
          "all / random / top-20 | Spearman base | top-4 / 8 / 16 / 20 gap % | meas/model small (n) / other (n) |")
    print("|" + "---|" * 11)
    for s in st:
        print(f"| {s['key']} | {s['region']} | {s['pool']} | {s['ok']}/{s['fail']}{' exh' if s['exhaustive'] else ''}"
              f" | {s['best_cand']} {s['best_ns']} ({s['best_model_rank']}, {s['best_base_rank']}) | {fmt(s['m1_gap'])}"
              f" | {fmt(s['b1_gap'])} | {s['rho_all']:.2f} / {s['rho_rand']:.2f} / {s['rho_top20']:.2f}"
              f" | {s['rho_base']:.2f} | {fmt(s['gap_top4'])} / {fmt(s['gap_top8'])} / {fmt(s['gap_top16'])} / "
              f"{fmt(s['gap_top20'])} | {s['ratio_small']:.2f} ({s['n_small']}) / {s['ratio_other']:.2f} "
              f"({s['n_other']}) |".replace("nan", "-"))
    print()
    print("## N for S7: largest full-pool S5 rank of a fastest-simulated candidate, and the worst gap at each N")
    worst = {n: max((s[f"gap_top{n}"] for s in st if not math.isnan(s[f"gap_top{n}"])), default=float("nan"))
             for n in NS}
    print("max rank of fastest:", max(s["best_model_rank"] for s in st) if st else "-")
    print("worst gap % at N:", "  ".join(f"N={n}: {worst[n]:+.1f}" for n in NS))
    for frac in (4, 8, 16, 20):
        print(f"fastest within S5 top {frac}: {sum(s['best_model_rank'] <= frac for s in st)} of {len(st)}; "
              f"within base top {frac}: {sum(s['best_base_rank'] <= frac for s in st)} of {len(st)}")
    print()
    print("## Best region time vs the S2 8x8 rerun (measured)")
    print("| key | 8x8 pick | 8x8 S2 ns | " + " | ".join(f"{r} best ns (x 8x8)" for r in PILOT_REGIONS) + " |")
    print("|" + "---|" * (3 + len(PILOT_REGIONS)))
    for key in PILOT_KEYS:
        t8, c8, _ = s2.get(key, (None, "", 0))
        cells = []
        for rs in PILOT_REGIONS:
            s = next((s for s in st if (s["key"], s["region"]) == (key, rs)), None)
            cells.append(f"{s['best_ns']} ({s['best_ns'] / t8:.2f}x)" if s and t8 else "-")
        print(f"| {key} | {c8} | {t8} | " + " | ".join(cells) + " |")
    print()
    print("## Gap set and failures")
    for r in rows.values():
        if r["set"] == "gap" or r["status"] not in ("ok", "pending"):
            print(f"{r['set']:<5} {r['key']:<42} {r['region']:<4} {r['cand']:<34} {r['status']:<12} "
                  f"{r['measured_ns'] or '-':>8} ns model {r.get('model_ns') or '-':>8} bad {r['bad'] or '-'}"
                  f"  {r['note']}")
    walls = [int(r["wall_s"]) for r in rows.values() if r.get("wall_s")]
    if walls:
        print(f"\nwall per run: n {len(walls)}, median {statistics.median(walls):.0f} s, p90 "
              f"{sorted(walls)[int(0.9 * (len(walls) - 1))]} s, max {max(walls)} s, total {sum(walls) / 3600:.2f} h")
    with open(RES / "region_pilot_summary_h1.csv", "w", newline="") as f:
        if st:
            w = csv.DictWriter(f, fieldnames=list(st[0]), lineterminator="\n")
            w.writeheader()
            for s in st:
                w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})


# ------------------------------------------------------------------------------------------- S7 picks
STAGES = ["vision", "connector", "prefix", "expert"]
PICK_FIELDS = ["key", "stage", "kernel", "count", "region", "pool", "sim", "ok", "fail", "cand", "strategy", "sel",
               "s5_rank", "model_ns", "measured_ns", "via", "s5_1_cand", "s5_1_ns", "gap_s5_1_pct", "top4_best_ns",
               "gap_top4_pct", "ref_8x8_cand", "ref_8x8_ns", "x_8x8", "run_dir", "commit", "note"]


def s7_picks(rows):
    """Per (key, region) of the S7 set: the fastest checked run (pick) and how the S5 order did."""
    s2 = s2_times()
    groups = {}
    for r in rows.values():
        groups.setdefault((r["key"], r["region"]), []).append(r)
    out = {}
    for (key, rs), rr in groups.items():
        ok = [r for r in rr if r["status"] == "ok"]
        t8, c8, _ = s2.get(key, (None, "", 0))
        e = dict(key=key, stage=rr[0]["stage"], kernel=rr[0]["kernel"], count=int(rr[0]["count"]), region=rs,
                 pool=rr[0]["pool"], sim=len(rr), ok=len(ok),
                 fail=len([r for r in rr if r["status"] not in ("ok", "pending")]), ref_8x8_cand=c8, ref_8x8_ns=t8)
        if not ok:
            e["note"] = "no passing run: " + "; ".join(f"{r['cand']} {r['status']}" for r in rr)
            out[(key, rs)] = e
            continue
        best = min(ok, key=lambda r: (int(r["measured_ns"]), int(r["model_rank"])))
        tb = int(best["measured_ns"])
        m1 = next((r for r in ok if r["model_rank"] == "1"), None)
        top4 = [int(r["measured_ns"]) for r in ok if int(r["model_rank"]) <= S7_TOP]
        rk = int(best["model_rank"])
        e.update(cand=best["cand"], strategy=best["strategy"], sel=best["sel"], s5_rank=rk,
                 model_ns=best["model_ns"], measured_ns=tb,
                 via=("row" if best["kernel"] not in ("gemm", "attn") else "s5 #1" if rk == 1 else
                      f"s5 top {S7_TOP}" if rk <= S7_TOP else "seed"),
                 s5_1_cand=m1["cand"] if m1 else "", s5_1_ns=int(m1["measured_ns"]) if m1 else "",
                 gap_s5_1_pct=round((int(m1["measured_ns"]) / tb - 1) * 100, 2) if m1 else "",
                 top4_best_ns=min(top4) if top4 else "",
                 gap_top4_pct=round((min(top4) / tb - 1) * 100, 2) if top4 else "",
                 x_8x8=round(tb / t8, 3) if t8 else "", run_dir=best["run_dir"], commit=best["commit"], note="")
        out[(key, rs)] = e
    return out


def cmd_s7table(a):
    set_ = a.set if a.set in SWEEPS else "s7"
    sfx = "" if set_ == "s7" else "_" + set_
    rows = load(set_)
    picks = s7_picks(rows)
    keys = w1_keys()
    regions = [r for r in SWEEPS[set_] if any(k[1] == r for k in picks)]
    with open(RES / f"region_pick{sfx}_h1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PICK_FIELDS, lineterminator="\n")
        w.writeheader()
        for rs in regions:
            for key in keys:
                if (key, rs) in picks:
                    w.writerow({x: picks[(key, rs)].get(x, "") for x in PICK_FIELDS})
    s2 = s2_times()
    pk = {r["key"]: r for r in csv.DictReader(open(RES / "plan_sweep_pick_w1_h1.csv", newline=""))}
    ref = {st: sum(int(pk[k]["count"]) * s2[k][0] for k in keys if k.startswith(st + ".")) for st in STAGES}
    print(f"8x8 reference (S2 rerun of the h1_psweep W1 picks, composed = sum count x ns): "
          f"{sum(ref.values()) / 1e6:.3f} ms")
    summ = []
    print("\n## Composed W1 per region (estimate = sum over keys of count x measured pick ns, D1 (a))")
    print("| region | " + " | ".join(f"{st} ms (x 8x8)" for st in STAGES) + " | W1 ms (x 8x8) | keys picked | runs ok / fail / reused |")
    print("|" + "---|" * (len(STAGES) + 4))
    for rs in regions:
        cells, tot, n_pick = [], 0, 0
        for st in STAGES:
            ks = [k for k in keys if k.startswith(st + ".")]
            v = [picks.get((k, rs), {}).get("measured_ns") for k in ks]
            done = all(x not in (None, "") for x in v)
            t = sum(int(pk[k]["count"]) * int(x) for k, x in zip(ks, v) if x not in (None, ""))
            n_pick += sum(x not in (None, "") for x in v)
            tot += t
            cells.append(f"{t / 1e6:.3f} ({t / ref[st]:.2f}x)" + ("" if done else " partial"))
            summ.append(dict(region=rs, stage=st, composed_ns=t, ref_8x8_ns=ref[st], x_8x8=round(t / ref[st], 3),
                             keys=len(ks), picked=sum(x not in (None, "") for x in v)))
        rr = [r for r in rows.values() if r["region"] == rs]
        print(f"| {rs} | " + " | ".join(cells) + f" | {tot / 1e6:.3f} ({tot / sum(ref.values()):.2f}x) | {n_pick}/{len(keys)}"
              f" | {sum(r['status'] == 'ok' for r in rr)} / {sum(r['status'] not in ('ok', 'pending') for r in rr)}"
              f" / {sum(bool(r['reused']) for r in rr)} |")
        summ.append(dict(region=rs, stage="W1", composed_ns=tot, ref_8x8_ns=sum(ref.values()),
                         x_8x8=round(tot / sum(ref.values()), 3), keys=len(keys), picked=n_pick))
    with open(RES / f"region_sweep_summary{sfx}_h1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summ)
    print("\n## Slowdown per key vs 8x8 (measured pick / S2 8x8 rerun)")
    print("| key | count | 8x8 ns | " + " | ".join(regions) + " |")
    print("|" + "---|" * (3 + len(regions)))
    for key in keys:
        cells = []
        for rs in regions:
            p = picks.get((key, rs))
            cells.append("-" if not p or not p.get("measured_ns") else
                         f"{p['x_8x8']:.2f}x" + ("" if p["via"] in ("row", "s5 #1") else f" ({p['via']}, r{p['s5_rank']})"))
        print(f"| {key} | {pk[key]['count']} | {s2[key][0]} | " + " | ".join(cells) + " |")
    print("\n## Where the fastest came from (GEMM and attention keys)")
    for rs in regions + ["all"]:
        ps = [p for (k, r), p in picks.items() if (rs == "all" or r == rs) and p.get("via") not in (None, "row")]
        if not ps:
            continue
        n = len(ps)
        n1 = sum(p["via"] == "s5 #1" for p in ps)
        n4 = sum(p["via"] in ("s5 #1", f"s5 top {S7_TOP}") for p in ps)
        g1 = [p["gap_s5_1_pct"] for p in ps if p["gap_s5_1_pct"] != ""]
        print(f"{rs:<4}: {n} keys; fastest = S5 #1 {n1}, within S5 top {S7_TOP} {n4}, from a seed only {n - n4}; "
              f"S5 #1 gap median {statistics.median(g1):.1f} %, max {max(g1):.1f} %")
        for p in ps:
            if p["via"] == "seed":
                print(f"      seed pick: {p['key']} {p['region']} {p['cand']} (S5 rank {p['s5_rank']}, {p['sel']}): "
                      f"best top-{S7_TOP} run {p['top4_best_ns']} ns is +{p['gap_top4_pct']} % slower")
    print("\n## Failures")
    for r in rows.values():
        if r["status"] not in ("ok", "pending"):
            print(f"{r['region']:<4} {r['key']:<42} {r['cand']:<34} {r['status']:<14} {r['measured_ns'] or '-':>8} ns "
                  f"bad {r['bad'] or '-'} max_ulp {r['max_ulp'] or '-'}  {r['run_dir']}")
    for p in picks.values():
        if not p.get("measured_ns"):
            print(f"NO PICK {p['region']} {p['key']}: {p.get('note', '')}")
    if any(k[1] == "4x4" for k in picks) and S6_CSV.exists():
        print("\n## 4x4 cross-check: S6 pilot runs (S5 top 20 + random, more candidates) faster than the S7 pick")
        s6 = {}
        for r in csv.DictReader(open(S6_CSV, newline="")):
            if r["set"] == "pilot" and r["region"] == "4x4" and r["status"] == "ok":
                if r["key"] not in s6 or int(r["measured_ns"]) < int(s6[r["key"]]["measured_ns"]):
                    s6[r["key"]] = r
        for key, r in s6.items():
            p = picks.get((key, "4x4"))
            if p and p.get("measured_ns"):
                d = (p["measured_ns"] / int(r["measured_ns"]) - 1) * 100
                print(f"  {key:<42} S7 pick {p['cand']} {p['measured_ns']}  S6 best {r['cand']} {r['measured_ns']} "
                      f"(S5 rank {r['model_rank']}): S7 pick {d:+.2f} %")
    walls = [int(r["wall_s"]) for r in rows.values() if r.get("wall_s") and not r.get("reused")]
    if walls:
        print(f"\nwall per S7 run (not reused): n {len(walls)}, median {statistics.median(walls):.0f} s, "
              f"max {max(walls)} s, total {sum(walls) / 3600:.2f} h")


# ------------------------------------------------------------------------------------------- H1b table
H1B_PICK_FIELDS = PICK_FIELDS + ["h1_cand", "h1_ns", "x_h1"]


def key_flop(key):
    """FLOP of one call from the key's logical shape (estimate of the D8 op-model FLOP): GEMM 2 M N K, FlatAttention
    4 h q kv d (score and output products); row kernels 0 (they run on the vector cores, no MFU)."""
    m = re.search(r"gemm_(\d+)x(\d+)x(\d+)", key)
    if m:
        M, N, K = map(int, m.groups())
        return 2 * M * N * K
    m = re.search(r"flatattention_(\d+)x(\d+)x(\d+)x(\d+)", key)
    if m:
        h, q, kv, d = map(int, m.groups())
        return 4 * h * q * kv * d
    return 0


def hbm_kernel_bytes(path):
    """{run_dir: kernel HBM bytes west + south} of an hbm_bytes table (status ok)."""
    if not path.exists():
        return {}
    return {r["run_dir"]: int(r["kernel_west"]) + int(r["kernel_south"])
            for r in csv.DictReader(open(path, newline="")) if r["status"] == "ok"}


def cmd_h1btable(a):
    """Set h1b: per (key, region) pick (fastest checked run), composed W1 per completed region (D1 (a): sum of count x
    measured pick ns, estimate) next to H1's for the same region, MFU against the region's RedMulE peak (D8; FLOP from
    the key shapes) and BWU_traffic (D9: measured kernel HBM bytes / (time x both edges' peak), hbm_bytes_h1b.csv /
    hbm_bytes_h1.csv) of the composed call. Writes region_pick_h1b.csv and region_sweep_summary_h1b.csv."""
    from workload_modeling import baseline_rev as BR
    rows = load("h1b")
    keys = w1_keys()
    pk = {r["key"]: r for r in csv.DictReader(open(RES / "plan_sweep_pick_w1_h1.csv", newline=""))}
    cnt = {k: int(pk[k]["count"]) for k in keys}
    picks = s7_picks(rows)
    h1c = h1_picks()
    s2 = s2_times()
    h1ns, h1dir = {}, {}
    for p in BR.picks("h1_psweep"):
        h1ns[(p["key"], "8x8")] = int(p["time_ns"])
        h1dir[(p["key"], "8x8")] = p.get("run_dir_fixed") or p["run_dir"]
    for f in ("region_pick_h1.csv", "region_pick_s7b_h1.csv"):
        if (RES / f).exists():
            for r in csv.DictReader(open(RES / f, newline="")):
                if r.get("measured_ns"):
                    h1ns[(r["key"], r["region"])] = int(r["measured_ns"])
                    h1dir[(r["key"], r["region"])] = r["run_dir"]
    for (k, rs), p in picks.items():
        ref = picks.get((k, "8x8"), {})
        t8 = ref.get("measured_ns")
        p.update(ref_8x8_cand=ref.get("cand", ""), ref_8x8_ns=t8 or "",
                 x_8x8=round(p["measured_ns"] / t8, 3) if p.get("measured_ns") and t8 else "",
                 h1_cand=h1c.get((k, rs), ""), h1_ns=h1ns.get((k, rs), ""),
                 x_h1=round(p["measured_ns"] / h1ns[(k, rs)], 3) if p.get("measured_ns") and (k, rs) in h1ns else "")
    regions = [r for r in H1B_REGIONS if any(k[1] == r for k in picks)]
    with open(RES / "region_pick_h1b.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=H1B_PICK_FIELDS, lineterminator="\n")
        w.writeheader()
        for rs in regions:
            for key in keys:
                if (key, rs) in picks:
                    w.writerow({x: picks[(key, rs)].get(x, "") for x in H1B_PICK_FIELDS})
    A, Pm = G.ARCH, params()
    peak_cl = 2 * A.mac_per_ns                        # FLOP per ns per cluster (RedMulE)
    edge_peak = sum(Pm.edge_bpns.values())            # bytes per ns, both edges (the chip's channels, D9)
    b1b, b1 = hbm_kernel_bytes(RES / "hbm_bytes_h1b.csv"), hbm_kernel_bytes(RES / "hbm_bytes_h1.csv")
    summ = []
    print("## Composed W1 per region, H1b vs H1 (estimate = sum over keys of count x measured pick ns, D1 (a))")
    print("| region | " + " | ".join(f"{st} ms H1b / H1" for st in STAGES) +
          " | W1 ms H1b | W1 ms H1 | H1b / H1 | x H1b 8x8 | MFU % H1b / H1 | BWU_traffic % H1b / H1 | keys | runs ok / fail |")
    print("|" + "---|" * (len(STAGES) + 9))
    w1_8 = None
    for rs in regions:
        rx, ry = map(int, rs.split("x"))
        cells, tb, th, fl, by, byh, nb, nh = [], 0, 0, 0, 0, 0, 0, 0
        for st in STAGES:
            ks = [k for k in keys if k.startswith(st + ".")]
            vb = [picks.get((k, rs), {}).get("measured_ns") for k in ks]
            vh = [h1ns.get((k, rs)) for k in ks]
            sb = sum(cnt[k] * x for k, x in zip(ks, vb) if x)
            sh = sum(cnt[k] * x for k, x in zip(ks, vh) if x)
            fs = sum(cnt[k] * key_flop(k) for k in ks)
            nbs, nhs = sum(bool(x) for x in vb), sum(bool(x) for x in vh)
            cells.append(f"{sb / 1e6:.3f}{'' if nbs == len(ks) else ' partial'} / "
                         f"{sh / 1e6:.3f}{'' if nhs == len(ks) else ' partial'}")
            mb = fs / (sb * peak_cl * rx * ry) if sb and nbs == len(ks) else None
            mh = fs / (sh * peak_cl * rx * ry) if sh and nhs == len(ks) else None
            summ.append(dict(region=rs, stage=st, composed_ns=sb, h1_composed_ns=sh if nhs == len(ks) else "",
                             x_h1=round(sb / sh, 3) if sh and nhs == len(ks) and nbs == len(ks) else "",
                             mfu_pct=round(100 * mb, 2) if mb else "", h1_mfu_pct=round(100 * mh, 2) if mh else "",
                             keys=len(ks), picked=nbs))
            tb, th, fl, nb, nh = tb + sb, th + sh, fl + fs, nb + nbs, nh + nhs
            for k in ks:
                pb = picks.get((k, rs), {})
                by += cnt[k] * b1b[pb["run_dir"]] if pb.get("run_dir") in b1b else 0
                byh += cnt[k] * b1[h1dir[(k, rs)]] if h1dir.get((k, rs)) in b1 else 0
        full_b, full_h = nb == len(keys), nh == len(keys)
        if rs == "8x8" and full_b:
            w1_8 = tb
        mfu_b = 100 * fl / (tb * peak_cl * rx * ry) if full_b else None
        mfu_h = 100 * fl / (th * peak_cl * rx * ry) if full_h else None
        bwu_b = 100 * by / (tb * edge_peak) if full_b else None
        bwu_h = 100 * byh / (th * edge_peak) if full_h else None
        rr = [r for r in rows.values() if r["region"] == rs]
        print(f"| {rs} | " + " | ".join(cells) + f" | {tb / 1e6:.3f}{'' if full_b else ' partial'} | "
              f"{th / 1e6:.3f}{'' if full_h else ' partial'} | {tb / th if th and full_b and full_h else float('nan'):.3f} | "
              f"{tb / w1_8 if w1_8 and full_b else float('nan'):.2f}x | {fmt_pct(mfu_b)} / {fmt_pct(mfu_h)} | "
              f"{fmt_pct(bwu_b)} / {fmt_pct(bwu_h)} | {nb}/{len(keys)} | "
              f"{sum(r['status'] == 'ok' for r in rr)} / {sum(r['status'] not in ('ok', 'pending') for r in rr)} |")
        summ.append(dict(region=rs, stage="W1", composed_ns=tb, h1_composed_ns=th if full_h else "",
                         x_h1=round(tb / th, 3) if th and full_b and full_h else "",
                         mfu_pct=round(mfu_b, 2) if mfu_b else "", h1_mfu_pct=round(mfu_h, 2) if mfu_h else "",
                         bwu_traffic_pct=round(bwu_b, 2) if bwu_b else "", h1_bwu_traffic_pct=round(bwu_h, 2) if bwu_h else "",
                         keys=len(keys), picked=nb))
    if summ:
        fields = ["region", "stage", "composed_ns", "h1_composed_ns", "x_h1", "mfu_pct", "h1_mfu_pct",
                  "bwu_traffic_pct", "h1_bwu_traffic_pct", "keys", "picked"]
        with open(RES / "region_sweep_summary_h1b.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            w.writerows(summ)
    print("\nMFU: FLOP from the key shapes (GEMM 2MNK, attention 4 h q kv d) / (composed time x region RedMulE peak); "
          "BWU_traffic: kernel HBM bytes of the picks / (composed time x both edges' peak). Both estimate, D8 / D9.")
    print("\n## Per key: H1b pick vs the H1 pick on the same region (measured ns; via = how the H1b pick was found)")
    print("| key | count | " + " | ".join(f"{rs} H1b / H1 (x)" for rs in regions) + " |")
    print("|" + "---|" * (2 + len(regions)))
    for key in keys:
        cells = []
        for rs in regions:
            p = picks.get((key, rs))
            cells.append("-" if not p or not p.get("measured_ns") else
                         f"{p['measured_ns']} / {p['h1_ns'] or '-'} ({p['x_h1'] or '-'})"
                         + ("" if p["via"] in ("row", "s5 #1") else f" [{p['via']}, r{p['s5_rank']}]"))
        print(f"| {key} | {cnt[key]} | " + " | ".join(cells) + " |")
    print("\n## Where the fastest came from (GEMM and attention keys)")
    for rs in regions + ["all"]:
        ps = [p for (k, r), p in picks.items() if (rs == "all" or r == rs) and p.get("via") not in (None, "row")]
        if not ps:
            continue
        g1 = [p["gap_s5_1_pct"] for p in ps if p["gap_s5_1_pct"] != ""]
        print(f"{rs:<4}: {len(ps)} keys; S5 #1 {sum(p['via'] == 's5 #1' for p in ps)}, within top {S7_TOP} "
              f"{sum(p['via'] in ('s5 #1', f's5 top {S7_TOP}') for p in ps)}, seed only "
              f"{sum(p['via'] == 'seed' for p in ps)}; S5 #1 gap median {statistics.median(g1) if g1 else float('nan'):.1f} %, "
              f"max {max(g1) if g1 else float('nan'):.1f} %")
        for p in ps:
            if p["via"] == "seed":
                print(f"      seed pick: {p['key']} {p['region']} {p['cand']} (S5 rank {p['s5_rank']}, {p['sel']})")
    print("\n## Failures")
    for r in rows.values():
        if r["status"] not in ("ok", "pending"):
            print(f"{r['region']:<4} {r['key']:<42} {r['cand']:<34} {r['status']:<14} {r['measured_ns'] or '-':>8} ns "
                  f"bad {r['bad'] or '-'}  {r['run_dir']}")
    for p in picks.values():
        if not p.get("measured_ns"):
            print(f"NO PICK {p['region']} {p['key']}: {p.get('note', '')}")
    walls = [int(r["wall_s"]) for r in rows.values() if r.get("wall_s")]
    if walls:
        print(f"\nwall per run: n {len(walls)}, median {statistics.median(walls):.0f} s, max {max(walls)} s, "
              f"total {sum(walls) / 3600:.2f} h")


def fmt_pct(v):
    return "-" if v is None else f"{v:.1f}"


# ------------------------------------------------------------------------------------------- traces
def trace_targets(rows):
    """~6 traced runs: GEMM small-group (one-cluster and one-row groups), a splitK with rho > 1, a larger-group
    contrast on the same shape, one attention with sx = 1; the S5-best checked candidate of each class."""
    ok = [r for r in rows.values() if r["status"] == "ok" and r["kernel"] in ("gemm", "attn")]

    def best(pred):
        m = [r for r in ok if pred(r)]
        return min(m, key=lambda r: int(r["model_rank"])) if m else None

    def sxy(r):
        m = re.search(r"_x(\d+)y(\d+)g(\d+)_", r["cand"])
        return tuple(map(int, m.groups())) if m else None

    def rho(r):
        sx, sy, g = sxy(r)
        return CM.reduce_factor(sx, sy, g, Region.parse(r["region"]))
    picks = [
        ("1-cluster groups, small group", best(lambda r: r["key"] == "expert.gemm_50x720x720" and r["region"] == "2x4"
                                             and r["kernel"] == "gemm" and sxy(r)[:2] == (1, 1)
                                             and r["small_group"] == "1")),
        ("1-row groups, small group", best(lambda r: r["key"] == "expert.gemm_50x720x720" and r["region"] == "4x4"
                                         and r["kernel"] == "gemm" and sxy(r)[1] == 1 and sxy(r)[0] > 1
                                         and r["small_group"] == "1")),
        ("1-cluster groups, small group, 2nd shape", best(lambda r: r["key"] == "prefix.gemm_241x2560x960"
                                                         and r["kernel"] == "gemm" and r["small_group"] == "1")),
        ("contrast: not small group, same shape", best(lambda r: r["key"] == "expert.gemm_50x720x720"
                                                      and r["region"] == "4x4" and r["kernel"] == "gemm"
                                                      and r["small_group"] == "0" and r["strategy"] != "splitK")),
        ("splitK rho > 1", best(lambda r: r["kernel"] == "gemm" and r["strategy"] == "splitK" and rho(r) > 1)),
        ("attention sx = 1", best(lambda r: r["kernel"] == "attn" and re.match(r"attn_s1x", r["cand"]))),
    ]
    return [(why, r) for why, r in picks if r]


def cmd_traces(a):
    import cost_inputs as CI
    import trace_summary as TS
    rows = load()
    tg = trace_targets(rows)
    out = json.loads(TRACE_JSON.read_text()) if TRACE_JSON.exists() else {}
    env = dict(os.environ)
    env.setdefault("SHVLA_SIM_TIMEOUT", "2400")
    arch = env.get("SHVLA_ARCH") or str(Path(env.get("SHVLA_ROOT", HERE.parents[1])) /
                                        "infra/kernel-runs/arch/arch_h1.py")
    vs, pick = w1()
    for why, r in tg:
        name = f"{r['region']}/{r['key']}/{r['cand']}"
        d = RUNS / "traces" / r["region"] / r["key"] / r["cand"]
        print(f"{why}: {name}", flush=True)
        if a.run and not (d / "perfetto.json").exists():
            d.mkdir(parents=True, exist_ok=True)
            src = Path(r["run_dir"])
            cfg = src / f"{r['kernel']}_cfg.py"
            t0 = time.time()
            p = subprocess.run([str(HERE / "run_kernel.sh"), r["kernel"], str(cfg), str(d), "--trace-only",
                                "--arch", arch], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
            (d / "run_kernel.out").write_text(f"exit {p.returncode}\n{p.stdout}")
            print(f"   traced in {time.time() - t0:.0f} s, exit {p.returncode}", flush=True)
        if not (d / "perfetto.json").exists():
            continue
        s = TS.summarize(d)
        R = Region.parse(r["region"])
        inr = [y * RG.FULL.rx + x for x, y in R.cluster_xy()]          # cluster id = y * X + x (flex_runtime get_pos)
        act = [c for c in s["active_clusters"] if c in inr]
        # the output check after the kernel can start inside the window [t0, t0 + T] on clusters that finished early:
        # busy is averaged over the region's clusters only, and HBM loads of the output / golden (Z_E, Z_G, O_E, O_G
        # read back by the check) are dropped from the DMA groups
        dma = {g: v for g, v in CI.trace(d, s["t0_us"] * 1000, s["period_ns"]).items()
               if not re.match(r"load:(Z|O)_[EG]$", g)}
        ent = dict(why=why, dir=str(d), measured_ns=int(r["measured_ns"]), traced_period_ns=s["period_ns"],
                   model_ns=int(r["model_ns"]), active_in_region=len(act),
                   active_outside_region=len([c for c in s["active_clusters"] if c not in inr]),
                   busy_mean_in_region={u: round(statistics.mean(s["busy_frac"][u][c] for c in inr), 4)
                                        for u in TS.UNITS}, dma=dma)
        if r["kernel"] == "gemm":
            c = PR_cfg(d)
            run = vs[pick[r["key"]]["vid"]][1]
            e = gemm_edges(run)
            Pm = params()
            t = CM.gemm_terms(*c, G.ARCH, Pm, R, e)
            ent["model_terms"] = {x: (round(v, 1) if isinstance(v, float) else v) for x, v in t.items()
                                  if x != "traffic"}
            Mp, Np, Kp, mt, nt, kt, sx, sy, g, st = c
            bX, bW, bZ = mt * CM.burst_bytes(2 * kt, Pm), kt * CM.burst_bytes(2 * nt, Pm), mt * CM.burst_bytes(2 * nt, Pm)
            storers = sx * sy * (1 if st == "splitK" else g)
            ent["model_dma_ns"] = {"load:X": round(CM.load_ns(bX, g * sy, e[0], Pm, R), 1),
                                   "load:W": round(CM.load_ns(bW, g * sx, e[1], Pm, R), 1),
                                   "store:Z_E (last)": round(CM.load_ns(bZ, storers, e[2], Pm, R), 1),
                                   "red": round(t["t_red"], 1)}
            ent["rho"] = CM.reduce_factor(sx, sy, g, R)
            # per-K-step residual: measured time minus every model term except the fitted c_k, per K step (estimate;
            # the fitted c_k is gemm_kstep)
            ent["kstep_residual_ns"] = round((int(r["measured_ns"]) - t["t_pipe0"] - Pm.gemm_call
                                              - Pm.gemm_mnstep * t["n_mnstep"] - Pm.gemm_mnstep_red * t["n_mnstep_red"])
                                             / t["n_kstep"], 1)
            ent["fitted_c_k_ns"] = Pm.gemm_kstep
            ent["redmule_busy_ns_vs_calls"] = [round(ent["busy_mean_in_region"]["redmule"] * s["period_ns"]),
                                               round(t["n_kstep"] * t["t_call"])]
        out[name] = ent
    TRACE_JSON.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"wrote {TRACE_JSON.relative_to(HERE)} ({len(out)} traces)")


def PR_cfg(d: Path):
    t = (d / "kernel_cfg.py").read_text()
    c = {k: v.strip() for k, v in re.findall(r"^\s*self\.(\w+)\s*=\s*([^#\n]+)", t, re.M)}
    st = "splitK" if c["summa_group_splitk"] == "1" else "splitN" if c["summa_group_splitn"] == "1" else "Nosplit"
    return (int(c["m_size"]), int(c["n_size"]), int(c["k_size"]), int(c["m_tile"]), int(c["n_tile"]),
            int(c["k_tile"]), int(c["summa_scale_x"]), int(c["summa_scale_y"]), int(c["summa_group_number"]), st)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["pools", "gen", "run", "table", "traces", "s7table", "h1btable"])
    ap.add_argument("--set", choices=["pilot", "gap", "s7", "s7b", "h1b"], default="pilot")
    ap.add_argument("--mode", choices=["pilot", "top"], default="pilot")
    ap.add_argument("--top", type=int, default=4, help="--mode top: the S5 top N per (key, region)")
    ap.add_argument("--key", action="append")
    ap.add_argument("--region", action="append")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--stop-if", help="run: stop before the next claim once this file exists")
    ap.add_argument("--run", action="store_true", help="traces: run the traced simulations (else parse only)")
    a = ap.parse_args()
    if a.cmd == "h1btable":
        a.set = "h1b"
    if (a.set == "h1b") != (RG.HW == "h1b") and a.cmd not in ("table", "traces"):
        sys.exit(f"set {a.set} needs SHVLA_HW={'h1b' if a.set == 'h1b' else 'h1 (or unset)'}, got {RG.HW}")
    {"pools": cmd_pools, "gen": cmd_gen, "run": cmd_run, "table": cmd_table, "traces": cmd_traces,
     "s7table": cmd_s7table, "h1btable": cmd_h1btable}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
