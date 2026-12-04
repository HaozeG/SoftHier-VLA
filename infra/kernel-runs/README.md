# kernel-runs

Stage-1 hand-written kernel runs on H1 (`arch/arch_h1.py`), following the measurement protocol of
[`docs/designs/stage1-spec.md`](../../docs/designs/stage1-spec.md) §4.3. Each run builds the kernel from
the kernel source (`KREPO`, default the submodule `third_party/softhier-kernels`, see below) and runs it once on
the patched GVSoC tree (`infra/softhier/require_sim.sh`: stamp check, tree lock, `MALLOC_PERTURB_`), one run at
a time. Run folders live under `~/.cache/softhier-vla/stage1-h1/` (outside git); this folder keeps the
drivers and the results tables.

## Reproduce the stage-1 numbers

One path from a fresh clone to the 51 kernel times in `constants.yaml` (`h1_kernels`), which the operator-graph
pages use. Host: Linux x86_64, prerequisites as in [`infra/softhier/README.md`](../softhier/README.md) (apt
packages, gcc/g++ >= 11.2, cmake >= 3.18.1, [`uv`](https://docs.astral.sh/uv/)); about 6 GB disk, 19 GB RAM.

```bash
git clone https://github.com/HaozeG/SoftHier-VLA.git && cd SoftHier-VLA
git submodule update --init third_party/softhier-kernels  # kernel source (below); not --recursive: third_party/gvsoc
                                                          # is set up by setup.sh, the wiki submodule uses an SSH URL
source infra/env.sh                    # SHVLA_DATA (default ~/.cache/softhier-vla), SOFTHIER_HOME; `bash infra/env.sh --show`
bash infra/softhier/setup.sh           # once, ~30 min: clones upstream GVSoC soft_hier_release d806a84 into
                                       # $SHVLA_DATA/gvsoc, applies infra/softhier/gvsoc-patches/ (0001-0013),
                                       # builds SystemC, DRAMSys and the RISC-V toolchain; uv venv in infra/softhier/.venv
bash infra/softhier/build_arch.sh infra/kernel-runs/arch/arch_h1.py   # simulator for H1, ~2 min; writes the stamp
python3 infra/kernel-runs/reproduce.py run --max-ns 5000   # spot check, a few minutes
python3 infra/kernel-runs/reproduce.py run                 # all 51 runs, serial; exits 1 unless all are identical
```

*   Reproduced 2026-11-24: 51/51 identical (ns, output checks passed), kernel submodule at `de53537`, GVSoC tree
    `977e08c` (patches 0001-0013; the recorded values were taken on `058a39b`, patches 0001-0012). The simulator tree
    was one already prepared by `setup.sh` on the owner's host, not a fresh install.
*   `reproduce.py` re-runs the recorded settings committed in `configs/h1/` (`recorded.csv`: run name, kernel,
    recorded ns, kernel build, `constants.yaml` keys) and compares the simulated time exactly; the simulation is
    deterministic. Run folders: `$SHVLA_DATA/stage1-h1/repro/<name>/`. `list` shows the runs; `--only`,
    `--kernel`, `--max-ns` select some.
*   Every run refuses a simulator whose stamp does not match the patch series and `arch_h1.py`
    (`infra/softhier/require_sim.sh`). Building for another arch (for example `run_kernel_tests.sh`, which builds
    `arch.py`) invalidates it; run `build_arch.sh` for `arch_h1.py` again.
*   Each git worktree needs its own venv: `(cd infra/softhier && uv sync)`. The simulator tree in `$SHVLA_DATA/gvsoc`
    is shared by all worktrees, under a lock.
*   Owner-only tools: the sweeps and `final_runs.py` read earlier run folders under the owner's `$SHVLA_DATA`;
    `reproduce.py export` regenerates `configs/h1/` from them after a pick changes.

## Kernel source

The hand-written kernels (SummaGEMM, FlatAttention, RMSNorm, LayerNorm, Activation, Eltwise) are in
`implementation/` of the GVSoC fork [`HaozeG/gvsoc`](https://github.com/HaozeG/gvsoc/tree/region-mapping/implementation),
branch `region-mapping`. This repo pins it as the submodule `third_party/softhier-kernels`, currently at
`523257d`: branch `upstream-deployment-plan` (`3a24d2c`, the stage-1 kernels: frozen build `aa57690`, the optional
`GEMM_CHECK_ABS_TOL` check, pipelined Eltwise, per-tensor HBM placement, upstream's reshaped GEMM storage and the
upstream RoPE kernel) plus the region fixes F40 to F53 (`REGION.md` in the kernel repo), on which the revised 8 x 8
baseline and every region run (H1 and H1b) ran. The H1b FlatAttention `fa5` fix (F54) is on branch
`fix/attn-fa5-sync` and is not pinned.

```bash
git submodule update --init third_party/softhier-kernels   # shallow; its own submodules are not needed
# to use newer kernels: commit them on region-mapping, push, then
git submodule update --remote third_party/softhier-kernels && git add third_party/softhier-kernels
```

Only `implementation/` is used, against the patched simulator tree (`$SOFTHIER_HOME`); the fork's own simulator
code is not built. Builds write generated headers and `preload.elf` into the submodule's tree (ignored as dirty).
Set `KREPO` to use another checkout. The arch file comes from this folder (`arch/arch_h1.py`), not the kernel
repo.

| File | What it does |
| --- | --- |
| `run_kernel.sh <kernel> <cfg.py> <out> [--trace] [--hbm]` | one build and run; out folder gets the config, arch, `sim_stamp.json`, headers, logs, optional Perfetto trace |
| `gemm_sweep.py plan\|run\|pick` | SummaGEMM tile, scale and split sweep per W1 / W1-b shape, ranked by the shared model `workload_modeling.kernel_model` (parameters from `constants.yaml` arch.h1) -> `results/gemm_sweep_h1.csv` |
| `gemm_smallm_sweep.py plan\|run\|pick` | M = 50 expert GEMMs: groups 1 or 2 clusters tall, splitN or splitK (structural 0.02 check) -> `results/gemm_smallm_h1.csv` |
| `row_kernels.py plan\|run\|summary` | Eltwise, Activation, LayerNorm, RMSNorm: one run per shape -> `results/row_kernels_h1.csv` |
| `attn_sweep.py plan\|run\|pick` | FlatAttention group, block and mode sweep (padded, unmasked), plus upstream `attn_auto.py` `opt()`'s setting per shape -> `results/attn_sweep_h1.csv` |
| `attn_debug.py [case ...]` | FlatAttention correctness bisection (one kernel feature per case); debug only |
| `gemm_transpose.py plan\|run\|pick [--shape MxNxK]` | transposed GEMM (Z^T = W^T X^T run as N x M x K) with gemm_sweep's candidates -> `results/gemm_transpose_h1.csv`; run for the shapes whose stage-1 pick loses RedMulE block fill |
| `gemm_upstream.py plan\|run\|pick [--shape MxNxK]` | upstream's own settings: soft_hier_je `gemm_auto.py` `opt()` ported rule for rule (splitK and splitN, padded where it asserts), on every GEMM shape -> `results/gemm_upstream_h1.csv` |
| `eltwise_pipeline.py [NAME ...]` | the 17 Eltwise configs with `pipeline = 1` (pipelined row schedule) -> `results/eltwise_pipeline_h1.csv` |
| `wrong_runs.py` | every run whose output check failed, with the splitK correctness rule tested against all splitK runs -> `docs/analysis/wrong-output-runs-h1.md` |
| `final_runs.py [--plan]` | the W1 preset: per GEMM shape and row kernel the fastest checked run over every result set (sweeps, upstream settings, transposed GEMM, pipelined Eltwise), re-run once -> `results/final_h1.csv` (stage-1 picks frozen in `results/final_h1_stage1.csv`) |
| `trace_picks.py` | Perfetto traces of the picked settings -> `results/traces_h1.csv` |
| `reproduce.py list\|run\|export` | re-runs the 51 recorded settings (`configs/h1/`) and compares with the recorded times; `export` (owner) refreshes `configs/h1/` |
| `trace_summary.py` | per-cluster RedMulE / iDMA / Spatz busy fractions in the kernel window of each trace -> `results/trace_summary_h1.json` (read by the kernel mapping page) |
| `serve_traces.py [--port 9001]` | serves `infra/workload-modeling/build/kernel-explorer.html` with the traces and run folders on 127.0.0.1, so the page can open traces in Perfetto |
| `to_constants.py [--print]` | writes the generated sections of `infra/workload-modeling/constants.yaml`: `h1_kernels`, the plan groups (`h1_plan`, `h1_plan_w1b`, `h1_psweep`, `h1_psweep_w1b`; with the S2b revision of `baseline_s2b_h1.csv` applied) and the region plans `h1_region` (per region and W1 run key the pick of `region_pick_h1.csv` and, for the S7b regions, `region_pick_s7b_h1.csv`, `ref_8x8` = the revised h1_psweep W1 picks on the region kernels (S2 / S2b reruns), `composed.<R>.<stage \| W1>` sums) and `h1b_region` (hardware variant H1b, arch `h1b`, from `region_pick_h1b.csv`; never mixed with `h1_region`); source names the CSV and its commit, so commit the CSVs first. Runs made on another host (run_dir `$SHVLA_DATA/...`) need their `sim_stamp.json` copied home |
| `hbm_channel_count.py` | requests per HBM channel from an `hbm_ctrl` trace |
| `hbm_bytes.py [--force] [--only TEXT]` | kernel HBM bytes per edge of every run folder in the results CSVs, from `run.log`'s DRAMSys counters (Total Time in ns, or us / ms as SystemC prints long runs) minus the preload (`preload.h`) and the output-check reads; resumable (skips folders whose `run.log` is unchanged) -> `results/hbm_bytes_h1.csv` (read by the kernel mapping page: BWU, re-read, edge floor) |
| `region_regress.py list\|run\|table` | S2 (stage1-submesh-mapping.md): every distinct pick of h1_psweep W1 / W1-b and h1_plan re-run unchanged (default region) on the region kernel branch (`KREPO`), delta per pick attributed (identical, R-C5b, placement) -> `results/region_regress_h1.csv`; run folders `$SHVLA_DATA/stage1-h1/region-s2/` |
| `baseline_s2b.py list\|run\|table` | S2b: the stage-1 plan picks revised for the SummaGEMM splitK race fix (R-C5b, kernel `c4f8bcc`): splitK keys reselected among their stage-1 candidates (every candidate at or below the pick's fixed-kernel time rerun on the region kernels, default region; identical configs reuse S2), every pick's fixed-kernel time where there is one -> `results/region_s2b_h1.csv` (reruns) and `results/baseline_s2b_h1.csv` (per plan group and run key: stage-1 and revised pick and time), the overlay that `to_constants.py`, the explorer and the region plan apply to the unchanged stage-1 pick files; run folders `$SHVLA_DATA/stage1-h1/region-s2b/` |
| `region_smoke.py gen\|run\|table [--wave A\|B] [--region RxR]` | S3: each kernel type (GEMM Nosplit / splitN / splitK, FlatAttention, RMSNorm, LayerNorm, Activation, Eltwise default and pipelined, RoPE) on every region of the set, one W1 shape each, setting from the S4 generators on the region (GEMM filters C4-C6 off), one run with the output check -> `results/region_smoke_h1.csv`; run folders `$SHVLA_DATA/stage1-h1/region-s3/<R>/<type>/` |
| `region_sweep.py pools\|gen\|run\|table\|traces\|s7table [--set pilot\|gap\|s7] [--region RxR]...` | S6 / S7: per W1 run key and region, the legal candidate pool on R (S4 generators, h1_psweep padding and HBM layout), ranked by the S5 cost model; `--set pilot` (S6: whole pool or S5 top 20 + random 40) -> `results/region_pilot_h1.csv`, `region_pilot_summary_h1.csv`, `region_pilot_traces_h1.json`; `--set s7` (S7: S5 top 4 + seeds, row kernels at default parameters, Eltwise default and pipelined) -> `results/region_sweep_h1.csv` (every run), and `s7table` -> `results/region_pick_h1.csv` (per key x region the fastest checked run, its S5 rank, gap of the S5 first choice, 8 x 8 reference) and `region_sweep_summary_h1.csv` (composed per region and stage); run folders `$SHVLA_DATA/stage1-h1/region-s6/` and `region-s7/`. Read by `to_constants.py` (`h1_region`) and the explorer / [region-mapping-h1.md](../../docs/analysis/region-mapping-h1.md) |

Cluster regions (design `docs/designs/stage1-submesh-mapping.md`, step S4): the candidate generators of
`gemm_sweep.py`, `gemm_smallm_sweep.py`, `gemm_upstream.opt`, `plan_sweep.py` (`square_all`, `gemm_cands`,
`attn_space`, `attn_cands`, `row_default_cands`) and `upstream_rules.attn_opt` take a region
`workload_modeling.region.Region(x0, y0, rx, ry)`, default `FULL` (the chip mesh from `constants.yaml`), where they
give the candidates of before (`tests/test_region.py`). The GEMM legality filters (C4, C5, C6) and their on/off
switches are in `workload_modeling/region.py`; the region fields of a kernel config come from
`region.region_cfg_fields` only (nothing at `FULL`).

Recorded values come from `final_h1.csv` (GEMM, row kernels) and `attn_sweep_h1.csv` (FlatAttention), on one
simulator stamp (patches 0001-0012) and the frozen kernel build (worktree diff kept as
`~/.cache/softhier-vla/stage1-h1/kernel_build.diff`, hash in each row). The nine M = 50 expert GEMM picks from
`gemm_smallm_sweep.py` are recorded on kernel commit `de53537` (build column `de53537`): the frozen build plus
an optional absolute-tolerance GEMM check, the same binary for configs that do not set it (re-run of a
frozen-build pick: 32,353 ns, unchanged); the splitK picks set it. Sweep candidates may span builds (spec §4.3
item 11).

## FA32: FlatAttention paper point and mesh scale on the unpatched simulator (summary only)

Study of 2026-12-03 (LOG.md rows "FA32 + patch hunt"), run on the second simulation host; the simulator trees, run
folders and logs stay there (not in git). `results/fa32_summary.csv` keeps one row per run: MHA prefill
S = 1024, d = 64, FlatAttention async with an 8 x 8 group.

- `set = scale`: upstream `soft_hier_je@4610405` without any local patch. `path = make` is upstream's attention
  make flow with preload data and its own check. `path = flow` is upstream's LLM flow exactly as the paper's
  `prefill_mha.sh` runs it (mapping by `attn_auto.opt()`, no preload data, so no check; `flatten_numer 0`, which
  sets the RedMulE compute type and the collectives to "NONE"). `fp16_big_arch` is the paper's 32 x 32 mesh
  (16 groups of 8 x 8, 965 MHz).
- `set = patch`: release-tree bisection of our patch series on a 4-head benchmark with our kernel (`3a24d2c`).
  `safe` = base + the wall-time and numerics patches 0001 0002 0004 0007 0008 0011 0012 0013. Patch 0010 (instruction
  memory `width_log2` default, so instruction fetch is bandwidth-limited; upstream keeps unlimited fetch) is the only
  one that changes ns: +30.4 % on arch_8x8 (RedMulE 32 x 16), +48.9 % on arch_h1.
- Labels: `ns` is *measured* (each run's kernel timer, "Execution period", checked against the logs on 2026-12-04).
  `util_pct` = 4 S^2 d heads / (ns x clock x RedMulE peak per cycle) is *estimate* (65,536 FLOP/cycle at 1 GHz for
  arch_8x8, 131,072 for arch_h1, 1,048,576 at 0.965 GHz for fp16_big_arch). `check` is the run's own output check.
- Readings (*inference*): the paper flow reaches its 82.8 % at 64 heads per group (`Af`). At 4 heads per group the
  32 x 32 mesh costs +3.0 % cycles against one 8 x 8 group (`B1` vs `A1f`). Paper flow vs make path (-6.5 %) comes
  only from the RedMulE "NONE" compute type (`A1r`, `A1c`). Unpatched vs our full series is patch 0010 alone
  (`h64_ours_p13_minus0010` = je `A` within 0.08 %). H1b (`H1B_README.md`) drops patch 0010 for this reason.
