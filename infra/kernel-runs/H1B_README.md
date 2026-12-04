# H1b: hardware-variant rerun (smoke, calibrated cost-model refit, region sweep, held-out evaluation)

Step H1b of stage 1, run 2026-12-03/04 on the remote simulation server (6 parallel slots, shared machine under heavy
load from another user). Times are measured (GVSoC); model numbers, composed W1, MFU and BWU are estimate.

## Hardware H1b (owner decision 2026-12-03)
- H1 (`arch/arch_h1.py`) with two changes, `arch/arch_h1b.py`:
  1. 8 Spatz units per cluster: `num_core_per_cluster` 5 -> 9, `spatz_attaced_core_list` [0..7]; each Spatz unchanged,
     the DM core stays the last core (core 8).
  2. Simulator: the H1 base plus the patch series **without patch 0010** (instruction memory `width_log2` stays -1,
     infinite fetch as upstream je); slot trees = 60bd4a7 + revert of ec095e0 (tree 6b82d29, = fa32 `loo-0010`).
- Everything else as H1 (8x8, TCDM 384 KiB / 128 banks, RedMulE 32x32, HBM [8,0,0,8], NoC 1024 bit, 1 GHz).
- Stamp: `infra/softhier/stamp.py` uses `gvsoc-patches/expected.<arch stem>` when it exists (`expected.arch_h1b`).
  Checked both ways: arch_h1.py on an H1b tree fails, arch_h1b.py on an H1 tree fails. Six slot trees built, identical
  ns on two probes (GEMM 1024x768x768 Nosplit 19514 ns, H1 20479; expert attention s8x1 6515 ns, H1 12041).
- Generated header: `ARCH_SPATZ_ATTACED_CORES 8`, `ARCH_CLUSTER_STACK_OFFSET 13` (8 KiB stack per core, H1 16 KiB).
- Kernel repo unchanged (region-mapping 523257d). New legality on h1b (`SHVLA_HW=h1b`, workload_modeling/region.py):
  row-split kernels (activation, RoPE, eltwise RoPE slice) need N % 8 == 0; FlatAttention row tile Br/sy % 8; LayerNorm
  block = 8 rows; FlatAttention score tile (Br/sy) x (Bc/sx) > 4096 (see "Wrong runs").
- Vision attention reference (s8x4 async 1024x1024, 8x8): H1 74,252 ns; H1 without 0010 55,055 (-25.9 %); H1b 45,153
  (-39.2 %): about two thirds of the gain is the instruction fetch, one third the Spatz count.

## Runs
| set | runs | ok | file |
|---|---|---|---|
| smoke 8x8 (every W1 kernel class) + 4x4 | 53 + 12 | 65 | results/runs_h1b.csv (set smoke88, smoke44) |
| fit set (the H1 training runs of cost_fit, rerun unchanged) | 609 | 609 | results/runs_h1b.csv (set fit) |
| traces (14 GEMM, 5 FlatAttention, configs of H1 traced runs) | 19 | 19 | results/trace_summary_h1b.json, trace_dma_h1b.json |
| region sweep 8x8, 8x4, 4x8, 4x4, 2x2, then 8x2 (owner addition 2026-12-04; S5 top 4 + seeds per key) | 1032 | 1032 | results/region_sweep_h1b.csv, region_pick_h1b.csv |
| held-out pilot (S6 pilot settings, 4x4 and 2x4) | 652 | 624 (28 wrong) | results/runs_h1b_pilot.csv |
| region sweep wave 2: 4x2, 2x4, 8x1, 1x8, 4x1 (owner request 2026-12-04; same method) | 890 | 890 | results/region_sweep_h1b.csv, region_pick_h1b.csv |
No region was dropped; 8x2 ran last on 4 slots (08:06-09:05). Wall: fit 11.5 slot-h, sweep 14.8 slot-h (median 37 s
per run), pilot ~10 slot-h.
Wave 2 (2026-12-04 afternoon, 6 slots chained 4x2 -> 2x4 -> 8x1 -> 1x8 -> 4x1 by `sweep_w2_slot.sh`, one stop file
per region): 12.6 slot-h, ~2.1 h wall (measured); per region 2.4-2.8 slot-h; one smoke run per region (expert attention
on each, a prefix GEMM on 1x8) passed first. 0 wrong: 78 of the 90 attention runs have sx = 1 or sy = 1, all with tiles
above 4096 (rule on), and all pass; consistent with the tile, not the 1-wide axis, being the trigger.

## Composed W1 per region, H1b vs H1 (estimate, D1 (a): sum over the 52 W1 keys of count x measured pick ns;
all 52 keys picked in every region, 0 failed sweep runs)
| region | W1 ms H1b | W1 ms H1 | H1b / H1 | MFU % H1b / H1 (D8) | BWU_traffic % H1b / H1 (D9) |
|---|---|---|---|---|---|
| 8x8 | 27.607 | 33.113 | 0.834 | 23.01 / 19.18 | 28.58 / 23.87 |
| 8x4 | 36.852 | 45.082 | 0.817 | 34.47 / 28.18 | 23.92 / 19.83 |
| 4x8 | 36.750 | 45.040 | 0.816 | 34.57 / 28.2 | 24.7 / 20.14 |
| 4x4 | 53.057 | 67.189 | 0.790 | 47.88 / 37.81 | 16.64 / 13.33 |
| 2x2 | 175.287 | 220.806 | 0.794 | 57.97 / 46.02 | 8.7 / 6.84 |
| 8x2 | 61.432 | 76.035 | 0.808 | 41.4 / 33.4 | 20.4 / 16.6 |
| 4x2 | 95.526 | 120.911 | 0.790 | 53.19 / 42.02 | 12.83 / 10.01 |
| 2x4 | 94.337 | 117.144 | 0.805 | 53.86 / 43.37 | 12.78 / 10.14 |
| 8x1 | 108.598 | 134.060 | 0.810 | 46.79 / 37.9 | 14.01 / 11.36 |
| 1x8 | 109.791 | 132.737 | 0.827 | 46.28 / 38.28 | 15.17 / 12.87 |
| 4x1 | 181.512 | 230.466 | 0.788 | 55.99 / 44.09 | 8.29 / 6.56 |

Per stage and per key: results/region_sweep_summary_h1b.csv, region_pick_h1b.csv (H1 pick, H1 time, ratio). Largest
gains are the Spatz-bound kernels: FlatAttention 0.59-0.66 x, LayerNorm 0.35-0.69 x, eltwise 0.44-0.97 x; GEMMs
0.92-0.98 x (instruction fetch only). HBM bytes per run folder: results/hbm_bytes_h1b.csv.

## Cost model refit (workload_modeling/cost_fit_h1b.py -> results/cost_params_h1b.json; estimate)
Owner decision (2): calibrate measured terms from H1b traces, least squares only for the overhead constants. The
calibrated variant is the one the sweep ranked with (`SHVLA_HW=h1b` makes cost_model.params() / kernel_model.arch() read
it); the JSON also holds the all-fitted variant and H1's values.

| parameter | H1 | H1b all-fitted | H1b calibrated | how (calibrated) |
|---|---|---|---|---|
| DRAM burst (B) | 64 | 64 | 64 | kept from H1 |
| dma_lat (ns) | 87.5 | 87.5 | 70.5 | trace |
| bcast_lat (ns) | 10 | 10 | 10 | trace |
| red_lat (ns) | 16 | 16 | 16 | trace |
| RedMulE call overhead (cycles) | 160 | 160 | 160 | trace (14 GEMM traces: 146-160) |
| spatz_elem sigma (ns per score element) | 0.167 | 0.100 | 0.0897 | trace (5 attention traces: 0.080-0.148, median) |
| c_0 gemm_call | 510 | 101 | 113 | fit |
| c_k gemm_kstep | 538 | 393 | 415 | fit |
| c_mn gemm_mnstep | 820 | 556 | 572 | fit |
| c_mn,red gemm_mnstep_red | 359 | 4.1 | 7.8 | fit |
| c_a attn_call | 2334 | 386 | 502 | fit |
| c_it attn_iter | 3672 | 1334 | 1412 | fit |
| c_row attn_row | 0 | 0 | 0 | fit |

Latencies: H1's value (all H1 GEMM traces) plus the H1b - H1 difference of the same estimator over the 14 traced runs
present in both (28 loads, 14 multicasts, 7 reductions). Direct H1b-only values: dma 77.25, bcast 8, red 16 (H1 on the
same runs: 94.25, 8, 16). Direct and paired agree for multicast and reduction; for dma the paired value (70.5) is used,
because the small trace set biases the direct median (on the same runs H1 gives 94.25 against 87.5 on all traces). This
deviates from a purely H1b-derived value; both are in the JSON (meta.calibration).

Fit quality on the same runs (409 GEMM sweep runs in 21 shape groups, 42 attention runs in 4, 158 region runs):
| metric | H1 (H1 times) | H1 params on H1b | H1b all-fitted | H1b calibrated |
|---|---|---|---|---|
| GEMM Spearman (mean over shapes) | 0.945 | 0.945 | 0.946 | 0.945 |
| GEMM model #1 within 6 % of best | 18/21 | 18/21 | 18/21 | 18/21 |
| GEMM mean abs error | 7.5 % | 13.2 % | 7.9 % | 8.0 % |
| attention Spearman | 0.901 | 0.966 | 0.938 | 0.936 |
| attention mean abs error | 8.6 % | 60.2 % | 6.0 % | 6.2 % |
| region GEMM / small-group / attention MAE | 5.4 / 12.4 / 10.2 % | 16.4 / 23.3 / 64.5 % | 5.8 / 11.6 / 6.3 % | 5.9 / 12.0 / 5.6 % |
| row kernels MAE (6 types) | 0.4-4.9 % | 28-169 % | 1.3-3.8 % | 1.3-3.8 % |

## Held-out evaluation (owner decisions (1) and (4); infra/kernel-runs/h1b_eval.py)
Files: results/h1b_eval_groups.csv (per group and model), results/h1b_eval_summary.csv. Models: calibrated, allfit, h1
(H1 parameters unchanged on H1b, transfer baseline). Data: `pilot` = the 624 ok pilot reruns (12 key x region groups;
S6 pilot settings: S5 top 20 + random sample + seeds per key, every setting for small pools; not exhaustive for the
large GEMM pools); `loso_gemm` / `loso_attn` = leave one shape out on the 8x8 fit runs (constants refitted without the
shape; h1 not refitted). Regret = (t(model pick) - t(fastest measured)) / t(fastest); top-N = best of the model's top N;
W1-weighted = sum count x (t(pick) - t(best)) / sum count x t(best) (pilot, count = W1 calls); pairwise accuracy over
pairs whose measured times differ by >= 7 %, ties (< 7 %, M1 placement noise) excluded and counted.

| data | region | class | model | groups | S5 #1 regret % mean / median / max | best-of-top-N regret %, N=1..8 | top-1 hit % | within 5 % | W1-weighted regret % | pairwise acc % (pairs, ties) |
|---|---|---|---|---|---|---|---|---|---|---|
| loso_attn | 8x8 | attn | calibrated | 4 | 0.0 / 0.0 / 0.0 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 100.0 | 100.0 | - | 96.0 (177, 23) |
| loso_attn | 8x8 | attn | allfit | 4 | 0.0 / 0.0 / 0.0 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 100.0 | 100.0 | - | 96.0 (177, 23) |
| loso_attn | 8x8 | attn | h1 | 4 | 0.0 / 0.0 / 0.0 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 100.0 | 100.0 | - | 98.9 (177, 23) |
| loso_gemm | 8x8 | gemm | calibrated | 21 | 2.5 / 0.0 / 22.9 | 2.5, 2.2, 1.4, 0.4, 0.3, 0.2, 0.2, 0.2 | 71.4 | 85.7 | - | 94.6 (2392, 307) |
| loso_gemm | 8x8 | gemm | allfit | 21 | 2.5 / 0.0 / 22.9 | 2.5, 2.2, 1.4, 0.4, 0.3, 0.2, 0.2, 0.2 | 71.4 | 85.7 | - | 94.8 (2392, 307) |
| loso_gemm | 8x8 | gemm | h1 | 21 | 2.5 / 0.0 / 22.9 | 2.5, 2.2, 1.1, 0.4, 0.2, 0.2, 0.2, 0.2 | 71.4 | 85.7 | - | 95.1 (2392, 307) |
| pilot | 2x4 | attn | calibrated | 2 | 0.8 / 0.8 / 1.6 | 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 50.0 | 100.0 | 0.6 | 95.6 (923, 95) |
| pilot | 2x4 | attn | allfit | 2 | 0.8 / 0.8 / 1.6 | 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 50.0 | 100.0 | 0.6 | 95.5 (923, 95) |
| pilot | 2x4 | attn | h1 | 2 | 0.8 / 0.8 / 1.6 | 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 50.0 | 100.0 | 0.6 | 95.0 (923, 95) |
| pilot | 2x4 | gemm | calibrated | 4 | 6.5 / 4.9 / 16.5 | 6.5, 1.4, 1.0, 0.3, 0.3, 0.3, 0.3, 0.3 | 50.0 | 50.0 | 1.6 | 97.0 (6948, 494) |
| pilot | 2x4 | gemm | allfit | 4 | 6.5 / 4.9 / 16.5 | 6.5, 1.4, 1.0, 0.3, 0.3, 0.3, 0.3, 0.0 | 50.0 | 50.0 | 1.6 | 97.1 (6948, 494) |
| pilot | 2x4 | gemm | h1 | 4 | 6.5 / 4.9 / 16.5 | 6.5, 1.4, 1.0, 0.3, 0.3, 0.3, 0.3, 0.3 | 50.0 | 50.0 | 1.6 | 97.2 (6948, 494) |
| pilot | 4x4 | attn | calibrated | 2 | 0.0 / 0.0 / 0.0 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 100.0 | 100.0 | 0.0 | 96.8 (1759, 187) |
| pilot | 4x4 | attn | allfit | 2 | 0.0 / 0.0 / 0.0 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 100.0 | 100.0 | 0.0 | 96.5 (1759, 187) |
| pilot | 4x4 | attn | h1 | 2 | 0.0 / 0.0 / 0.0 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 100.0 | 100.0 | 0.0 | 96.6 (1759, 187) |
| pilot | 4x4 | gemm | calibrated | 4 | 2.5 / 0.2 / 9.6 | 2.5, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 50.0 | 75.0 | 0.1 | 97.7 (7256, 581) |
| pilot | 4x4 | gemm | allfit | 4 | 2.5 / 0.2 / 9.6 | 2.5, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 50.0 | 75.0 | 0.1 | 97.8 (7256, 581) |
| pilot | 4x4 | gemm | h1 | 4 | 2.5 / 0.2 / 9.6 | 2.5, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 50.0 | 75.0 | 0.1 | 97.8 (7256, 581) |
| loso_attn | all | attn | calibrated | 4 | 0.0 / 0.0 / 0.0 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 100.0 | 100.0 | - | 96.0 (177, 23) |
| loso_attn | all | attn | allfit | 4 | 0.0 / 0.0 / 0.0 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 100.0 | 100.0 | - | 96.0 (177, 23) |
| loso_attn | all | attn | h1 | 4 | 0.0 / 0.0 / 0.0 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 100.0 | 100.0 | - | 98.9 (177, 23) |
| loso_gemm | all | gemm | calibrated | 21 | 2.5 / 0.0 / 22.9 | 2.5, 2.2, 1.4, 0.4, 0.3, 0.2, 0.2, 0.2 | 71.4 | 85.7 | - | 94.6 (2392, 307) |
| loso_gemm | all | gemm | allfit | 21 | 2.5 / 0.0 / 22.9 | 2.5, 2.2, 1.4, 0.4, 0.3, 0.2, 0.2, 0.2 | 71.4 | 85.7 | - | 94.8 (2392, 307) |
| loso_gemm | all | gemm | h1 | 21 | 2.5 / 0.0 / 22.9 | 2.5, 2.2, 1.1, 0.4, 0.2, 0.2, 0.2, 0.2 | 71.4 | 85.7 | - | 95.1 (2392, 307) |
| pilot | all | attn | calibrated | 4 | 0.4 / 0.0 / 1.6 | 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 75.0 | 100.0 | 0.4 | 96.4 (2682, 282) |
| pilot | all | attn | allfit | 4 | 0.4 / 0.0 / 1.6 | 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 75.0 | 100.0 | 0.4 | 96.2 (2682, 282) |
| pilot | all | attn | h1 | 4 | 0.4 / 0.0 / 1.6 | 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 75.0 | 100.0 | 0.4 | 96.0 (2682, 282) |
| pilot | all | gemm | calibrated | 8 | 4.5 / 0.2 / 16.5 | 4.5, 0.7, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1 | 50.0 | 62.5 | 1.0 | 97.4 (14204, 1075) |
| pilot | all | gemm | allfit | 8 | 4.5 / 0.2 / 16.5 | 4.5, 0.7, 0.5, 0.1, 0.1, 0.1, 0.1, 0.0 | 50.0 | 62.5 | 1.0 | 97.4 (14204, 1075) |
| pilot | all | gemm | h1 | 8 | 4.5 / 0.2 / 16.5 | 4.5, 0.7, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1 | 50.0 | 62.5 | 1.0 | 97.5 (14204, 1075) |
| loso_attn | all | all | calibrated | 4 | 0.0 / 0.0 / 0.0 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 100.0 | 100.0 | - | 96.0 (177, 23) |
| loso_attn | all | all | allfit | 4 | 0.0 / 0.0 / 0.0 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 100.0 | 100.0 | - | 96.0 (177, 23) |
| loso_attn | all | all | h1 | 4 | 0.0 / 0.0 / 0.0 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | 100.0 | 100.0 | - | 98.9 (177, 23) |
| loso_gemm | all | all | calibrated | 21 | 2.5 / 0.0 / 22.9 | 2.5, 2.2, 1.4, 0.4, 0.3, 0.2, 0.2, 0.2 | 71.4 | 85.7 | - | 94.6 (2392, 307) |
| loso_gemm | all | all | allfit | 21 | 2.5 / 0.0 / 22.9 | 2.5, 2.2, 1.4, 0.4, 0.3, 0.2, 0.2, 0.2 | 71.4 | 85.7 | - | 94.8 (2392, 307) |
| loso_gemm | all | all | h1 | 21 | 2.5 / 0.0 / 22.9 | 2.5, 2.2, 1.1, 0.4, 0.2, 0.2, 0.2, 0.2 | 71.4 | 85.7 | - | 95.1 (2392, 307) |
| pilot | all | all | calibrated | 12 | 3.2 / 0.0 / 16.5 | 3.2, 0.5, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1 | 58.3 | 75.0 | 0.8 | 97.2 (16886, 1357) |
| pilot | all | all | allfit | 12 | 3.2 / 0.0 / 16.5 | 3.2, 0.5, 0.3, 0.1, 0.1, 0.1, 0.1, 0.0 | 58.3 | 75.0 | 0.8 | 97.2 (16886, 1357) |
| pilot | all | all | h1 | 12 | 3.2 / 0.0 / 16.5 | 3.2, 0.5, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1 | 58.3 | 75.0 | 0.8 | 97.3 (16886, 1357) |

Reading: the three models pick the same candidate in every group (identical regret, top-N, hit rate); they differ only
in pairwise order (within 0.5 points). The ranking is set by the model's structure (terms and their scaling), not by
the constants, so H1's ranking transferred to H1b unchanged on these groups while its absolute times did not (attention
MAE 60 %, row kernels up to 169 %). Worst pilot groups: 2x4 vision.gemm_1024x768x768 (S5 #1 16.5 % slower than the
fastest, best of top 2 within 1.4 %), 2x4 expert.gemm_50x720x720 (9.7 %), 4x4 expert.gemm_50x32x720 (9.6 %). LOSO GEMM
worst: 50x720x32 (22.9 %), 50x1600x720 (13.2 %).

## Wrong runs (28 pilot reruns, all collective FlatAttention; output check failed, measured)
- 2x4 `expert.flatattention_15x50x241x64` (4): s1x1_b64x32 (bad 16658), s1x1_b64x64 (bad 17256), s2x1_b64x128 (bad 7127), s2x1_b64x64 (bad 10265)
- 2x4 `prefix.flatattention_15x241x241x64` (9): s1x1_b128x32 (bad 4113), s1x1_b64x32 (bad 16759), s1x1_b64x64 (bad 17338), s1x2_b128x32 (bad 20403), s1x2_b128x64 (bad 21006), s1x4_b256x32 (bad 27038), s1x4_b256x64 (bad 27871), s2x1_b64x128 (bad 9910), s2x1_b64x64 (bad 10438)
- 4x4 `expert.flatattention_15x50x241x64` (5): s1x1_b64x32 (bad 16658), s1x1_b64x64 (bad 17256), s2x1_b64x64 (bad 15779), s4x1_b64x128 (bad 9727), s4x1_b64x256 (bad 284)
- 4x4 `prefix.flatattention_15x241x241x64` (10): s1x1_b128x32 (bad 28273), s1x1_b64x32 (bad 16759), s1x1_b64x64 (bad 17338), s1x2_b128x32 (bad 33494), s1x2_b128x64 (bad 4203), s1x4_b256x32 (bad 40441), s1x4_b256x64 (bad 39723), s2x1_b64x64 (bad 8205), s4x1_b64x128 (bad 9969), s4x1_b64x256 (bad 872)

Every wrong run has sx = 1 or sy = 1 and a per-cluster score tile (Br/sy) x (Bc/sx) of at most 4096 elements; at tiles
above 4096 all 110 attention pilot reruns pass, at <= 4096 28 of 50 fail. The same setting (s2x1_b64x128) passes on 4x4
and fails on 2x4, so the trigger is not the tile alone. Cause not found (no kernel change was made); the H1b sweep leaves
tiles <= 4096 out (region.ATTN_MIN_TILE_H1B, async included as untested). Cost on the pilot: the fastest passing setting
of every attention group is above the threshold (0 % loss). The wrong runs are excluded from the evaluation.

## Caveats
- H1b runs on a different simulator tree than H1 (no patch 0010), so H1b / H1 mixes the instruction-fetch change and the
  Spatz change; the vision reference above splits them for one kernel only.
- All six slot builds wrote their build log to one shared file (an environment file fixes the data root); every build
  ended with stamp OK, probes identical.
- Server runs were slower than planned (another user's job, load ~50 on 48 threads); runs at nice 10, at most 6 jobs.
- The pilot is not an exhaustive search for the large pools; "fastest" means fastest measured.
- The H1b trace set is small (19 runs); latencies are paired with H1 (above).
- runs_h1b.csv / runs_h1b_pilot.csv record run folders under `$SHVLA_DATA/stage1-h1b/`; the run folders and Perfetto
  traces stay on the server (not in git).

## Code (branch submesh-mapping)
c5ede88 arch_h1b + stamp; 0bcc2d9 manifest runner; 3b57a7f SHVLA_HW switch, set h1b, cost_fit_h1b; 8878231 row legality;
1a2dc79 pilot manifest; ace4663 trace calibration, calibrated refit, evaluation; fb2c626 paired latencies; 9b52fff,
da119fc stop files, attention tile rule; f0aed8a / cdbba09 pilot order; wave 2: c556a16 regions, d988066 results
(server branch, merged 1e11e20), db3283d constants and pages. Reproduce (no simulation):
`SHVLA_HW=h1b python -m workload_modeling.cost_fit_h1b`, `SHVLA_HW=h1b infra/kernel-runs/h1b_eval.py` (needs the pilot
run folders), `region_sweep.py h1btable --set h1b`.
