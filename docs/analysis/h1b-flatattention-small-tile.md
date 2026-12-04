# H1b: wrong FlatAttention output at small score tiles

Debug of the 28 collective FlatAttention runs in the H1b pilot (`infra/kernel-runs/results/runs_h1b_pilot.csv`)
that failed the output check. Every run named here is `fp16`, d = 64, sync (`flatten_async = 0`). Labels as in
[conventions.md](conventions.md).

## Summary

- **Pattern (measured).** In each active cluster, only the **first row block that cluster computes** is wrong.
  All its rows are wrong, about 85 % of the elements in each row, and the values have nothing to do with the
  golden. Every later block is exact. The failure is deterministic: reruns give the same ns and the same bad count.
- **Spatz count (measured).** The same settings pass on 4 Spatz without patch 0010 (`arch_h1_no0010.py`). They
  also **fail on H1b when the kernel uses only 4 of the 8 Spatz units** (16 rows per core), with the identical bad
  count. So the per-core row split (8 rows per core, remainder loop) is **not** the cause. The trigger is the 9-core
  H1b cluster plus timing.
- **Root cause (suspected, strongly supported).** This is a read-after-write hazard on `fa5`. Each `fld fa5` in the
  Spatz helpers of `FlatAttentionUtil.h` is an FP instruction, which the Snitch core offloads to its FP subsystem.
  The `vfmul.vf` / `vfsub.vf` / `vfdiv.vf` that follows runs on the integer side and reads `fa5` directly. Nothing
  orders the two. In the first softmax phase of a cluster, the vector op reads a stale `fa5`.
- **Fix (measured on 30 runs, see below).** Add `fmv.x.w t6, fa5` after each `fld fa5`. This is kernel branch
  `fix/attn-fa5-sync` (commit `80a4573`, based on `523257d`). It is not merged, and the legality rule
  `region.ATTN_MIN_TILE_H1B` is unchanged.

## Failing and passing runs at tiles <= 4096 elements per cluster (pilot, measured)

Per-cluster score tile = (Br / sy) x (Bc / sx). At these tiles 28 of 50 runs fail; at larger tiles, 0 of 110 fail.

| per-cluster tile | (sx, sy) that fail | (sx, sy) that pass |
| --- | --- | --- |
| 64 x 32 | (1,1) (2,1) (4,1) (1,2) (1,4) | (2,2) (2,4) (4,2) (4,4) |
| 64 x 64 | (1,1) (1,2) (1,4) (4,1); (2,1) on 2x4 expert and 2x4 prefix | (2,1) on 4x4 expert and 4x4 prefix, (2,2) (2,4) (4,2) (4,4) |
| 128 x 32 | (1,1) | (1,2) (2,1) (2,2) (4,1) (4,2) |

- The bad count does not depend on the region when each group computes the same blocks. For example, expert
  s1x1 b64x64 gives 17256 on both 4x4 and 2x4, with max ulp 27206.
- max ulp 25000 to 27000 in every failing run, against 2000 to 5000 in passing runs.
- (sx, sy) = (1,1) has no collective step at all, so the defect is inside one cluster. The extra group barriers and
  broadcasts of (2,2) and larger shift the timing enough to hide it (inference, consistent with the delay
  experiments below).

## Experiments (simulation server, two slots)

Case A = 4x4 expert `attn_s1x1_b64x64` (q 64 x 3 query heads per KV head, Br 64, Tr 3). Case B = 4x4 prefix
`attn_s1x1_b128x32`. "Block 0" = the first row block a cluster computes.

| Run | Result (measured) |
| --- | --- |
| H1b rerun, A and B | same ns (27093, 128495) and same bad (17256, 28273) as the pilot |
| 4 Spatz without 0010, A and B | bad 0 (30769, 153325 ns) |
| H1b, kernel limited to 4 Spatz units (16 rows per core) | bad 17256, same rows |
| per-row dump, A and `s1x1_b64x32` | wrong rows = all 64 rows of block 0 in every cluster; blocks 1 and 2 exact |
| per-row dump, B | block 0 of the first two groups wrong, other blocks exact (bad 26965: the dump code moves the timing) |
| zero all L1 at start / clear v0, v8, v16, v24 at start | no change (bad 17256) |
| busy delay on all cores at kernel start | still fails (bad 17103) |
| busy delay on core 0 before GEMM1 of block 0, j = 0 | bad 0 |
| busy delay on the DM core after step 1 of block 0 | bad 0 |
| delay right after GEMM1 j = 0 (before rowmax) | bad 0 |
| delay before GEMM2 j = 0, before GEMM1 j = 1 or j = 3, before O / l | bad 17256 |
| printf in cluster 0 (or cluster 2) only, before or after GEMM1 | only that cluster's block 0 becomes correct |
| Q, KT, V sampled before and after the delay; L1_O vs HBM after the store | stable; HBM equals L1_O, and L1_O is already wrong |
| `fmv.x.w t6, fa5` after each `fld fa5` (fix), A and B | bad 0 |
| `addi t6, zero, 0` in the same places (same instruction count, no fa5 read) | bad 17256 (A), 27331 (B) |

Reading (inference): the corruption happens in the j = 0 softmax phase of block 0 (rowmax, exp, rowsum on the
Spatz cores). The inputs, the RedMulE result path and the HBM store are fine. Only an instruction that consumes
`fa5` on the integer side removes the error. A same-length no-op does not. The scalar FP load and the vector op
that uses it are therefore racing. Two questions stay open: why the stale read happens only in the first phase,
and why only on the 9-core cluster. Both are timing in the FP-subsystem offload path, not examined further.

Code: `implementation/sw/FlatAttention/include/FlatAttentionUtil.h` on `523257d`.
`flat_attention_vector_rowmax_MV_V` loads the scale with `fld fa5, (&sqrt_dim)` and then runs `vfmul.vf v8, v8, fa5`
per row. `flat_attention_vector_EXP_MV`, `_M_div_V` and `_M_mul_V` run `fld fa5, (V_src)` and then a `.vf` op on
every row. GVSoC: `core/models/cpu/iss/src/snitch/decode.cpp` `fp_offload_exec` offloads `fp_op`-tagged
instructions such as `fld`. RVV instructions carry no `fp_op` tag (`isa_gen/isa_rvv.py`), and `vfmul_vf_exec`
reads `FREG_GET(0)` from the integer core's register file (`include/isa/rv32v.hpp`).

## Fix verification (measured)

Kernel `fix/attn-fa5-sync` on H1b. All 28 pilot failures (24 in the batch run plus 4 earlier single runs) and 2
pilot passes. Results are in the table and in the server note below. The fix makes passing runs 1 % to 4 % slower
(`s1x1_b192x32` 30326 -> 31452 ns, `s2x2_b128x64` 144714 -> 146238 ns). If the fix is adopted, H1b attention
numbers measured without it shift by that much. This is not re-measured for the sweep.

Result: 28 of 28 failures give bad 0, and both controls stay ok. Fix ns is 0.6 % to 3.7 % above pilot ns.

| run | pilot ns | pilot bad | fix ns | fix bad | fix max_ulp |
|---|---|---|---|---|---|
| 2x4/prefix.flatattention_15x241x241x64/attn_s1x4_b256x64 | 90674 | 27871 | 91762 | 0 | 4223 |
| 4x4/expert.flatattention_15x50x241x64/attn_s1x1_b192x32 | 30326 | 0 | 31452 | 0 | 2905 |
| 4x4/expert.flatattention_15x50x241x64/attn_s1x1_b64x64 | 27093 | 17256 | 27891 | 0 | 1962 |
| 4x4/expert.flatattention_15x50x241x64/attn_s4x1_b64x256 | 22152 | 284 | 22635 | 0 | 2080 |
| 4x4/prefix.flatattention_15x241x241x64/attn_s1x1_b128x32 | 128495 | 28273 | 130819 | 0 | 4113 |
| 4x4/prefix.flatattention_15x241x241x64/attn_s2x2_b128x64 | 144714 | 0 | 146238 | 0 | 4751 |
| 2x4/expert.flatattention_15x50x241x64/attn_s1x1_b64x32 | 45745 | 16658 | 46807 | 0 | 2905 |
| 2x4/expert.flatattention_15x50x241x64/attn_s1x1_b64x64 | 27336 | 17256 | 28178 | 0 | 1962 |
| 2x4/expert.flatattention_15x50x241x64/attn_s2x1_b64x128 | 38470 | 7127 | 39274 | 0 | 2525 |
| 2x4/expert.flatattention_15x50x241x64/attn_s2x1_b64x64 | 64982 | 10265 | 65594 | 0 | 2277 |
| 2x4/prefix.flatattention_15x241x241x64/attn_s1x1_b128x32 | 128932 | 4113 | 131441 | 0 | 4113 |
| 2x4/prefix.flatattention_15x241x241x64/attn_s1x1_b64x32 | 178196 | 16759 | 181578 | 0 | 4113 |
| 2x4/prefix.flatattention_15x241x241x64/attn_s1x1_b64x64 | 107605 | 17338 | 109501 | 0 | 4223 |
| 2x4/prefix.flatattention_15x241x241x64/attn_s1x2_b128x32 | 202030 | 20403 | 204337 | 0 | 4113 |
| 2x4/prefix.flatattention_15x241x241x64/attn_s1x2_b128x64 | 120415 | 21006 | 121123 | 0 | 4223 |
| 2x4/prefix.flatattention_15x241x241x64/attn_s1x4_b256x32 | 151744 | 27038 | 153731 | 0 | 4113 |
| 2x4/prefix.flatattention_15x241x241x64/attn_s2x1_b64x128 | 152642 | 9910 | 154838 | 0 | 4239 |
| 2x4/prefix.flatattention_15x241x241x64/attn_s2x1_b64x64 | 257092 | 10438 | 258845 | 0 | 4751 |
| 4x4/expert.flatattention_15x50x241x64/attn_s1x1_b64x32 | 45494 | 16658 | 46678 | 0 | 2905 |
| 4x4/expert.flatattention_15x50x241x64/attn_s2x1_b64x64 | 32981 | 15779 | 33668 | 0 | 2277 |
| 4x4/expert.flatattention_15x50x241x64/attn_s4x1_b64x128 | 35478 | 9727 | 36119 | 0 | 2656 |
| 4x4/prefix.flatattention_15x241x241x64/attn_s1x1_b64x32 | 176842 | 16759 | 180707 | 0 | 4113 |
| 4x4/prefix.flatattention_15x241x241x64/attn_s1x1_b64x64 | 104427 | 17338 | 106779 | 0 | 4223 |
| 4x4/prefix.flatattention_15x241x241x64/attn_s1x2_b128x32 | 102372 | 33494 | 103464 | 0 | 4113 |
| 4x4/prefix.flatattention_15x241x241x64/attn_s1x2_b128x64 | 61761 | 4203 | 62283 | 0 | 4223 |
| 4x4/prefix.flatattention_15x241x241x64/attn_s1x4_b256x32 | 101602 | 40441 | 102811 | 0 | 4113 |
| 4x4/prefix.flatattention_15x241x241x64/attn_s1x4_b256x64 | 61018 | 39723 | 61701 | 0 | 4223 |
| 4x4/prefix.flatattention_15x241x241x64/attn_s2x1_b64x64 | 128516 | 8205 | 130502 | 0 | 4751 |
| 4x4/prefix.flatattention_15x241x241x64/attn_s4x1_b64x128 | 140173 | 9969 | 142109 | 0 | 4751 |
| 4x4/prefix.flatattention_15x241x241x64/attn_s4x1_b64x256 | 86796 | 872 | 89157 | 0 | 4239 |

## What remains

- Decide whether to adopt the kernel fix; it needs a REGION.md entry and a submodule bump. If adopted, decide
  whether to drop `ATTN_MIN_TILE_H1B` and rerun the excluded tiles.
- The mechanism in GVSoC (FP-subsystem offload vs. Spatz scalar operand) is suspected, not proven. A trace of
  `fp_ss` and `pe` instruction timing around the first `fld fa5` would confirm it. A simulator-side scoreboard
  fix would cover other kernels with the same `fld` + `.vf` pattern.
- H1 itself (4 Spatz with 0010) was not rerun; the pilot reference runs are "H1 ok".
