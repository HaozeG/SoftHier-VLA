# FlatAttention paper vs H1: why vision attention runs at 33 % MFU

Question (owner): the FlatAttention paper reports about 82 % FLOP utilization for an S = 1024, d = 64 MHA prefill
on its "32x32" configuration; our vision attention `vision.flatattention_12x1024x1024x64` runs at 33 % on H1.
Is it the vector:matrix ratio (paper 1:8, H1 1:16), the HBM layout, or the mapping?

Labels follow [conventions.md](conventions.md): *measured* (a run, or an input read from a file or the paper),
*estimate* (computed from specs, configs or partial runs), *inference* (a conclusion from other numbers).
Scratch arch files and configs of the new runs are copied into each run folder
(`$SHVLA_DATA/stage1-h1/fa-paper/<arch>/<run>/arch.py`, `kernel_cfg.py`); nothing in `constants.yaml` changes.

## Short answer

*   **Paper config.** The 82 % is v2 (arXiv:2604.02110) Fig. 12, prefill MHA d = 64, S = 1024, on a **32 x 32 tile
    mesh** with RedMulE 32 x 16 per tile (1:8), 965 MHz, 64 HBM channels on the south edge. Upstream arch:
    `soft_hier_je@4610405 implementation/example/fp16_big_arch.py`, run by `experiments/TestSet1/FlashAttn_vs_FlatAttn/prefill_mha.sh`
    with B = 32, H = 32. Mapping by `attn_auto.py`: group 8 x 8, Br = Bc = 1024, 128 x 128 per tile, async, 64 heads per group.
*   **H1 differs** in matrix engine only (32 x 32, 1:16), mesh (8 x 8 = one paper group) and HBM layout (8 W + 8 S, more
    bandwidth per FLOP). Our vision pick (8 x 4, 256 x 128 per tile, async) follows the paper's rule and beats the paper's
    exact setting on H1 (74.3 vs 89.7 µs, measured).
*   **Bound (H1, per cluster):** matrix at peak 24.6 µs, RedMulE busy 31.5 µs, Spatz busy 33.2 µs, HBM 6.1 µs, barrier-only
    18 µs; measured 74.3 µs. Vector and matrix stages are equal length, so nothing absorbs the sync (*inference*).
*   **1:8, measured on 8 x 8:** halving RedMulE: MFU 33 -> 58 %, time +14 %; doubling Spatz FPUs: time -3 % (Spatz
    busy only -10 %: it is instruction/latency-bound, not FPU-bound). Same-side HBM: no effect expected (8 % BWU).
*   **Answers:** the ratio explains most of the *utilization* gap (H1's matrix peak is twice what this kernel can feed),
    but not a *time* loss we could recover by adding vector FPUs; the mapping is not the cause. The paper's own group on
    our tree gives 58 %, not 82 %; that residual is open.

## 1. Sources

*   **Paper v1:** Zhang et al., "FlatAttention: Dataflow and Fabric Collectives Co-Optimization for Efficient
    Multi-Head Attention on Tile-Based Many-PE Accelerators", arXiv:2505.18824v1 (May 2025). Table I, Sec. IV, V.
*   **Paper v2 (journal version):** Zhang, Colagrande, Andri, Benini, "FlatAttention: Dataflow and Fabric
    Collectives Co-Optimization for Large Attention-Based Model Inference on Tile-Based Accelerators",
    arXiv:2604.02110v1 (Apr 2026). Table I, Sec. III-C, V-B, Fig. 9-12. **The 82 % figure is from this version**
    (Fig. 12, prefill MHA, hd 64 / sq 1k, label "C 82%"; bar order read from the figure's x-axis labels in the
    extracted text: hd64 sq512 32 %, sq1k 82 %, sq2k 82 %, sq4k 76 %, hd128 sq1k 92 %, sq2k 93 %).
*   **Upstream code:** `gvsoc/gvsoc` branch `soft_hier_je` at `4610405` (2026-07-31), `implementation/`;
    `soft_hier_release` at `d806a84` (our simulator base). Fetched blobless into a scratch clone.
*   **Ours:** `infra/kernel-runs/arch/arch_h1.py`, kernel submodule `third_party/softhier-kernels` at `3a24d2c`,
    `infra/kernel-runs/results/{attn_sweep_h1.csv, plan_sweep_pick_w1_h1.csv, trace_breakdown_h1.json}`,
    [cost-model-h1.md](cost-model-h1.md) §3.3 / §4.1.

### 1.1 Which upstream arch is the paper's

The paper's Fig. 12 runs come from `soft_hier_je@4610405 implementation/experiments/TestSet1/FlashAttn_vs_FlatAttn/prefill_mha.sh`:
it loops hd in {64, 128}, q in {512, 1024, 2048, 4096} (`:3-4`), sets `b = 32`, `nh = nhg = 32` by editing lines
240-244 of `test_prefill_flatattn.py` (`:11-15`; those lines are `b, qs, hd, nh, nhg` at this commit, checked), and runs
`arch=example/fp16_big_arch.py ... make llm` (`:18`). So the matching arch is
**`soft_hier_je@4610405 implementation/example/fp16_big_arch.py`** (*measured*: script). It is byte-identical to
`implementation/experiments/FlashFlatSH/arch/fp16_big_arch.py` and, up to formatting, to
`experiments/TestSet1/Codesign_HW_SW/arch_candidates/arch32x32_spatz4.py` (the "4 Spatz" point of the co-design sweep).
`example/big_arch.py` is the same file at 1.93 GHz (the FP8 wafer-scale study, Sec. V-C).

"32x32" in the paper is the **tile mesh** (Table I: "32×32 Tiles"), not the RedMulE array (32×16 CEs) and not the
group. For S = 1024 the group is 8 x 8 (see §3).

Upstream also has `example/arch_scale/arch_8x8.py`, which differs from `arch_h1.py` **only** in
`redmule_ce_width = 16` (diffed, *measured*): the paper's tile on our mesh and HBM layout.

The simulator models that set these times appear to be the same in our tree and in `soft_hier_je` (*inference* from
`git diff up/soft_hier_release up/soft_hier_je -- soft_hier core pulp`; `core` and `pulp` submodule pins are equal):
`light_redmule.cpp` / `light_redmule.py` differ only in removed power hooks and energy tables; `cluster_registers.cpp`
(hardware barrier) only adds trace markers (Spatz / HBM / multicast / reduction timestamps); `memory.cpp` / `memory.py`
(flex_cluster's power-annotated TCDM bank model) are replaced by core's `memory.memory`, whose source differs from
release's copy in 42 lines, none of them latency or width lines after dropping power lines (checked against our tree's
`core/models/memory/memory.cpp`); `gvsoc_core.patch` drops power-engine and time-engine power hooks and adds the
`hbm_type` option to DRAMSys (default `hbm2`, unset in `fp16_big_arch.py`); `gvsoc_pulp.patch` adds FP8 conversions;
`flex_cluster.py` honours `frequence`. Not run on an actual soft_hier_je tree. Our
FlatAttention kernel (`3a24d2c`) equals soft_hier_je's except the 1/sqrt(d) constant fix and removed dump /
software-collective options (`diff` of `FlatAttention.h`, `FlatAttentionUtil.h`); both use the custom `vfexp.vv`
instruction (`FlatAttentionUtil.h:497,511` in ours).

## 2. Hardware: paper vs upstream arch vs H1

Every parameter that sets attention time. Paper cells cite v2 unless marked v1; upstream cells cite
`soft_hier_je@4610405 implementation/example/fp16_big_arch.py:<line>`; H1 cells cite `infra/kernel-runs/arch/arch_h1.py:<line>`
and [stage1-spec.md](../designs/stage1-spec.md) §2.1. All cells *measured* (read from the source) unless labelled.

| Parameter | Paper | Upstream `fp16_big_arch.py` | H1 | Same? |
| --- | --- | --- | --- | --- |
| Tile mesh | 32 x 32 tiles (Table I) | 32 x 32 (`:24-25`) | 8 x 8 (`:27-28`) | no (see §3: one paper group = 8 x 8 tiles = all of H1) |
| Clock | 965 MHz (Table I); v1: 1 GHz (Sec. IV) | `frequence = 965000000` (`:89`) | none, so 1 GHz (our tree `soft_hier/flex_cluster/flex_cluster.py:353` fixes the clock at 1 GHz) | ~ (3.5 %) |
| Matrix engine | RedMulE 32 x 16 CEs, 1024 FLOP/cycle (Table I) | `redmule_ce_height 32`, `ce_width 16` (`:50-51`) | 32 x 32, 2048 FLOP/cycle (`:53-54`; spec §2.1) | **no: H1 2x** |
| Vector engine | 4 Spatz, 32 FLOP/cycle each = 128 FLOP/cycle per tile (Table I) | Spatz on cores 0-3, 4 FUs, 8 VLSU ports (`:45-47`) | same (`:48-50`; spec: 128 FLOP/cycle per cluster) | yes |
| exp | custom RVV exp instruction + exp unit in the FPU (Sec. IV) | same simulator model | same model; kernel uses `vfexp.vv` | yes |
| **Vector : matrix** | 128 : 1024 = **1 : 8** | 1 : 8 | 128 : 2048 = **1 : 16** | **no** |
| Peak per tile / system (fp16, matrix only) | 0.988 TFLOP/s; 988 TFLOP/s (Table I) | (*estimate*) 1024 x 0.965 GHz = 0.988 | 2.048; 131.1 TFLOP/s (spec §2.1) | — |
| L1 per tile | 384 KiB, 512 B/cycle (Table I) | `cluster_tcdm_size 0x60000`, 128 banks x 32 bit (`:28-32`) | same (`:31-35`) | yes |
| NoC link | 1024 bit (Table I) | `noc_link_width 1024` (`:72`) | 1024 (`:75`) | yes |
| NoC collectives | HW multicast, max / sum reduction (Sec. II-D, IV) | same model | same model (patch series on `soft_hier_release`) | yes |
| HBM placement | v2 Table I: one HBM4 stack, 32 channels, **south edge**, 2 TB/s; v2 Sec. V-B (Fig. 12 runs): **two HBM4 stacks on the south edge, up to 4 TB/s**. v1 Table I: 16 x 2 channels, **west and south** | `hbm_chan_placement [0,0,0,64]`, `num_node_per_ctrl 32` (`:65-67`): 64 channels south, 2 controllers | `[8,0,0,8]`: 8 west + 8 south, one controller per edge (`:68-70`) | no |
| HBM bandwidth | 4 TB/s for Fig. 12 (Sec. V-B) | (*estimate*) 64 ch x 64 GB/s (DRAMSys HBM2 default, `hbm_type` unset) = 4.1 TB/s | 16 x 64 GB/s = 1,024 GB/s (spec §2.1) | — |
| HBM per FLOP | (*estimate*) 4.1 TB/s / 988 TFLOP/s = 4.1 B per kFLOP | | (*estimate*) 1,024 / 131.1 = 7.8 B per kFLOP | H1 has 1.9x more HBM per FLOP |
| HBM per busy group (S = 1024) | (*estimate*) 16 groups on 4.1 TB/s: 256 GB/s each | | (*estimate*) our pick: 2 groups on 1,024 GB/s: 512 GB/s each | H1 2x more |

Paper inconsistency (noted, not resolved): v2 Table I says one stack / 32 channels / 2 TB/s, v2 Sec. V-B and the
arch file say 64 channels / 4 TB/s for the Fig. 12 runs; v1 Table I says 16 x 2 channels on west and south.

## 3. Mapping: paper vs our pick vs attn_auto on H1

The paper's rule (v2 Sec. V-B, Fig. 10-11): first pick the per-tile slice that keeps RedMulE above 95 % within L1,
which is `Br/Gy = Bc/Gx = 128` for the Table I tile, then grow the group as far as the score matrix allows; overlap
two heads per group (asynchronous FlatAttention, Sec. III-C). In code this is `soft_hier_je@4610405
implementation/scripts/kernels/auto_config/attn_auto.py` `opt()` (`:40-98`): tile `4 x redmule_ce_height = 128`
(`:45-46`), scale `= seq / tile` capped at the mesh (`:66-82`), async when `batch > free groups` (`:85-90`). The kernel
gives each group `batch x heads / groups` heads (`FlatAttentionUtil.h:291` upstream, `:305` ours).

| | Paper, Fig. 12 hd 64 / sq 1k | Our pick (`plan_sweep_pick_w1_h1.csv`) | `attn_auto` `opt()` on H1 | Paper mapping on H1 (new run) |
| --- | --- | --- | --- | --- |
| Workload | B = 32, H = 32, S = 1024, d = 64 (*measured*: `prefill_mha.sh:11-15`; not stated in the paper) | B = 1, H = 12, S = 1024, d = 64 | same as ours | same as ours |
| Group sx x sy | 8 x 8 (*inference*: `opt()` on `fp16_big_arch.py`) | 8 x 4 | 8 x 8 | 8 x 8 |
| Groups on the mesh | 16 | 2 | 1 | 1 |
| Br x Bc (block per group) | 1024 x 1024 | 1024 x 1024 | 1024 x 1024 | 1024 x 1024 |
| Per-tile slice Br/sy x Bc/sx | 128 x 128 (Sec. V-B: optimal 128) | 256 x 128 | 128 x 128 | 128 x 128 |
| Tr, Tc | 1, 1 | 1, 1 | 1, 1 | 1, 1 |
| Mode | async (32 > 16 free groups) | async | **collective** (batch 1 <= 1 group) | async (forced) |
| Heads per group | **64** (*inference*: 32 x 32 / 16) | 6 | 12 | 12 |
| Padding | none | none | none | none |
| Time, MFU (H1 peak 131.1 TFLOP/s) | — | 74,252 ns, 33.1 % (*measured*) | 140,330 ns, 17.5 % (*measured*, `attn_sweep_h1.csv`) | 89,747 ns, 27.4 % (*measured*, §5) |

MFU here and in the paper is the same definition: `4 S^2 d H B` FLOP over the matrix-engine peak only
(`softhier_engine.py:463,503-506` upstream; `mfu.measured` in `trace_breakdown_h1.json`). Vector FLOP are not in
the peak.

So on the mapping axis we already use the paper's rule except for two things it cannot give us: our workload has
12 heads (B = 1), not 1,024 head instances, and our sweep found a group (8 x 4, slice 256 x 128) that beats the
paper's 8 x 8 / 128 x 128 by 17 % on H1 (*measured*). `attn_auto` on H1 picks collective mode because it keys async on
the batch, not on heads per group; that costs 1.9x (*measured*, 140.3 vs 74.3 µs).

## 4. Where the 74 µs go (vision attention, H1, our pick)

Our pick `attn_s8x4_b1024x1024_async`, 74,252 ns (*measured*). Busy fractions are those of the critical cluster
(32) in the 8x8 trace, `trace_breakdown_h1.json` key `8x8/vision.flatattention_12x1024x1024x64` (S9, commit
`37ef6af`); fractions are of the 74.25 µs kernel window. Every cluster does the same work: 12 heads x 1024 x 1024
scores / 64 clusters = **196,608 score elements per cluster** (*estimate*).

| Term (per cluster) | Arithmetic | Time | Label |
| --- | --- | --- | --- |
| Matrix work at peak | 2 GEMMs x 196,608 x d = 64 -> 25.17 M MAC / 1,024 MAC per cycle | **24.6 µs** (whole kernel: 3.22 GFLOP / 131.1 TFLOP/s) | estimate |
| RedMulE busy | 0.4239 x 74.25 µs (per-call utilization 0.794: `redmule.uti_w`; 768 calls, 1,980,301 ns over 64 clusters = 30.9 µs) | **31.5 µs** | measured (trace) |
| Spatz work | 196,608 x σ = 0.167 ns ([cost-model-h1.md](cost-model-h1.md) §4.1, `attn_spatz_elem`) | 32.8 µs | estimate |
| Spatz busy | 0.4471 x 74.25 µs | **33.2 µs** | measured (trace) |
| HBM | 6.29 MB moved (3.15 MB per edge, `hbm_bytes_measured`) / 1,024 GB/s | **6.1 µs** (measured BWU 8.3 % per edge) | estimate / measured |
| iDMA busy | 0.1118 x 74.25 µs | 8.3 µs | measured (trace) |
| RedMulE and Spatz both busy | `rm_spatz` 0.3114 x 74.25 µs | 23.1 µs | measured (trace) |
| Any engine busy (`work`) | 0.5867 x 74.25 µs | 43.6 µs | measured (trace) |
| Waiting in a barrier or collective only (`sync_only`) | 0.2436 x 74.25 µs | 18.1 µs | measured (trace) |
| Fill and drain | first RedMulE call at 2.7 µs; last call ends at 67.1 µs, kernel ends at 74.25 µs | 2.7 + 7.2 µs | measured (trace) |

Per score element (*estimate*): the matrix engine needs 2 d = 128 MAC, i.e. **0.125 ns** at 1,024 MAC per cycle
(0.157 ns at the measured per-call 0.794); Spatz needs **0.167 ns** (fit) to 0.169 ns (trace). With 4 Spatz x 4 FPUs x
4 fp16 lanes = 64 lanes that is 10.7 lane-cycles per element for scale, max, subtract, exp and sum (5 vector ops), so
Spatz runs at about half its lane peak here (*inference*: vector loads and stores of the score tile, exp latency).
At 1:8 (paper tile, 512 MAC per cycle) the matrix engine needs **0.25 ns** per element: Spatz (0.167) fits under it
with 33 % slack. **At 1:16 (H1) Spatz needs 1.3x the matrix time at peak and about the same as the matrix time at the
measured RedMulE efficiency.** For d = 64 this is the worst case: matrix work per element scales with d, Spatz work
does not (the paper's d = 128 points sit at 92-93 % in Fig. 12).

What bounds our run (*inference*):
*   HBM is not it: 6.1 of 74 µs, 8 % of bandwidth. H1 also has 2x more HBM per busy group than the paper (§2).
*   The two engines are balanced: RedMulE 31.5 µs, Spatz 33.2 µs. The best the async schedule could do is
    max(31.5, 33.2) = 33 µs, i.e. **74 % MFU** with perfect overlap (*estimate*); with Spatz as the longer stage,
    H1's ceiling is set by the vector unit, not by the matrix unit.
*   The measured run overlaps only 23 of the 31.5 µs of RedMulE with Spatz. The window splits into
    `work` 43.6 µs (some engine busy) + `sync_only` 18.1 µs (barrier or collective, no engine busy) + `rest`
    12.6 µs (0.1697: neither, e.g. control code, waits on DMA completion; includes most of the 2.7 + 7.2 µs fill and
    drain) = 74.25 µs (*measured*, trace fractions).
    With equal-length stages every stall in one engine shows up as a stall in the other; with 1:8 the matrix stage
    is 1.5x the vector stage and absorbs it.

## 5. Runs on paper-like variants

Seven new timing runs and two traces (the table also repeats two stage-1 runs), 2026-12-03, serial on the shared tree, kernel `3a24d2c` (unmodified), protocol of
`infra/kernel-runs/README.md` (`run_kernel.sh attn <cfg> <out> --arch <arch>`, output check on). Configs written with
`attn_sweep.write_cfg` (same template and fields as the sweep; the s8x4 config equals the pick's `attn_cfg.py`). Arch
variants, one axis each, as scratch copies of `arch_h1.py` (each run folder keeps its `arch.py`):

*   **rm32x16**: `redmule_ce_width 32 -> 16`. The paper's tile on H1's mesh and HBM; identical to upstream
    `example/arch_scale/arch_8x8.py`. Vector : matrix 1 : 8 by halving the matrix engine (peak 65.5 TFLOP/s).
*   **spatz8**: `spatz_num_function_unit 4 -> 8`, `spatz_num_vlsu_port 8 -> 16` (VLSU scaled with the FPUs as in
    upstream's `arch*_spatz1.py` co-design candidates). Vector : matrix 1 : 8 at H1's matrix peak.

The simulator was rebuilt for H1 afterwards (`stamp.py check arch_h1.py`: OK). HBM layout was not varied (§6).
Run folders: `$SHVLA_DATA/stage1-h1/fa-paper/{h1,rm32x16,spatz8}/<run>/`.

All rows pass the output check (bad 0). MFU against each arch's own matrix peak (*estimate* from the *measured* time).
"Per head" = time / heads per group (*estimate*).

| Arch | Setting | Heads | Time (ns) | MFU | Per head per group | vs same setting on H1 | Wall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | `async_s8x4_b1024x1024` (our pick, stage-1 run) | 12 | 74,252 | 33.1 % | 12.4 µs | — | — |
| H1 | `async_s8x8_b1024x1024` (paper mapping) | 12 | **89,747** | 27.4 % | 7.5 µs | — | 1 m 36 s |
| H1 | `coll_s8x8_b1024x1024` (`attn_auto`, stage-1 run) | 12 | 140,330 | 17.5 % | 11.7 µs | — | — |
| H1 | `async_s8x8_b1024x1024` | 64 | **438,052** | 29.9 % | 6.8 µs | — | 5 m 49 s |
| rm32x16 | `async_s8x4_b1024x1024` | 12 | **84,337** | 58.3 % | 14.1 µs | +13.6 % | 1 m 24 s |
| rm32x16 | `async_s8x8_b1024x1024` | 12 | **93,103** | 52.8 % | 7.8 µs | +3.7 % | 1 m 17 s |
| rm32x16 | `async_s8x8_b1024x1024` (**paper group: tile, slice, mode, 64 heads**) | 64 | **449,047** | **58.4 %** | 7.0 µs | +2.5 % | 7 m 23 s |
| spatz8 | `async_s8x4_b1024x1024` | 12 | **71,993** | 34.1 % | 12.0 µs | -3.0 % | 1 m 47 s |
| spatz8 | `async_s8x8_b1024x1024` | 12 | **87,831** | 28.0 % | 7.3 µs | -2.1 % | 1 m 16 s |

Traces of `async_s8x4_b1024x1024`, 12 heads (critical cluster, µs of the window; `trace_breakdown.analyse()` on the
run folder; H1 column from `trace_breakdown_h1.json`; all *measured*):

| | H1 (1:16) | spatz8 (1:8, 2x vector) | rm32x16 (1:8, 1/2 matrix) |
| --- | --- | --- | --- |
| Kernel time | 74.25 | 71.99 | 84.34 |
| RedMulE busy | 31.5 | 31.6 | **57.8** |
| RedMulE in-call utilization (of its own peak) | 0.794 | 0.792 | 0.848 |
| Spatz busy | 33.2 | **29.8** | 32.7 |
| RedMulE and Spatz overlapped | 23.1 | 22.6 | 27.3 |
| `work` (any engine busy) | 43.6 | 40.8 | 64.8 |
| `sync_only` | 18.1 | 18.1 | 10.4 |
| `rest` | 12.6 | 13.1 | 9.2 |

What the runs show (*inference*):
1.  **Halving the matrix engine costs only 3-14 % time** (2.5 % on the paper-group shape) while it doubles MFU: most of
    H1's extra RedMulE throughput is unused by this kernel at d = 64. On rm32x16 the run becomes matrix-bound
    (RedMulE busy 69 % of the window, 83 % of Spatz busy time hidden under it, sync_only drops from 18 to 10 µs).
2.  **Doubling Spatz FPUs and VLSU ports gains only 2-3 %**, and Spatz busy drops only from 33.2 to 29.8 µs (-10 %,
    not -50 %). Spatz time in this kernel is not set by FPU count: the softmax works row by row on `Bc/sx = 128`
    fp16 columns, one vector instruction per op per row (`attn_sweep.py` notes, `FlatAttentionUtil.h` Spatz
    routines), so per-instruction issue and latency dominate, not lane throughput (*inference*, not traced deeper).
    The model does scale the vector compute, exp included, with the FPU count: `vfexp.vv` latency is
    `ceil(VL / NUM_FPU)` with `NUM_FPU = SPATZ_FPU x 64 / SEW` (our tree `core/models/cpu/iss/include/isa/rv32v.hpp:845-850`,
    `isa_lib/vint.h:102`), so a fixed exp unit is not the explanation; the VLSU port width stays 32 bit
    (`spatz_vlsu_port_width`, `flex_cluster.py:76`).
    The vector:matrix FLOP ratio is therefore the wrong knob on the vector side: 1:8 by more Spatz FPUs does not
    make H1 faster.
3.  **More heads per group does not lift H1**: the paper group (8 x 8, 128 x 128 slices, async) with 64 heads gives
    29.9 % on H1, 27.4 % with 12 heads; time per head per group is about 7 µs on every arch. Fill and drain are not
    the loss; the steady-state step is.
4.  **We do not reproduce 82 % on the paper's group**: the one-group proxy (rm32x16, 8 x 8, slice 128 x 128, async,
    64 heads) gives 58.4 %. Remaining differences from the paper's run: 16 groups on a 32 x 32 mesh sharing 4 TB/s
    on the south edge (our proxy has 1 group and more HBM per group, which should only help), 965 MHz (cycle-neutral),
    B = 32 x H = 32 instead of H = 64 (same heads per group), and our 13 simulator patches (the README gives a timing effect for three of them: 0006 +1 %, 0009 none, 0013 timers
    unchanged; none stated for the iDMA patches 0003 / 0005). Simulator timing models and the kernel appear to be the
    same as soft_hier_je (§1.1). A full
    32 x 32 run (16 x the work, about 2 h wall at the observed rate) was not done; neither was a run on an unpatched
    soft_hier_je tree. The gap is open (*inference*). Where our 1:8 run loses, from the rm32x16 s8x4 trace (the 64-head run was not
    traced): MFU ≈ RedMulE busy fraction x in-call utilization = 0.686 x 0.848 = 0.58 (measured 58.3 %; on H1
    0.424 x 0.794 = 0.34 vs 33.1 %) (*estimate*). Two loss factors: (a) RedMulE in-call efficiency 0.85 at d = 64,
    where the paper's Fig. 11a gives about 98 % for 128 x 128 slices (the extracted text does not say which d Fig. 11
    uses, so the comparison is *inference*); (b) RedMulE idle 31 % of the window (sync_only 10.4 + rest 9.2 µs +
    Spatz-only about 5 µs). Overlap itself works: 83 % of Spatz busy time is under RedMulE.

## 6. Answers

**Hardware diff (§2).** The only compute difference is the matrix engine: the paper's tile is RedMulE 32 x 16
(1024 FLOP/cycle), H1's is 32 x 32 (2048); Spatz, L1, NoC and collectives are identical. The paper's chip is a
32 x 32 tile mesh; one paper attention group (8 x 8 at S = 1024) is the size of all of H1. HBM: the paper's Fig. 12
system has 64 channels on the south edge (4 TB/s for 988 TFLOP/s); H1 has 8 + 8 on west and south (1,024 GB/s for
131 TFLOP/s), i.e. more bandwidth per FLOP and per group.

**Is it the vector:matrix ratio (softmax on Spatz as the bottleneck)?** Partly, and not in the way the FLOP ratio
suggests (*inference* from §4-5):
*   On H1 Spatz busy (33 µs per cluster) is as long as RedMulE busy (31.5 µs), so the async pipeline has no slack and
    18 µs of barrier / collective waits add on top. Even perfect overlap would cap vision attention at about 74 % MFU
    on H1 (24.6 µs matrix at peak vs 33 µs Spatz; *estimate*). At d = 64 Spatz needs 0.167 ns per score element vs
    0.125 ns of matrix time at H1's peak; at the paper's 1:8 the matrix needs 0.25 ns and covers Spatz.
*   Making H1 1:8 by halving RedMulE doubles MFU (33 % -> 58 %) but makes the kernel 14 % slower (measured). The low
    utilization is mostly the denominator: H1 has twice the matrix peak this kernel can feed.
*   Making H1 1:8 by doubling Spatz FPUs (and VLSU ports) makes it only 3 % faster (measured): Spatz time is bound by
    per-row instruction overhead, not FPU count. More vector FLOP/s will not fix it; shorter Spatz work per score
    element would (longer vectors per instruction, fewer passes over the score tile) (*inference*; kernel change, not
    tested).

**Are we not using the paper's mapping?** No (*measured*): we use its rule (group as large as the score matrix
allows, Br = Bc = 1024, async); the paper's exact setting on H1 (8 x 8, 128 x 128 slices) is 21 % slower than our
pick (8 x 4, 256 x 128); with the paper's 64 heads per group it is still 29.9 %. The one real mapping gap is
upstream `attn_auto` on H1 choosing collective mode (keys async on batch, not heads): 140 µs; our sweep already avoids it.

**Same-side HBM** would change nothing for this kernel (*inference*): the run moves 6.3 MB in 6.1 µs of 74 µs (8 %
of bandwidth per edge, measured), and H1 already has 2x the paper's HBM per busy group. No run made.

**What 1:8 would change (summary).** By matrix: MFU 33 -> 58 %, time +14 % (measured). By vector: MFU 33 -> 34 %,
time -3 % (measured). Neither reaches the paper's 82 %; on the paper's own group shape our tree gives 58 % (measured),
and that residual gap is not explained by arch or mapping (§5 item 4).

**Labels and scope.** Wiki unchanged (an ingest of the paper is the owner's call); no constants changed; scratch
arch files and configs are only in the run folders.
