# SoftHier-VLA stage 1, last step: efficiency-technique reference (draft)

Status: draft, local only (2026-11-24). The last step of stage 1, after the baseline. It is the
starting reference for a collection of efficiency techniques applied to SmolVLA. Every technique is
discussed against the stage-1 baseline of each SmolVLA component on H1.

## Basis: stage-1 baseline per component (W1 `vlabench-3cam`, H1, label: estimate)

From [smolvla-op-graph.md](../analysis/smolvla-op-graph.md) after `dcd221d` (expert GEMMs on the
full mesh). These are kernel sums with no overlap, and every kernel starts and ends in HBM.

| component | time per call | note |
| --- | ---: | --- |
| vision encoder (3 cameras) | 14.69 ms | compute-bound |
| connector + VLM prefill | 3.18 ms | once per call; produces the KV cache |
| action expert, 10 flow steps | 11.13 ms | 1.10 ms per step; weight-streaming at M = 50 |
| **total** | **28.99 ms** | 34.5 Hz if one call must fit in one control tick |

Test-environment control rate: about 20 Hz (LIBERO 20 Hz; VLABench 10 Hz).

## Technique families to study

Level names follow the wiki glossary (S2+S1 = the VLA; S0 = the controller below it).

### S2+S1: inside one policy call
1. **Asynchrony between components.** Overlap the video encoder, the prefill and the action expert.
   The first instance, V-AEFusion-style stale flow steps, is analysed in
   [async-vlm-expert-overlap.md](../analysis/async-vlm-expert-overlap.md), with figures in
   [async-overlap-timeline.html](../analysis/async-overlap-timeline.html). Still open:
   encoder/prefill pipelining across cameras and layers.
2. **Fewer or skipped action-expert iterations.** DP-Cache step reuse (analysed in the same doc),
   fewer flow steps, consistency/distilled heads, streaming decoding (FlashVLA-style).
3. **More, after paper reads**: token pruning or caching (VLA-Cache, LightVLA), layer skipping or
   early exit (DeeR-VLA, DySL-VLA). These sources were removed from the wiki on 2026-10-14
   (wiki commit `05bb9ca`); restore them before using them.

### S2+S1 + S0: across calls, with the controller
1. **RTC-like trade-off between latency and success rate**: chunk inpainting, overlap percentage,
   replan interval (KAIST overlap sweep, RTC).
2. **More, after paper reads**: execution overlap (SmolVLA async inference), dual-system rates.

## First results (estimate; details in the analysis doc)

| technique | per call | vs 28.99 ms |
| --- | ---: | ---: |
| DP-Cache (4 of 10 steps reused, calibrated to pi0) | 24.58 ms | 1.18x |
| Overlap, ideal (upper bound) | 23.47 ms | 1.24x |
| Overlap, 8-cluster split | 26.30 ms | 1.10x |
| Overlap, 16-cluster split | 29.43 ms | 0.985x |
| Overlap ideal + DP-Cache | 21.27 ms | 1.36x |

- At 10 and 20 Hz every variant already fits in one control tick, so the controller sees little
  change. The gains matter for the highest feasible control rate and for the time freed on the chip.
- A real split needs two kernel features first: a group origin offset in SummaGEMM and FlatAttention,
  and a limit on how many groups FlatAttention uses.

## Open items
- Measure the VLM kernels on 56 and 48 clusters, after the kernel features above exist.
- Read the papers behind each family and add each technique as a row, with its effect on the
  per-component baseline.
- No source measures SmolVLA's accuracy under any of these techniques.
