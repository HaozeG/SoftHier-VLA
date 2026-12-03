# SoftHier-VLA stage 1: kernel mapping on a cluster region (design definition)

*   **Author:** Haoze (with Claude)
*   **Status:** Definition, decisions D1-D7 taken (owner, 2026-12-02); detailed plan in §9, for owner review.
*   **Date:** 2026-12-01
*   **Builds on:** [`stage1-spec.md`](stage1-spec.md) (H1, W1, kernels, measurement protocol) and the wiki
    decision `softhier_vla_wiki/memories/decisions/2026-11-25-stage1-baseline-upstream-deployment-plan.md`
    (the stage-1 baseline).
*   **Research question:** [RQ3, dividing the mesh by model stage](../research-plan/rq/rq3-mesh-partitioning.md).

Labels follow the wiki's: `measured`, `estimate`, `inference`. Every constraint in §4 was read from code
(`inference`) and is not yet confirmed by a run unless it says so.

--------------------------------------------------------------------------------

## 1. Goal

Stage 1 continues with the **kernel mapping strategy**: improve the functions that choose a kernel
setting for an operator (the "opt functions"), now for an operator that runs on a **rectangular region
of the cluster mesh** whose size is a parameter, instead of on the whole 8 x 8 mesh.

In scope (owner, 2026-12-01):

| Item | In scope |
| --- | --- |
| Region size | configurable width and height, any size up to the chip |
| Operators | GEMM (SummaGEMM), attention (FlatAttention) and the row kernels (RMSNorm, LayerNorm, Activation, Eltwise, RoPE): every kernel of the composed call (owner, 2026-12-01) |
| Stage-1 baseline (`h1_plan`) | unchanged; the new opt functions form a new plan next to it (§3) |

Why: RQ3 asks whether a region per model stage (vision, prefix, expert, later S0) beats whole-mesh
execution. That needs, for each GEMM and attention shape, the best time on a region of a given size,
which today's opt functions cannot produce: they assume all 64 clusters (§4). The row kernels are in
scope too, so that a stage composed on a region uses only kernels that ran on that region, in the
deployment plan's HBM layout, with no layout change between operators (owner, 2026-12-01).

**Layout invariant.** The region changes which clusters compute, not how a tensor is stored: every
kernel on every region reads and writes HBM in the deployment plan's layout (one address, shape and view
per tensor, head-major where the plan says so). A composed stage therefore needs no copy or layout
operator, whatever regions its operators ran on.

--------------------------------------------------------------------------------

## 2. Terms

The owner's request says "M x N tiles". In this repo M, N, K already name GEMM dimensions, so this
document names the region by its cluster counts instead.
Terms of the existing plans (setting names, Nosplit / splitN / splitK, head-major, `_zto` / `_xfrom`,
f_pad / f_occ / f_rest) are defined in the Glossary of [`kernel-mapping-h1.md`](../analysis/kernel-mapping-h1.md);
the table below adds only what the region needs.

| Term | Meaning |
| --- | --- |
| chip mesh | all clusters of the arch: `X x Y` (H1: 8 x 8; `arch_h1.py:27-28`). Cluster (x, y), x grows east, y grows north. West HBM edge at x = 0 (one channel per row), south HBM edge at y = 0 (one channel per column) on H1 (`hbm_chan_placement = [8,0,0,8]`, one controller per edge). |
| region `R = (x0, y0, Rx, Ry)` | the clusters `x0 <= x < x0 + Rx`, `y0 <= y < y0 + Ry` an operator may use. `Rx x Ry` is the owner's "M x N". Clusters outside R are idle during the operator, or run another operator (execution mode, §6 D1). |
| region-relative position | `(x - x0, y - y0)`: the position a kernel must use for group ids, loaders and masks once it runs inside R. |
| group | as in SummaGEMM and FlatAttention: a `gx x gy` block of clusters that computes one output block (SUMMA group) or one KV head's attention. |
| row rank | the row kernels' cluster order: cluster rank `((x + y) % X) * Y + y` takes token rows `rank, rank + X*Y, ...`. On a region it becomes the same formula on region-relative positions with `Rx, Ry`. |
| opt function | a function `opt(op shape, R, arch) -> candidate settings` that proposes kernel settings (tile, group shape, group count, strategy; for attention sx, sy, Br, Bc; for row kernels rows per block and the Eltwise pipeline switch). Today: `gemm_upstream.opt`, `upstream_rules.attn_opt` (upstream's rules), `plan_sweep.gemm_cands` / `attn_cands` / `row_cands` (our sweep; row kernels run at default parameters in the baseline). |
| plan | as on [`kernel-mapping-h1.md`](../analysis/kernel-mapping-h1.md): one kernel-mapping strategy with its own driver, its own runs, its own `constants.yaml` group and its own explorer bundle. |

```text
 y
 7 +---+---+---+---+---+---+---+---+
   |   |   |   |   |   |   |   |   |      chip mesh X x Y = 8 x 8 (H1)
   +---+---+---+---+---+---+---+---+
   |   |   | R | R | R | R |   |   |      region R = (x0=2, y0=3, Rx=4, Ry=2)
   +---+---+---+---+---+---+---+---+      one operator runs inside R;
 3 |   |   | R | R | R | R |   |   |      groups, loaders, masks and
   +---+---+---+---+---+---+---+---+      barriers stay inside R
   |   |   |   |   |   |   |   |   |
   +---+---+---+---+---+---+---+---+
 0 |   |   |   |   |   |   |   |   |
   +---+---+---+---+---+---+---+---+
   0 ^         HBM south edge (W, K/V loads)              x -->
     HBM west edge (X, Q loads)
```

--------------------------------------------------------------------------------

## 3. Groundwork: tensor layout plan and kernel selection

**Summary.** Mapping an operator onto a region means choosing a kernel setting, and that choice is
coupled to the **tensor layout plan**: where each tensor lives in HBM, in which view (row-major or
head-major) and with how much padding. Upstream and stage 1 already decided this coupling once, for the
whole mesh. This section names the coupled quantities (§3.1), the decisions the region plan builds on (§3.2),
what a region adds (§3.3) and the relation to the baseline (§3.4). The
general problem (layout selection with conversion costs) is in the wiki note
`softhier_vla_wiki/knowledge/tensor-layout-selection.md`.

```text
 layout plan (per tensor)              kernel setting (per operator)
 +-------------------------+           +-----------------------------+
 | HBM edge (space A / B)  |<--------->| loader edge, `_p` placement |
 | view: row / head-major  |<--------->| GEMM RESHA_Z_TO / X_FROM,   |
 |                         |           |   tile <= chunk (64)        |
 | rows per head (padding) |<--------->| attention Br, sy; GEMM M    |
 | transposed (X^T, Z^T)   |<--------->| transposed GEMM variants    |
 +-------------------------+           +-----------------------------+
              ^                                      ^
              |      new in this design: region R    |
              +---- (legal groups, edge distance) ---+
```

### 3.1 Coupled quantities

| Layout attribute | Kernel parameter it constrains | Where decided |
| --- | --- | --- |
| HBM edge of each tensor | which edge each loader reads and writes (`HBM_PLACE`, `_p` suffix) | `deploy_plan.py` `Plan`, spaces A/B |
| head-major view `(head, rows, d)` | GEMM reshape option and its chunk (d = 64): GEMM tile <= 64 on reshaped products | decision 2026-11-25 |
| rows per head (padding) | attention `Br` (multiple of `sy * tile`), GEMM padded M of every product that writes or reads the tensor, RoPE and residual rows | `deploy_plan.py:15-16, 73-120`: padding follows the attention setting |
| transposed storage | transposed GEMM settings | dropped (decision 2026-11-25) |
| RoPE pair order | none at run time: absorbed into W_q, W_k by an offline column permutation | decision 2026-11-25 |

In the wiki note's terms: on SoftHier a layout mismatch is **absorbed** by a kernel option where one
exists (the GEMM reshape options, like a BLAS transpose flag) and would otherwise be a **materialized**
copy, which no plan here contains.

### 3.2 Decisions this design builds on

Each decision is described where it was made; this table only says what it requires of the region
plan. The results of each existing plan (per-kernel picks, composed times, MFU) are in
[`kernel-mapping-h1.md`](../analysis/kernel-mapping-h1.md) and the wiki status entry
`stage-1-kernel-baseline-on-h1-smolvla`; the upstream flow is in the wiki patch log
`gvsoc-soft-hier-je` (JE10-JE14).

| ID | Decision | Made in | What the region plan must respect |
| --- | --- | --- | --- |
| U1-U4 | upstream's deployment plan: one address per tensor, spaces A/B on two edges, head-major through GEMM reshapes, RoPE and residual add in place | gvsoc `soft_hier_je` `4610405`; adopted by the wiki decision `2026-11-25-stage1-baseline-upstream-deployment-plan` | the layout plan is input, not output (§1 invariant) |
| U5 | upstream chooses kernel settings after the layout (tile 128, reshape asserts checked afterwards) | `softhier_engine.py:129-190` | the region plan instead filters candidates by the layout's constraints before ranking (as `plan_runs.fit` does today) |
| P1 | recorded fixes: reshaped GEMMs tile <= 64, attention padded to what `attn_opt` accepts, `Br / sy` multiple of 64 | same wiki decision | the same constraints on every region |
| P2 | transposed GEMM settings dropped; RoPE pairs by offline W_q/W_k permutation | same wiki decision | no transposed candidates |
| P3 | head padding is a plan variable, searched jointly with kernel settings over the whole graph | `deploy_plan.py`, `plan_sweep.combos` | the joint search sees each operator's region (§3.3) |
| P4 | placement within an edge does not matter; code placement moves times by about 3 % | stage1-spec §4.3 items 3 and 8 | edge distance, not channel, is the placement term (C8) |
| P5 | expert self-attention KV concat not modelled, as upstream | wiki decision `2026-12-02-w1-plan-no-expert-kv-concat` (wiki branch `worktree-wiki-soft-hier-je`, not yet on wiki main) | no concat operator in the region plan |
| U7 | composed time = sum of standalone kernel runs | wiki patch log JE10 | region times compose the same way under D1 (a) |

### 3.3 What a region adds

*   **Layout stays fixed** (§1 invariant): the region changes no tensor's edge, view or padding, so the
    decisions in §3.2 hold on every region.
*   **The coupling gains a third side.** The region restricts the legal kernel settings (groups must
    fit and align, C1-C3) and changes the cost of a layout choice: a region away from a tensor's HBM edge
    pays NoC hops to reach it (C8). The same placement can suit one region and not another.
*   **Padding interacts with region size.** Attention `Br = sy * tile` and the head rounds both depend
    on the group shape the region allows (C9), and the padding chosen for attention sets M for the
    GEMMs on other regions. P3's joint search therefore has to see the region of each operator.

### 3.4 Relation to the stage-1 baseline

*   The baseline stays as decided on 2026-11-25: upstream's `opt()` and `attn_auto` rules on the whole
    mesh (`h1_plan`, 39.2 ms composed on W1, `estimate`). This work does not change
    `gemm_upstream.opt`, `upstream_rules.attn_opt` or their runs.
*   The region-aware opt functions are **a new plan** (working name `h1_region`), added at the
    extension point `kernel-mapping-h1.md` already describes: own driver, own `constants.yaml` group,
    own explorer bundle. Upstream's rules stay one of its seed candidates, as in `plan_sweep.py`.
*   **Regression invariant:** with `R = (0, 0, 8, 8)` the new plan must reach at least the
    plan-constrained sweep's picks (`h1_psweep`) on every key. 8 x 8 is not swept again (D6): the
    check is that the patched kernels reproduce the recorded cycle counts of the `h1_psweep` picks at
    `R = (0, 0, 8, 8)` (as `reproduce.py` does for the baseline).
*   The layout plan (`deploy_plan.Plan`: HBM spaces, head-major reshapes, head padding) stays as is
    for this design (D5).

--------------------------------------------------------------------------------

## 4. What the current code assumes (constraints found)

Read from code at `third_party/softhier-kernels` `3a24d2c` and `infra/` on `main` `c7ddfe7`
(`inference` unless marked).

| # | Constraint | Where | Effect on a region |
| --- | --- | --- | --- |
| C1 | Group ids are numbered over the whole chip: `grid_x_num = X / gx`, `id = grid_x_num * (y / gy) + x / gx`; a cluster is active when `id < groups`. | `flex_group_barrier.h:63-69`, `SummaGEMM.h:134-138`, `FlatAttentionUtil.h:206+` | The active groups are always the first ones in chip row-major order. A region narrower than the chip, or not starting at (0, 0), cannot be expressed. `gemm_submesh_sweep.py` worked around this with full-width row bands (rows 0..R-1). |
| C2 | Group dims must be powers of two (`grid_sync_group_init` returns an invalid grid otherwise). | `flex_group_barrier.h:57-61` | Regions with an odd or non-power-of-two side are tiled by power-of-two groups with clusters left over, or need a kernel change. |
| C3 | Multicast masks are bit masks on cluster coordinates: in-group `~(g - 1)`, the other axis `X - 1` or `Y - 1`. | `SummaGEMM.h:254-255, 277-278`; `FlatAttentionUtil.h:404-446`; `flex_runtime.h:200-203` | A group must sit on a power-of-two-aligned coordinate block, so a region origin probably has to be a multiple of the group dims. How the GVSoC NoC decodes the masks is **not verified** yet. |
| C4 | splitK reduction mask is `~wakeup_row/col_mask`: it spans the same in-group position in every group of the chip. | `SummaGEMM.h:390-400` | splitK is wrong when fewer than 64 clusters are active (`wrong_runs.py` rule, `measured` on H1). Inside a region it must be confined or splitK excluded. |
| C5 | GEMM runs with `N_iter >= 3` give wrong results. | `wrong_runs.py` (`measured` on H1) | Small regions need more N steps per group, so this limit is hit more often. |
| C6 | X is stepped along M by `summa_group_x` instead of `summa_group_y`. | `SummaGEMM.h:165` | Non-square groups with `M_iter > 1` are wrong; rectangular regions make non-square groups the common case. |
| C7 | Global barriers and timing span the chip: `flex_global_barrier_xy()` before and after a run; cluster 0 starts and stops the timer. | `SummaGEMM.h:189, 453, 522`; `FlatAttention.h:63-101` | Fine for one operator at a time with the rest idle; wrong for concurrent operators in disjoint regions (§6 D1). |
| C8 | Diagonal loaders: X (or Q) from the west edge, W (or K, V) from the south edge, chosen by in-group position. | `SummaGEMM.h:139-140`, loads at `:240-280` | Each edge controller XOR-scrambles a tensor over all 8 of its channels (stage1-spec §4.3 item 3), so a region at (0, 0) still addresses every channel of both edges; what a small region may lose is NoC link capacity into the edge (128 GB/s per link per direction), not channels. Not verified; the windowed per-edge byte counts (§6 D4 metric work) will show it. The cost model (`kernel_model.gemm_ns`) has no region term. |
| C9 | Attention row tile `Br / sy = 96` fails the output check; head coverage needs `hkv <= G` or `hkv % G == 0` with `G = 64 / (sx * sy)`. | `upstream_rules.attn_opt` (`measured` failures, F37) | The 64 must become the region's cluster count; small regions make head rounds the main time term. |
| C10 | Python opt functions hard-code the mesh: `MESH = 8` (square groups only), `MESH = (8, 8)`, `MESH = 64`. | `gemm_sweep.py:39`, `upstream_rules.py:13`, `trace_summary.py:24`, `wrong_runs.py:18`, `plan_sweep.py:195` | Every opt and analysis helper needs the region as an argument. |
| C11 | Row kernels spread token rows over the whole chip: rank `((x + y) % X) * Y + y`, stride `ARCH_NUM_CLUSTER`. | `RMSNorm.h:41,116`, `LayerNorm.h:77,151`, `Activation.h:64,178`, `Eltwise.h:86-88,166-203,303,421`, `RoPE.h:67,167` | A row kernel always uses all 64 clusters. On a region the rank and stride must use `Rx, Ry` and region-relative positions; the formula stays a one-to-one order for any `Rx, Ry` (each row y' permutes x'). Each row is read and written whole in HBM, so the HBM layout does not depend on the rank. |

--------------------------------------------------------------------------------

## 5. Mapping method: today and alternatives

**Summary.** The opt functions today combine a deterministic analytical model with candidate
enumeration and simulation: the model only ranks candidates, a GVSoC run decides. No solver (ILP,
constraint, polyhedral) is used. The problem splits into two levels. L1 picks one operator's setting on
a given region. L2 assigns operators to regions over time. For L1 the search space is small and the
limit is the model's accuracy, so the proposal keeps model-guided search and improves the model. Solvers
fit L2, which only becomes a real problem once operators run concurrently (later than D1 (a)). This section gives
the input to D4; §5.1 describes today's method, §5.2 the alternatives, §5.3 the two levels, §5.4 the
model work, §5.5 a first evaluation.

### 5.1 Today's method

How each existing plan chooses its settings is described in
[`kernel-mapping-h1.md`](../analysis/kernel-mapping-h1.md) ("How each plan maps its kernels"), the
model and its validation in [`cost-model-h1.md`](../analysis/cost-model-h1.md) (§3, §5, §6). In
short: upstream uses fixed rules; the plan-constrained sweep enumerates candidates, filters them by
rules, ranks GEMMs with `kernel_model.gemm_ns` (attention by padded work per active cluster, no time
model), simulates the top N and keeps the fastest run that passes the output check.

Two facts from those pages shape this design:

*   **Search is cheap, simulation is expensive.** A GEMM shape has a few thousand candidates (3,090 to
    6,450 on three W1 shapes, counted 2026-12-01) and the model is closed-form; every simulated
    candidate costs a build and a GVSoC run. A better search algorithm saves nothing at L1.
*   **The model lacks the terms a region changes** (`cost-model-h1.md` §6): NoC and synchronisation
    (more N steps per group on a small region), HBM reach by region shape (C8), attention (no model;
    head rounds, C9), row kernels. Correctness (C4, C5) is not modelled either; only the output check
    removes wrong settings.

### 5.2 Alternatives

Methods and works below are from background knowledge, **not yet in the wiki** except where marked
(titles listed in `knowledge/dataflow-hw-paper-map.md`); venues are to be checked when ingested.

| Method | Examples | How it maps | Strength | Weakness for this problem |
| --- | --- | --- | --- | --- |
| (a) rules, closed form | upstream `opt()`, `attn_auto` | formula from shape to setting | instant, explainable | no cost comparison; must be rewritten for each region shape; measured slower than the sweep (`kernel-mapping-h1.md`) |
| (b) analytical model + enumeration or pruned search | Timeloop mapper (ISPASS 2019), MAESTRO (MICRO 2019), ZigZag / LOMA, Soter (ISCA 2024, paper map) | define the mapping space, score every point with a model, simulate a few | simple; any constraint is a filter; the simulator stays the judge | only as good as the model; full enumeration stops scaling when spaces multiply |
| (c) MIP / ILP | CoSA (ISCA 2021) | tiling, spatial split and loop order as integer variables; objective made linear (log form) | optimum of the stated model; scales to large joint spaces | ceil, max, powers of two and block rounding must be linearised, which bends the model; per-operator space here is small enough to enumerate |
| (d) constraint solving (CP-SAT, SMT) | OR-Tools CP-SAT, MiniZinc, Z3 | discrete variables with logical constraints; optimise or find feasible | expresses legality directly (power of two, alignment, L1, non-overlapping rectangles, the C4-C6 limits); rectangle packing is a standard CP problem | objective needs a model in solver form; solve time grows with joint scheduling |
| (e) polyhedral | Pluto (PLDI 2008), Tiramisu (CGO 2019), PolySA / AutoSA (systolic arrays on FPGA), MLIR affine | transform affine loop nests (tiling, skewing, space-time mapping) and **generate code** | exact dependence analysis; generates new kernels | our kernels are hand-written templates with parameters, not loop nests to transform; fits only when the toolchain generates or fuses kernels (project goal 1) |
| (f) learned or black-box search | AutoTVM (NeurIPS 2018), Ansor (OSDI 2020), GAMMA (genetic), Mind Mappings (ASPLOS 2021), MapZero (ISCA 2023, paper map), Bayesian optimisation | sample settings, learn a cost model or a policy from simulated runs | no hand model needed; adapts to effects the model misses | needs many simulator runs; little gain on spaces of a few thousand points; the useful part is calibrating our model with run data |

### 5.3 Two levels

```text
 L2: operators -> regions over time       (RQ3; later)
     variables: region of each operator or stage, start time
     constraints: disjoint regions at any time, dependencies,
                  shared HBM edges
     method: (d) or (c), coefficients from the L1 table
        ^
        | time(op, Rx x Ry)  for every op and region size
        |
 L1: one operator on one region            (this design, D1 (a))
     candidates (enumerate) -> filter (legality, C2-C9)
       -> model rank -> simulate top N -> output check -> pick
     method: (b); model improved with run data (5.4)
```

*   **L1** has a few thousand candidates per operator and region size. Enumeration covers it; the work
    is the model (§5.4), the legality filters (C2 to C9) and the simulator runs.
*   **L2** (not in this design, D4) multiplies region sizes, positions, start times and dependencies, which enumeration does not
    cover. Under D1 (a) it is nearly trivial: with one operator at a time, the idle clusters do no other
    work, so a region only pays off when it is faster than the whole mesh for that operator (possible
    for small operators with high synchronisation cost, not checked). L2 matters once operators share the chip (stages
    pipelined across calls, S0 next to the VLA). Its coefficients are the L1 table; contention between
    regions is not in that table, and the owner's first assumption is that there is none (D6).
*   Polyhedral (e) belongs to neither level today; it becomes relevant when kernels are generated or
    fused instead of parameterised.

### 5.4 Model work for L1 (proposal)

| Item | Why | Data |
| --- | --- | --- |
| per-step synchronisation and NoC terms for SummaGEMM, splitK reduction fitted (today 300 ns guessed) | largest error (M = 50, up to 13.1x) and the term small regions grow | traces of the checked runs (`traces_h1.csv`) |
| region-shape HBM term: NoC link capacity from a `Rx x Ry` region at origin (0, 0) into each HBM edge | C8; edge distance not needed while the origin is fixed (D5, D6) | the region runs themselves |
| FlatAttention model: RedMulE calls of score and output products, Spatz softmax, NoC row reductions, head rounds | attention has no time model; head rounds dominate on small regions (C9) | `attn_sweep_h1.csv`, plan runs |
| correctness as filters, not model terms | C4, C5, C9 are known failure patterns | `wrong_runs.py` rules |

### 5.5 First evaluation (proposal)

| Question | Check | Cost |
| --- | --- | --- |
| Is model-guided L1 good enough on regions? | for a few shapes per stage and 2-3 region sizes, simulate every legal candidate and compare with the model's top N (first-choice gap, rank correlation) | simulator runs only; sets N for the full sweep |
| Does the improved model rank better? | the §5 validation of `cost-model-h1.md` repeated with the new terms, on full mesh and regions | none beyond the runs above |
| Is L2 worth a solver? | a small CP-SAT or ILP prototype on W1's stage-level table (vision, prefix, expert x region sizes) against enumeration of stage splits | Python only, no runs; later, with L2 |

The prototype and the literature ingest (CoSA, Timeloop, AutoSA, Soter) are optional and wait for the
owner.

### 5.6 Model structure: per-kernel models or one engine (candidate, not decided)

The S5 model shares its primitives across kernels (DMA load `ld`, multicast `bc`, reduction, RedMulE
call time, HBM edge rate) but the schedule (which primitive runs in which loop, what overlaps, where
the barriers are) is hard-coded per kernel in `gemm_ns` and `attn_ns`, and the fitted constants
(`c_k`, `c_mn`, `c_it`, ...) absorb each kernel's code. Every kernel change (splitK race fix R-C5b
added `c_mn,red`) and every arch change (H1b) needs a refit, and every new kernel (fused row kernels,
MLIR-generated kernels, goal 1) needs a new hand-written model.

| Option | What is shared | What each kernel supplies | Cost |
| --- | --- | --- | --- |
| (i) keep per-kernel models (today) | primitive costs | a model function plus fitted constants | refit per kernel change and per arch |
| (ii) one engine plus a schedule description per kernel, as TileSight (arXiv 2607.22432) | primitive costs calibrated by microbenchmarks (barrier cost vs participating clusters, DMA issue, multicast, RedMulE call, Spatz op rates), an overlap rule (per-resource times, dependencies, prologue / steady state / epilogue) | loop structure, primitives per step, sync points, resident buffers | engine work; microbenchmarks per arch; no per-kernel fit |
| (iii) learned model over program features | nothing hand-written | nothing | many simulator runs per arch; little gain on spaces of a few thousand points (§5.2 (f)) |

The H1b refit under D10 is the first evidence: the closer the calibrated variant's regret is to the
all-fitted variant's, the more of the model (ii) can carry without fitting. To be discussed with the
H1b results.

--------------------------------------------------------------------------------

## 6. Decisions (owner, 2026-12-02)

| ID | Question | Decision | Consequence for this design |
| --- | --- | --- | --- |
| D1 | Execution mode | **(a)**: one operator at a time inside R, the other clusters idle. Concurrent operators in disjoint regions are later; when they come, no contention between them is assumed at first (D6). | kernels keep the chip-wide barrier and timer (C7 unchanged); region times compose as sums (U7) |
| D2 | Region shapes | **power-of-two sides only**: `Rx, Ry` in {1, 2, 4, 8} | with the origin at (0, 0) (D6), every power-of-two group fits on aligned coordinates, so C2 and C3 need no kernel change beyond C1 |
| D3 | Kernel limits | **fix the kernels first**. Where a kernel limit still restricts the region configuration or the opt functions, record it and report it (§6.1) | C1, C4, C6, C11 are kernel fixes; C5 and C9 are fixed if their cause is found, otherwise recorded as opt constraints |
| D4 | Mapping method | **analytical model as the cost model**: it ranks the candidates, the simulator runs the top N, the output check decides (§5, method (b)) | §5.4's model work is part of the plan; solvers (L2) are not |
| D5 | HBM placement | **keep the plan's spaces** (A west, B south); evaluation starts from one region origin, (0, 0) | every region touches both HBM edges; the edge-distance term of C8 is not needed yet, the link-capacity term is |
| D6 | Regions to measure | **not 8 x 8** (measured already: `h1_psweep` is the 8 x 8 reference); **origin fixed at (0, 0)**; **no contention** between concurrent kernels assumed | region set = all power-of-two shapes except 8 x 8: 15 shapes from 8 x 4 down to 1 x 1; the detailed plan may trim it |
| D7 | Row-kernel settings | **default parameters**: row-kernel tuning is not a goal now, since kernel fusion may later remove many row kernels as separate calls | row kernels get the region rewrite (C11) and are measured at default parameters; no row-kernel model or sweep |
| D7a | Eltwise schedule (owner, 2026-12-02) | **keep both candidates**, default and pipelined (`ELT_PIPELINE`): a schedule switch, not tuning | `row_default_cands` returns both for Eltwise (about 10 extra runs per region); the 8 x 8 reference stays `h1_psweep` (32.7 ms) |
| D8 | Metrics shown next to latency (owner, 2026-12-02) | **drop `BWU_unique`**: unique bytes (each tensor moved once) is a bound no kernel reaches, so its utilization has no reference value. Show the operator's properties from the algorithm and model instead, **arithmetic intensity (FLOP per byte), activation size and weight size**, together with the hardware utilizations measured on the run, **MFU and `BWU_traffic` per edge** | step S0b (§9.1), done later; re-read factor and the per-edge floor are reviewed in the same step |
| D9 | Peak used for utilization on a region (owner, 2026-12-03) | **MFU against the mapped region's peak** (`Rx x Ry` clusters): regions of a tile-based chip are physically separate, so compute utilization belongs to the region the op is mapped to. **BWU_traffic against the chip's HBM edge peaks** (8 channels per edge): HBM is shared by all regions, so bandwidth utilization is reported globally. | other peaks (MFU against the chip, BWU against the region's reachable edge bandwidth) not shown |
| D10 | Cost-model calibration and regression check (owner, 2026-12-03) | **Calibrate measurable terms, fit only overheads**: DMA, multicast and reduction latencies, RedMulE call overhead and the Spatz time per score element come from traces of the target arch; least squares sets only the pure overhead constants (`c_0`, `c_k`, `c_mn`, `c_mn,red`, `c_a`, `c_it`, `c_row`). **Regression check on every new arch or model change**: rerun the exhaustive pilot (S6 set) and report, per region and kernel class, the model's first-choice regret, best-of-top-N regret (N = 1..8), the W1-weighted regret Σ count·(t_chosen − t_best) / Σ count·t_best, and pairwise ranking accuracy within a key with ties below 7 % (code-placement noise M1), next to the previous arch's parameters applied unchanged (transfer baseline) | first applied to H1b (8 Spatz, no patch 0010); the regression check replaces fit-set statistics as the acceptance figure for a refit |

### 6.1 Kernel limits to record (D3)

Each limit found while fixing the kernels gets one row here and, once the kernel branch exists, an
entry in the wiki patch log `softhier-kernel-repo` (finding ID, change, upstream status).

| ID | Limit | Restricts | Status |
| --- | --- | --- | --- |
| L1 | region sides powers of two; origin a multiple of the side on each axis (multicast masks match coordinate bits, `floonoc_router.cpp` `check_target`) | region placement | in force (D2, D6); S3: all 15 region shapes at (0, 0), 10 kernel types pass; S1 also at (4, 4), (2, 4) |
| L2 | group dims powers of two and dividing the region sides | GEMM / attention group shapes | in force; filter in `region.gemm_fits` |
| L3 | splitK needs a power-of-two group count (asserted in `gemm_config.py`) | GEMM candidates | in force |
| L4 | FlatAttention async mode handles heads in pairs: each group's head count must be even, the last group's included | attention candidates | in force; filter `region.attn_legal` (S4b) |
| L5 | FlatAttention `Br / sy` must be a multiple of 4 | attention candidates | in force; filter `region.attn_legal` (S4b) |
| L6 | `12x1024x1024x64 async_s4x8_b1024x512` failed the output check at 8 x 8 | attention candidates | resolved by S1b (R-L7): now passes, 88314 ns |
| L7 | FlatAttention async failed the output check on every setting with `Tc = kv / Bc > 1` (set A `O = O*e` called with swapped arguments, `FlatAttention.h:1168`, upstream code) and with `sx = 1` (skipped row reductions also skipped their intra-cluster sync, race on `m`, `l`); first read as `sx < 8` in S6 | async attention | resolved by S1b (R-L7, R-L7b; kernel `bb971f7`, `c731835`): the 13 failing S6 settings and L6 pass; `Tc = 1` async builds byte-identical; no passing stage-1 async run had `Tc > 1` or `sx = 1` |
| M1 | timing moves with code placement: shifting `main` by 16 B moved RMSNorm 50x720 from 1594 to 1703 ns (+7 %) | comparing runs built from different binaries | measurement noise to account for in S2 and S7 |

--------------------------------------------------------------------------------

## 7. Files involved

### 7.1 Python: opt functions, drivers, cost model (`infra/`)

| File | Today | Change expected |
| --- | --- | --- |
| `infra/kernel-runs/gemm_sweep.py` | `MESH = 8`, square groups, `model_ns`, `write_cfg`, candidate generator | region argument; non-square groups; shared helpers stay the base for the new plan |
| `infra/kernel-runs/gemm_upstream.py` | upstream GEMM `opt()` port (baseline) | none to its rule; called as a seed with the region clamp |
| `infra/kernel-runs/gemm_smallm_sweep.py` | `write_cfg` with group spacing, `FIELDS` | region fields in the kernel config and CSV |
| `infra/kernel-runs/gemm_submesh_sweep.py` | row-band sub-mesh runs (prior art for C1) | superseded by region runs, or kept as a check |
| `infra/kernel-runs/plan_sweep.py` | `square_all`, `gemm_cands`, `attn_space`, `attn_cands`, `row_cands`, `pick` | template for the new driver; candidate generators take R |
| `infra/kernel-runs/plan_runs.py` | `fit`, `gemm_cands`, `fallback`, `other_cands` for the baseline | none (baseline); `fit` reused |
| `infra/kernel-runs/row_kernels.py` | row-kernel runs (RMSNorm, LayerNorm, Activation, Eltwise, RoPE) at default parameters | region fields in configs and CSV; default parameters on every region (D7) |
| new `infra/kernel-runs/hbm_bytes.py` (S0) | - | per-edge kernel HBM bytes from `run.log` DRAMSys counters minus `preload.h` preload and check reads; `results/hbm_bytes_h1.csv` |
| new `infra/kernel-runs/region_sweep.py` (working name) | - | the new plan's driver: per shape and region, candidates, runs, picks |
| `infra/kernel-runs/wrong_runs.py`, `trace_summary.py` | `MESH = 64` | active-cluster count from the region |
| `infra/kernel-runs/to_constants.py` | `plan_block` writes plan groups | a group per region plan |
| `infra/kernel-runs/arch/arch_h1.py` | H1 arch | none (D1 (a), D6) |
| `infra/kernel-runs/hbm_channel_count.py` | channels per edge | reused for the region's edge reach |
| `infra/workload-modeling/workload_modeling/upstream_rules.py` | `attn_opt`, `MESH = (8, 8)` | none to the baseline rule; mesh from the region when used as a seed |
| `infra/workload-modeling/workload_modeling/kernel_model.py` | `gemm_ns`, `block_fill`, `iterations` | region-shape bandwidth term (C8); attention head rounds per region |
| `infra/workload-modeling/workload_modeling/deploy_plan.py` | `Plan`: placement, reshapes, head padding | region field per run; spaces unchanged (D5) |
| `infra/workload-modeling/workload_modeling/smolvla_ops.py` | `PLAN_GROUPS`, `kernel_set` | the new plan's groups |
| `infra/workload-modeling/workload_modeling/kernel_explorer.py` | `MESH_X/Y`, `placement()`, plan bundles | region outline in the mesh view; a region bundle |
| `infra/workload-modeling/constants.yaml` | `h1_plan`, `h1_psweep` groups | new region plan groups |
| `infra/workload-modeling/tests/` | `test_deploy_plan.py`, `test_kernel_explorer.py` | tests for the region opt functions and the regression invariant (§3) |

### 7.2 Kernel source (`third_party/softhier-kernels`, a new kernel branch)

| File | Change expected |
| --- | --- |
| `soft_hier/flex_cluster_sdk/runtime/include/flex_group_barrier.h` (and `deeploy_include/` copy) | group grid over the region: origin, `grid_x_num` from `Rx`, region-relative ids (C1) |
| `soft_hier/flex_cluster_sdk/runtime/include/flex_runtime.h` (and `deeploy_include/` copy) | unchanged under D1 (a); region barrier and timer only when concurrent runs come |
| `implementation/sw/SummaGEMM/include/SummaGEMM.h` | region-relative position and activity; masks inside R; splitK reduction inside R (C4); M step by `summa_group_y` (C6) |
| `implementation/sw/SummaGEMM/main.c` | region parameters into `SummaGEMMInit` |
| `implementation/sw/FlatAttention/include/FlatAttentionUtil.h`, `FlatAttention.h`, `main.c` | the same for attention groups, masks and timer |
| `implementation/sw/RMSNorm/include/RMSNorm.h`, `LayerNorm/include/LayerNorm.h`, `Activation/include/Activation.h`, `Eltwise/include/Eltwise.h`, `RoPE/include/RoPE.h` and each `main.c` | row rank and stride over the region (C11); inactive clusters outside R skip the work; barrier and timer as for GEMM (C7) |
| `implementation/config/kernels/gemm.py`, `attn.py`, `norm.py`, `lnorm.py`, `acti.py`, `acti_gelu_siglip.py`, `elt.py`, `rope.py` | region fields (`x0, y0, Rx, Ry`) |
| `implementation/scripts/kernels/*_config.py` (gemm, attn, norm, lnorm, acti, elt, rope) | emit the region defines |
| `implementation/scripts/kernels/*_preload.py` (same kernels) | unchanged golden; output check on the whole output, which the region's clusters must now cover |
| `implementation/scripts/utils/hbm_layout.py` | unchanged (D5) |
| `soft_hier/flex_cluster/flex_mesh_noc.py`, NoC multicast model | read only, to verify the mask decoding (C3) |

### 7.3 Documents and wiki

| File | Change expected |
| --- | --- |
| `README.md` | progress-table row for this design |
| `docs/designs/stage1-spec.md` | pointer from §4.3 to this document |
| `docs/research-plan/rq/rq3-mesh-partitioning.md` | method and starting points; its `arch: stage1-256` header is stale (H1 is 8 x 8) |
| `docs/analysis/kernel-mapping-h1.md` (generated) | the region plan appears through `kernel_explorer.py` |
| wiki `memories/decisions/` | a decision once the owner approves §6; patch log entries for kernel fixes (C1, C4, C6) |

--------------------------------------------------------------------------------

## 8. Out of scope

*   Concurrent co-run of several operators (D1), and NoC contention between regions (D6).
*   Region origins other than (0, 0) and region-aware HBM placement (D5, D6).
*   Non-power-of-two region sides (D2).
*   Row-kernel tuning (D7) and kernel fusion.
*   L2 solvers (D4); changes to the stage-1 baseline, the deployment plan's spaces, and arches other
    than H1.

## 9. Detailed plan

**Summary.** Nine steps, S0 to S8. S0 adds HBM bandwidth metrics to the existing results, so every later
step reports MFU and bandwidth utilization next to latency. S1 to S3 make the kernels run on a region
and check them. S4 and S5 make the opt functions and the cost model take the region. S6 is a pilot
that sets the sweep size, S7 is the region sweep, S8 brings the results into constants, the explorer
and the wiki. Every step is one commit (or a few) on `submesh-mapping` (kernel source on a new
kernel branch), with a row in `LOG.md` (step id, commands, result, files, commit, what to inspect).

```text
 S0 metrics -----------------------------------+
 S1 kernels on R --> S2 8x8 check --> S3 smoke  |
                                         |      v
 S4 opt(op, R) ------------------------> S6 pilot --> S7 sweep --> S8
 S5 cost model (S0 bytes, S3 runs) ----->        (S8: integrate)
```

### 9.1 Steps

| Step | What | Files | Done when |
| --- | --- | --- | --- |
| S0 | **Bandwidth metrics on existing results.** Per run: kernel HBM bytes per edge = DRAMSys bytes per controller (`run.log`, Gb/s x Total Time; controllers 0-7 west, 8-15 south) minus the preload per edge (`preload.h`: every tensor's size and edge) minus the output-check reads (output and golden, valid region). Per kernel: `BWU_unique` = op-model unique bytes / (t x peak), `BWU_traffic` = measured bytes / (t x peak), re-read factor = traffic / unique, all per edge (peak per edge from `hbm_chan_placement`, 512 GB/s on H1) and total. Per-edge HBM floor as a new column; the existing roofline columns stay until the owner decides. | new `infra/kernel-runs/hbm_bytes.py` (parser, writes `results/hbm_bytes_h1.csv` keyed by run folder); `kernel_explorer.py` (columns, tooltips, glossary rows, checks); regenerated `kernel-mapping-h1.md`, explorer bundle | the subtraction is checked on one run per kernel type (7 kernels) against known traffic (arrays read or written once match their preload size within the counter resolution, ±0.005 Gb/s per controller, 1.5 to 40 kB per edge; broadcast operands such as bias, gamma/beta and RoPE positions are re-read once per cluster and reconcile with that count); appendix checks pass, including `x roofline x max(MFU, BWU_unique) = 1` per kernel and all 330 existing checks; no new simulator runs |
| S0b | **Metrics per D8** (owner, 2026-12-02; to be done later). Remove `BWU_unique` (total and per edge) from the page, tables and checks; add per kernel and per stage arithmetic intensity (FLOP / (activation + weight bytes), from the op model), activation size and weight size; keep MFU and `BWU_traffic` per edge as the hardware utilizations. Owner (2026-12-02): the `x roofline = 1 / max(MFU, BWU_unique)` check is removed with nothing in its place (identity checks of this kind carry no information), and the re-read factor and per-edge floor columns are removed; the existing "roofline bound / x roofline" columns (unique bytes at 1,024 GB/s) are removed too, with their tooltips and glossary rows. | `kernel_explorer.py`, template, tests; regenerated `kernel-mapping-h1.md` | the page shows AI, activation size, weight size, MFU and `BWU_traffic`; no `BWU_unique`, re-read factor, edge floor or roofline columns; remaining checks and `uv run pytest` pass |
| S1 | **Kernels on a region.** Region defines `REGION_X0, REGION_Y0, REGION_RX, REGION_RY` (origin (0, 0) in this design, D6, kept as parameters); default = whole chip, so existing configs build unchanged. Fixes: C1 (group grid over the region), C4 (splitK reduction inside the active groups), C6 (M step by `summa_group_y`), C11 (row rank and stride over the region); C5 and C9 investigated, fixed if the cause is found. | `softhier-kernels` new branch from `upstream-deployment-plan` (`3a24d2c`): files of §7.2; `run_kernel.sh` passes region fields | every kernel builds and passes its output check at the default region; each change has a row in the wiki patch log `softhier-kernel-repo` (finding ID) |
| S2 | **8 x 8 regression.** The patched kernels at `R = (0, 0, 8, 8)` rerun every pick of `h1_psweep` (and of `h1_plan`). | `reproduce.py` (or a variant for the plan picks) | every pick passes its output check; per pick the time delta is listed and attributed: identical binary (expected for row kernels, attention, square Nosplit GEMM), code placement (M1), or the splitK race fix R-C5b (S1 measured +7 to +10 % on two splitK picks). The rerun times become the 8 x 8 reference for the region plan (they replace 32.7 ms in S8's check) |
| S3 | **Region smoke and limits.** Each kernel type on every region of the set (§9.2), one shape per type. | small driver or `row_kernels.py` / sweep options with `--region` | every run passes its output check, or the failure is a row in §6.1 (limit, what it restricts) and reported to the owner |
| S4 | **Opt functions take R.** Candidate generators with `R` as argument: GEMM group shapes up to `Rx x Ry`, non-square groups allowed once C6 is fixed; attention with `G = Rx * Ry / (sx * sy)`; row kernels at default parameters (D7). Legality filters from C2-C9 and §6.1. Mesh constants (C10) replaced by the region. | `gemm_sweep.py`, `gemm_smallm_sweep.py`, `plan_sweep.py` (`gemm_cands`, `attn_space`, `attn_cands`), `upstream_rules.py` (seed only), `plan_runs.fit`, `wrong_runs.py`, `trace_summary.py`; tests in `infra/workload-modeling/tests/` | at `R = 8 x 8` the generators give the same candidates as today (test); for each region every candidate passes the filters |
| S4b | **Generator fixes found in S3** (before S6). (1) `region.SWITCH`: C4, C5, C6 filters off (fixed in S1, checked in S2 / S3). (2) `region.attn_heads_covered` and the async gate in `attn_space` follow the kernel's head split after R-C9b (ceil per group; async needs an even count in every group, L4); today 2x2, 1x4, 1x2 get no attention candidate for 5 KV heads. (3) `upstream_rules.attn_opt` stops halving at 1 (ZeroDivisionError on 4x1) or raises `ValueError`. (4) `ATTN_ROW_TILE` relaxed to L5 (`Br / sy` a multiple of 4) if the kernel allows it. (5) D7a: `row_default_cands` returns both Eltwise schedules. | `region.py`, `plan_sweep.py`, `upstream_rules.py`, tests | S4 fixture test updated with the intended changes only; every S3 region gets at least one attention candidate; tests pass |
| S5 | **Cost model with region terms.** S5a (full mesh) done; S5b: refit on the S2 reruns (R-C5b), then region terms from S3 runs (edge bandwidth a region reaches, reduction factor on the region's group grid, whether the fitted sync constants depend on group or region size). Fitted per-step synchronisation and NoC cost, splitK reduction step, HBM term from S0's measured bytes (re-reads, per edge), NoC link capacity into each edge for a region at (0, 0), and a FlatAttention model. | `kernel_model.py`, `cost_model_doc.py` (regenerates `cost-model-h1.md`) | the validation of `cost-model-h1.md` §5 repeated: rank correlation and first-choice gap on full-mesh runs no worse than today (0.84, 17 of 21), then on the S3 and S6 region runs |
| S6 | **Pilot.** 2 shapes per stage x 2 regions: every legal candidate simulated. | `region_sweep.py` (first version) | first-choice gap and rank correlation of the model per region; N for S7 fixed; wall time per run on regions measured (S3: 10-16 s a run on every region size, flat); also close the S3 gaps: async attention on a region (vision shape) and a Nosplit group spanning R |
| S1b | **Kernel fixes found in S6** (D3, before S7). (1) L7: FlatAttention async with `sx < 8` (check chip-wide multicast masks in `flatasync_run` against the region / group block). (2) The config templates of the region branch end with `self.region_* = None`, which overrides the fields `apply_region_cfg` inserts when `KREPO` points at the branch (S6 hit it on two 8 x 4 runs). | kernel branch `region-mapping` | the failing S6 async settings pass on 4 x 4, 2 x 4, 8 x 4 and the 8 x 8 L6 case; default-region async picks keep their time (same binary where possible); a config written with `KREPO` set keeps its region |
| S4c | **Generator fixes found in S6.** `est_ns` of reshaped candidates and seeds (`plan_runs.fit`, `opt()`, `earlier_pick`) computed without the region and with the sweep's edges instead of the plan's `HBM_PLACE`; drivers that write configs (`region_smoke.py`, `region_sweep.py`) check the generated header for `REGION_RX/RY`. | `plan_runs.py`, `gemm_sweep.py`, drivers | `gemm_cands(..., region)` ranks reshaped keys with region and plan edges; tests pass |
| S7 | **Region sweep.** Per run key x region: model top N plus seeds (upstream's rule clamped to R, the 8 x 8 pick if legal), simulated, output check, fastest kept. Layout plan fixed (§1): the `h1_psweep` padding stays on every region. | `region_sweep.py`; `results/region_sweep_h1.csv`, picks per region | every key has a passing pick on every region of the set, or a §6.1 row says why not |
| S8 | **Integration.** Table time(op, region) and per-stage composed times per region into `constants.yaml` (new group per region, D1 (a) sums); explorer region bundle (region outline in the mesh view, BWU next to MFU); wiki status entry, wiki decision D1-D7 and BWU as a project term. | `to_constants.py`, `smolvla_ops.py`, `kernel_explorer.py`, `constants.yaml`; wiki | pages regenerated, checks pass; the composed W1 time at `R = 8 x 8` equals the S2 rerun of the `h1_psweep` picks |

### 9.2 Region set and run budget

Regions (D2, D6): `Rx, Ry` in {1, 2, 4, 8}, origin (0, 0), 8 x 8 excluded: 15 shapes. Proposal: run S7 in
two waves; the owner may trim.

| Wave | Regions | Why |
| --- | --- | --- |
| A | 8 x 4, 4 x 8, 4 x 4, 4 x 2, 2 x 2 | halving area from 32 to 4 clusters, plus one aspect-ratio pair |
| B | the other 10 (8 x 2, 2 x 8, 8 x 1, 1 x 8, 2 x 4, 4 x 1, 1 x 4, 2 x 1, 1 x 2, 1 x 1) | only if wave A shows the shape matters beyond area |

Run budget (`estimate`): W1 has 52 run keys (22 GEMM, 4 attention, 26 row kernels). With N = 4 for GEMM
and attention and 1 run per row kernel, one region needs about 22 x 4 + 4 x 4 + 26 = 130 runs. On 8 x 8
the 346 plan-sweep runs took 3.8 h serial (median 19 s, p90 80 s per run, from run-folder timestamps).
A smaller region simulates more cycles, so per-run wall time may grow; S6 measures it. Wave A: about
650 runs, roughly 4 to 15 h.

### 9.3 Labels and checks carried through

*   Kernel times and HBM bytes: `measured` (S0 bytes are DRAMSys counts minus preload and check reads,
    whose sizes come from the run's own `preload.h`). Utilizations, re-read factors and composed times:
    `estimate`. Model times: `estimate`.
*   Utilization metrics (MFU, `BWU_traffic`) diagnose which hardware limit a kernel sits under; they
    never rank settings. On a region they can rise while latency grows. Operator properties (arithmetic
    intensity, activation size, weight size) say what the algorithm needs (D8).
*   Every step's results go through the existing explorer checks; new checks are added in the step that
    adds the quantity.

--------------------------------------------------------------------------------

## 10. Next

Owner review of §9 (step order, region waves, N). Then S0, with `LOG.md` started on `submesh-mapping`.
