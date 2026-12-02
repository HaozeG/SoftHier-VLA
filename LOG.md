# Step log: stage-1 kernel mapping on a cluster region

Design: [docs/designs/stage1-submesh-mapping.md](docs/designs/stage1-submesh-mapping.md) (§9 = detailed plan).
Branch `submesh-mapping`; kernel source on its own kernel branch from S1. One row per step (and per failed
attempt). Orchestration: each step is executed by an Opus subagent (medium effort) and audited by the main
session before the next step starts.

| Step | 做了什么 / What | Commands | Result | Files | Commit | What to inspect |
| --- | --- | --- | --- | --- | --- | --- |
| plan | design definition + detailed plan (D1-D7 owner decisions 2026-12-02) | - | doc 定稿，待执行 | `docs/designs/stage1-submesh-mapping.md`, `README.md`, `LOG.md` | (this commit) | §6 decisions, §9 steps |
| S0 | 从现有 run 的 DRAMSys counters 算 per-edge kernel HBM bytes（DRAMSys − preload − output-check reads），并在 kernel explorer 加 BWU_unique / BWU_traffic（per edge, total）、re-read、edge floor；utilization 只作诊断，不参与排序 | `python3 infra/kernel-runs/hbm_bytes.py --force`; `cd infra/workload-modeling && uv run python -m workload_modeling.build && uv run pytest` | 1,253 run folders：ok 1,130，missing log 122（全是 `traces/` 里 --trace-only 的 folder），no dramsys 1（一个 trace run）；136 个 pick 全部 ok。Validation（7 种 kernel，各一个 run）：只读一次/写一次的 edge 与 preload 大小一致，误差在 counter resolution 内（attn −0.11 %，addi −0.05 %，lnorm west −0.02 %，rmsnorm ≤ +0.39 % = +1.8 kB < res 2.4 kB，elt add +0.06 %，rope south +0.47 % < res）；超出部分是真实 re-read（elt bias / lnorm gamma+beta 每 cluster 读一次，rope P 4 B 按 64 B burst，GEMM X band 1.68x）。GEMM o_proj measured = model HBM bytes +0.17 %，prefix q_proj 1.06x model。Checks 330 → 635（新增 bwu 33、hbm >= 0 136、hbm >= unique 136），全过；pytest 59 passed | `infra/kernel-runs/hbm_bytes.py`, `results/hbm_bytes_h1.csv`, `kernel_explorer.py`, `templates/kernel_explorer.html`, `tests/test_kernel_explorer.py`, `docs/analysis/kernel-mapping-h1.md`, `infra/kernel-runs/README.md` | (this commit) | `kernel-mapping-h1.md` Matrix kernels / Row kernels 表的 BWU 列与 glossary；appendix `hbm >= unique`（tolerance = max(0.5 %, res_edge)，5 个 pick 只靠 resolution 过）；spec 的 row-kernel 0.2 % 规则需对 broadcast operand（bias、gamma/beta、RoPE P）开例外 |
