# Step log: stage-1 kernel mapping on a cluster region

Design: [docs/designs/stage1-submesh-mapping.md](docs/designs/stage1-submesh-mapping.md) (§9 = detailed plan).
Branch `submesh-mapping`; kernel source on its own kernel branch from S1. One row per step (and per failed
attempt). Orchestration: each step is executed by an Opus subagent (medium effort) and audited by the main
session before the next step starts.

| Step | 做了什么 / What | Commands | Result | Files | Commit | What to inspect |
| --- | --- | --- | --- | --- | --- | --- |
| plan | design definition + detailed plan (D1-D7 owner decisions 2026-12-02) | - | doc 定稿，待执行 | `docs/designs/stage1-submesh-mapping.md`, `README.md`, `LOG.md` | (this commit) | §6 decisions, §9 steps |
