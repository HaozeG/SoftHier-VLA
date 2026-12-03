#!/usr/bin/env python3
"""W1 on H1: how much the deployment plan's tensor layout and HBM placement cost, as a bound (owner request).

Compares three constants groups composed over W1 (sum of count x measured ns, smolvla_ops.build):
  h1_kernels on STAGE1_LOWERING (fused expert qkv and gate/up; each kernel's inputs preloaded as it wants them,
             so layout, transposed GEMMs and placement are free: not a deployable plan),
  h1_psweep  on PLAN_LOWERING (deployment plan's layout and A/B placement kept, kernel knobs searched),
  h1_plan    on PLAN_LOWERING (upstream's selection rule).
The h1_kernels - h1_psweep gap is an upper bound on what any layout choice could recover; it is not reachable,
since neighbouring kernels' preferred layouts conflict. Per-op deltas are attributed to five categories by run key.

    w1_layout_bound.py            # print totals and categories, write results/w1_layout_bound_h1.csv
"""
import collections
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / "results/w1_layout_bound_h1.csv"
sys.path.insert(0, str(REPO / "infra/workload-modeling"))
from workload_modeling import constants as cst, smolvla_ops as so  # noqa: E402

WL = "vlabench-3cam"


def per_op(c, low, group):
    """(stage, op) -> (run key without group, count, count x ns)."""
    d = {}
    for r in so.build(c, WL, low):
        if r.op in so.HOST_OPS or (r.stage, r.op) in so.INCLUDED_IN:
            continue
        key = so.hand_kernel_key(r, group)
        if key is None:
            continue
        d[(r.stage, r.op)] = (key.split(".", 1)[1], r.count, float(c.get(key).value) * r.count)
    return d


def category(c, kk, pk):
    if kk == "-" or pk == "-":
        return "fused vs split (expert qkv, gate/up)"
    if re.search(r"_(zto|xfrom)", pk):
        return "GEMM head-major reshape (+placement)"
    if re.search(r"_p[A-Z]", pk):
        return "row kernel with HBM placement override"
    if pk.split(".", 1)[1] == kk.split(".", 1)[1]:
        return "same kernel and shape (placement, build or transposed GEMM)"
    return "different row kernel implementation"


def main():
    c = cst.load()
    K = per_op(c, so.STAGE1_LOWERING, "h1_kernels")
    P = per_op(c, so.PLAN_LOWERING, "h1_psweep")
    U = per_op(c, so.PLAN_LOWERING, "h1_plan")
    for name, d in (("h1_kernels", K), ("h1_psweep", P), ("h1_plan", U)):
        print(f"{name:10s} W1 {sum(v[2] for v in d.values()) / 1e6:.3f} ms")
    rows, cat = [], collections.defaultdict(float)
    for op in sorted(set(K) | set(P)):
        kv, pv = K.get(op, ("-", 0, 0.0)), P.get(op, ("-", 0, 0.0))
        kk = "-" if kv[0] == "-" else "h1_kernels." + kv[0]
        transposed = kk != "-" and "transposed" in c.get(kk).source
        cg = category(c, kv[0], pv[0])
        cat[cg] += pv[2] - kv[2]
        rows.append([op[0], op[1], kv[0], kv[1], round(kv[2]), int(transposed), pv[0], pv[1], round(pv[2]),
                     round(pv[2] - kv[2]), cg])
    for k, v in sorted(cat.items(), key=lambda x: -x[1]):
        print(f"  {k:60s} {v / 1e6:+.3f} ms")
    print(f"  {'total':60s} {sum(cat.values()) / 1e6:+.3f} ms")
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "op", "kernels_key", "kernels_count", "kernels_total_ns", "kernels_transposed",
                    "psweep_key", "psweep_count", "psweep_total_ns", "delta_ns", "category"])
        w.writerows(rows)
    print("wrote", OUT.relative_to(REPO))


if __name__ == "__main__":
    main()
