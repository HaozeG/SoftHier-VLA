"""Stage-1 baseline revised for the SummaGEMM splitK race fix (stage1-submesh-mapping.md, S2b).

The stage-1 run and pick CSVs stay as measured (history). This module reads the S2b overlay:
  results/baseline_s2b_h1.csv   per plan group (h1_plan, h1_plan_w1b, h1_psweep, h1_psweep_w1b) and run key: the
                                revised pick and time (infra/kernel-runs/baseline_s2b.py);
  results/region_regress_h1.csv and region_s2b_h1.csv   the fixed-kernel reruns (S2, S2b) by stage-1 run folder.
Readers: infra/kernel-runs/to_constants.py (constants), the kernel explorer and the region plan (pages).
"""

from __future__ import annotations

import csv
from pathlib import Path

RES = Path(__file__).resolve().parents[3] / "infra" / "kernel-runs" / "results"
OVERLAY = "baseline_s2b_h1.csv"
FIX_COMMIT = "c4f8bcc"
# group -> stage-1 pick file
PICK_FILES = {"h1_plan": "plan_pick_h1.csv", "h1_plan_w1b": "plan_pick_w1b_h1.csv",
              "h1_psweep": "plan_sweep_pick_w1_h1.csv", "h1_psweep_w1b": "plan_sweep_pick_w1b_h1.csv"}


def _rows(name: str) -> list[dict]:
    p = RES / name
    return list(csv.DictReader(p.open(newline=""))) if p.exists() else []


def revised() -> dict[str, dict[str, dict]]:
    """group -> run key -> overlay row; empty without the overlay file."""
    out: dict[str, dict[str, dict]] = {}
    for r in _rows(OVERLAY):
        out.setdefault(r["group"], {})[r["key"]] = r
    return out


def picks(group: str) -> list[dict]:
    """The group's pick rows (stage-1 pick file columns) with the revision applied: cand, time_ns, total_ns,
    run_dir (stage-1 run folder of the revised pick) and vid/source of the revised candidate; plus time_ns_stage1,
    cand_stage1, run_dir_fixed, kernel_commit, change, attribution."""
    rev = revised().get(group, {})
    out = []
    runs = None
    for p in _rows(PICK_FILES[group]):
        r = rev.get(p["key"])
        q = dict(p, time_ns_stage1=p["time_ns"], cand_stage1=p["cand"], run_dir_fixed="", kernel_commit="",
                 change="", attribution="")
        if r:
            assert r["cand_stage1"] == p["cand"] and int(r["ns_stage1"]) == int(p["time_ns"]), (group, p["key"])
            q.update(cand=r["cand"], time_ns=r["ns"], total_ns=str(int(r["ns"]) * int(p["count"])), run_dir=r["run_dir"],
                     run_dir_fixed=r["run_dir_fixed"], kernel_commit=r["kernel_commit"], change=r["change"],
                     attribution=r["attribution"])
            if r["change"] == "pick":
                # the revised candidate's own row (fix, source) from the stage-1 run CSVs
                if runs is None:
                    runs = {x["run_dir"]: x for x in _rows("plan_runs_h1.csv") + _rows("plan_sweep_h1.csv")}
                c = runs[r["run_dir"]]
                q.update(fix=c.get("fix", ""), **({"source": c.get("source", "")} if "source" in p else {}))
        out.append(q)
    return out


def fixed_runs() -> dict[str, dict]:
    """Stage-1 run folder -> its rerun on the fixed kernels (S2 region_regress_h1.csv, S2b region_s2b_h1.csv):
    status, time_ns, run_dir."""
    out = {}
    for r in _rows("region_regress_h1.csv"):
        out[r["old_run_dir"]] = dict(status=r["status"], time_ns=r["new_ns"], run_dir=r["run_dir"])
    for r in _rows("region_s2b_h1.csv"):
        if not r["purpose"].startswith("repeat"):
            out[r["old_run_dir"]] = dict(status=r["status"], time_ns=r["new_ns"], run_dir=r["run_dir"])
    return out


def overlay_runs(rows: list[dict], fixed: dict[str, dict]) -> list[dict]:
    """Run rows (plan_runs_h1.csv, plan_sweep_h1.csv) with the fixed-kernel time and status where the run folder
    was rerun; the stage-1 values kept in time_ns_stage1 / status_stage1. run_dir stays the stage-1 folder."""
    out = []
    for r in rows:
        f = fixed.get(r.get("run_dir", ""))
        q = dict(r, time_ns_stage1=r.get("time_ns", ""), status_stage1=r.get("status", ""))
        if f:
            q.update(time_ns=f["time_ns"], status=f["status"], run_dir_fixed=f["run_dir"])
        out.append(q)
    return out


def composed_stage1(group: str) -> float | None:
    """Stage-1 composed time of a group in ms (sum of count x stage-1 ns over its picks); None without overlay."""
    rev = revised().get(group)
    if not rev:
        return None
    return sum(int(r["count"]) * int(r["ns_stage1"]) for r in rev.values()) / 1e6


def note(groups: tuple[str, ...]) -> str:
    """One generated sentence for pages whose numbers carry the revision."""
    vals = [(g, composed_stage1(g)) for g in groups]
    vals = [(g, v) for g, v in vals if v is not None]
    if not vals:
        return ""
    return ("**Revised baseline (S2b):** the stage-1 splitK times were revised for the SummaGEMM splitK race fix "
            f"(R-C5b, kernel `{FIX_COMMIT}`): picks timed on the fixed kernels where S2 / S2b reran them, splitK keys reselected "
            "(`infra/kernel-runs/results/baseline_s2b_h1.csv`). Stage-1 composed values: "
            + ", ".join(f"`{g}` {v:.3f} ms" for g, v in vals) + ".")
