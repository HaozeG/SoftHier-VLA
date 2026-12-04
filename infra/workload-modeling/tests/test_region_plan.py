"""Region plan (stage1-submesh-mapping.md S8): constants, composed times, explorer bundle, HBM parser units."""

import csv
import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from workload_modeling import constants, kernel_explorer as kx, region_plan as rp
from workload_modeling import smolvla_ops as m

RES = rp.RES
H1_REGIONS = ["8x4", "4x8", "8x2", "4x4", "8x1", "4x2", "2x4", "1x8", "4x1", "2x2"]
H1B_REGIONS = ["8x8", "8x4", "4x8", "8x2", "4x4", "8x1", "4x2", "2x4", "1x8", "4x1", "2x2"]   # wave 2 (2026-12-04): + 8x1 4x2 2x4 1x8 4x1
REVISED_PSWEEP_W1_NS = 33_113_403         # S2b revised h1_psweep W1 composed (stage 1: 32,713,337; S2: 33,139,163)


@pytest.fixture(scope="module")
def ex():
    return kx.Explorer()


def test_every_key_has_a_pick_on_every_region(ex):
    d = ex.region
    # S7 wave A + 8x2 (owner, 2026-12-03) and S7b (2x4, 8x1, 1x8, 4x1); largest first, wider first at equal area
    assert d is not None and [r["name"] for r in d["regions"]] == H1_REGIONS
    assert len(d["keys"]) == 52
    for k in d["keys"]:
        assert k["ref"]["ns"], k["key"]
        for r in d["regions"]:
            p = k["by"][r["name"]]
            assert p and p["ns"] and p["x"] == p["ns"] / k["ref"]["ns"], (k["key"], r["name"])
    kinds = {c["kind"] for c in ex.checks if rp.is_region_check(c)}
    assert kinds == {"region pick", "region ref", "region sum", "hbm >= 0"}
    assert all(c["ok"] for c in ex.checks if rp.is_region_check(c))


def test_8x8_reference_is_the_revised_psweep():
    # independent of region_plan: the S2b overlay's h1_psweep W1 rows (revised pick x count); each time is the
    # fixed-kernel rerun of the revised pick (S2 by stage-1 folder, or S2b for a reselected key)
    rr = {r["old_run_dir"]: r for r in csv.DictReader(open(RES / "region_regress_h1.csv"))}
    rr.update({r["old_run_dir"]: r for r in csv.DictReader(open(RES / "region_s2b_h1.csv"))
               if not r["purpose"].startswith("repeat")})
    rows = [r for r in csv.DictReader(open(RES / "baseline_s2b_h1.csv")) if r["group"] == "h1_psweep"]
    assert len(rows) == 52
    for r in rows:
        f = rr[r["run_dir"]]
        assert f["status"] == "ok" and int(f["new_ns"]) == int(r["ns"]) and f["run_dir"] == r["run_dir_fixed"], r["key"]
    tot = sum(int(r["count"]) * int(r["ns"]) for r in rows)
    c = constants.load()
    assert tot == c.value("h1_region.composed.ref_8x8.W1") == REVISED_PSWEEP_W1_NS
    assert c.get("h1_region.composed.ref_8x8.W1").label == "estimate"
    for r in rows:
        assert c.value(f"h1_region.ref_8x8.{r['key']}") == c.value(f"h1_psweep.{r['key']}") == int(r["ns"])


def test_region_groups_compose_through_the_op_graph():
    # h1_region.<R> keys are the W1 plan's run keys: every operator h1_psweep covers is covered on every region
    c = constants.load()
    wid = c.primary_workload.id
    rows = m.annotate(m.build(c, wid, m.PLAN_LOWERING))
    want = {r.op for r in rows if m.hand_kernel_ns(c, wid, r, "h1_psweep") is not None}
    for R in ["ref_8x8"] + H1_REGIONS:
        got = {r.op for r in rows if m.hand_kernel_ns(c, wid, r, m.region_group(R)) is not None}
        assert got == want, R
    for R in H1B_REGIONS:                   # the hardware variant H1b: its own group, the same run keys
        got = {r.op for r in rows if m.hand_kernel_ns(c, wid, r, m.region_group(R, "h1b")) is not None}
        assert got == want, ("h1b", R)


def test_h1b_is_a_separate_group(ex):
    # H1b (H1B_README.md) never mixes with H1: own group and arch, its own bundle with its 8 x 8 as reference,
    # every entry labelled with the variant and the attention exclusion rule; composed = the driver's summary
    c = constants.load()
    d = ex.region_h1b
    assert d is not None and d["hw"] == "h1b" and [r["name"] for r in d["regions"]] == H1B_REGIONS[1:]
    h1b = {k: e for k, e in c.entries.items() if k.startswith("h1b_region.")}
    assert h1b and all(e.arch == "h1b" for e in h1b.values())
    assert all(e.arch == "h1" for k, e in c.entries.items() if k.startswith("h1_region."))
    for e in h1b.values():
        assert "without patch 0010" in e.source and "provisional" in e.source and "ATTN_MIN_TILE_H1B" in e.source
        assert "without patch 0010" in e.note and "8 Spatz per cluster" in e.note
        assert "ATTN_MIN_TILE_H1B" in e.note and "provisional" in e.note
    for r in csv.DictReader(open(RES / "region_sweep_summary_h1b.csv")):
        assert c.value(f"h1b_region.composed.{r['region']}.{r['stage']}") == int(r["composed_ns"])
        assert c.get(f"h1b_region.composed.{r['region']}.{r['stage']}").label == "estimate"
    assert c.value("h1b_region.composed.8x8.W1") == 27_607_395


def test_plan_groups_carry_the_s2b_revision():
    # S2b: every plan group holds the revised time of each run key (label measured); the stage-1 pick files stay
    # as measured (their times are the overlay's ns_stage1), and a changed entry's note gives the stage-1 value
    c = constants.load()
    files = {"h1_plan": "plan_pick_h1.csv", "h1_plan_w1b": "plan_pick_w1b_h1.csv",
             "h1_psweep": "plan_sweep_pick_w1_h1.csv", "h1_psweep_w1b": "plan_sweep_pick_w1b_h1.csv"}
    rev = list(csv.DictReader(open(RES / "baseline_s2b_h1.csv")))
    for g, f in files.items():
        old = {p["key"]: int(p["time_ns"]) for p in csv.DictReader(open(RES / f))}
        mine = {r["key"]: r for r in rev if r["group"] == g}
        assert set(mine) == set(old), g
        for k, r in mine.items():
            e = c.get(f"{g}.{k}")
            assert int(r["ns_stage1"]) == old[k] and e.value == int(r["ns"]) and e.label == "measured", (g, k)
            if r["change"] != "none":
                assert f"stage-1 value {old[k]:,} ns" in e.note and "c4f8bcc" in (e.note + e.source), (g, k)


def test_region_placement_is_row_major_over_the_region(ex):
    """The explorer's JS regionPlacement: at 8 x 8 it is placement(); on a region, groups numbered row-major over
    R from the region-relative position (region.h region_group_fix), clusters outside R idle."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    js = re.search(r"function regionPlacement\(.*?\n}\n", kx.TEMPLATE.read_text(), re.S).group(0)
    prog = ("const DATA = {arch: {mesh: [8, 8]}};\n" + js +
            "console.log(JSON.stringify([regionPlacement(2, 4, 5, 8, 8), regionPlacement(2, 2, 3, 4, 4)]));")
    full, r44 = json.loads(subprocess.run([node, "-e", prog], capture_output=True, text=True, check=True).stdout)
    assert full == kx.placement(2, 4, 5)
    g = [p["g"] for p in r44]
    assert g[0] == g[1] == g[8] == g[9] == 0 and g[2] == 1 and g[16] == 2 and g[18] == -1   # group 3 not used
    assert all(g[y * 8 + x] == -1 for y in range(8) for x in range(8) if x >= 4 or y >= 4)


def test_explorer_script_parses(ex):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    html = kx.render_html(ex)
    js = re.findall(r"<script>(.*?)</script>", html, re.S)[-1]
    r = subprocess.run([node, "--check", "-"], input=js, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert '"regions":{' in html


def test_hbm_parser_reads_total_time_in_any_unit():
    spec = importlib.util.spec_from_file_location("hbm_bytes", rp.REPO / "infra/kernel-runs/hbm_bytes.py")
    hb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hb)
    txt = ("DRAMSysRecordable3.controller0  Total Time:     2573 us\n"
           "DRAMSysRecordable4.controller0  Total Time:     885973 ns\n")
    got = {int(i): float(v) * hb.TIME_NS[u] for i, v, u in hb.RE_T.findall(txt)}
    assert got == {3: 2_573_000.0, 4: 885_973.0}
