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


@pytest.fixture(scope="module")
def ex():
    return kx.Explorer()


def test_every_key_has_a_pick_on_every_region(ex):
    d = ex.region
    assert d is not None and [r["name"] for r in d["regions"]] == ["8x4", "4x8", "4x4", "4x2", "2x2"]
    assert len(d["keys"]) == 52
    for k in d["keys"]:
        assert k["ref"]["ns"], k["key"]
        for r in d["regions"]:
            p = k["by"][r["name"]]
            assert p and p["ns"] and p["x"] == p["ns"] / k["ref"]["ns"], (k["key"], r["name"])
    kinds = {c["kind"] for c in ex.checks if rp.is_region_check(c)}
    assert kinds == {"region pick", "region ref", "region sum", "hbm >= 0"}
    assert all(c["ok"] for c in ex.checks if rp.is_region_check(c))


def test_8x8_reference_is_the_s2_composed_time():
    # independent of region_plan: S2 rerun (new_ns) of each h1_psweep W1 pick's run folder x the pick's count
    rr = {r["old_run_dir"]: r for r in csv.DictReader(open(RES / "region_regress_h1.csv"))}
    tot = sum(int(p["count"]) * int(rr[p["run_dir"]]["new_ns"])
              for p in csv.DictReader(open(RES / "plan_sweep_pick_w1_h1.csv")))
    c = constants.load()
    assert tot == c.value("h1_region.composed.ref_8x8.W1") == 33_139_163
    assert c.get("h1_region.composed.ref_8x8.W1").label == "estimate"


def test_region_groups_compose_through_the_op_graph():
    # h1_region.<R> keys are the W1 plan's run keys: every operator h1_psweep covers is covered on every region
    c = constants.load()
    wid = c.primary_workload.id
    rows = m.annotate(m.build(c, wid, m.PLAN_LOWERING))
    want = {r.op for r in rows if m.hand_kernel_ns(c, wid, r, "h1_psweep") is not None}
    for R in ("ref_8x8", "8x4", "4x8", "4x4", "4x2", "2x2"):
        got = {r.op for r in rows if m.hand_kernel_ns(c, wid, r, m.region_group(R)) is not None}
        assert got == want, R


def test_existing_plan_groups_untouched():
    # the region plan adds groups; h1_psweep stays the stage-1 kernels' picks (32.713 ms, not the S2 reruns)
    c = constants.load()
    for p in csv.DictReader(open(RES / "plan_sweep_pick_w1_h1.csv")):
        assert c.value(f"h1_psweep.{p['key']}") == int(p["time_ns"])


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
