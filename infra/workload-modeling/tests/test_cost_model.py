"""S5 cost model (workload_modeling.cost_model) and its fit (workload_modeling.cost_fit).

(a) the fitted parameters stored in constants.yaml are what cost_fit computes from the committed results;
(b) the traffic model matches the measured kernel bytes per edge of the checked GEMM runs;
(c) the region terms equal the full-mesh behaviour at FULL and only shrink on smaller regions;
(d) the ranking switch: the default ranking is the old model (baseline plans unchanged), s5 is the new one;
(e) acceptance of plan step S5 (full mesh): mean Spearman >= 0.84 and first choice within 6 % on >= 17 of 21 shapes.
"""
import dataclasses
import statistics
import sys
from functools import lru_cache
from pathlib import Path

import pytest

from workload_modeling import constants, cost_fit as F, cost_model as CM, kernel_model as KM
from workload_modeling.region import FULL, Region

KR = Path(__file__).resolve().parents[2] / "kernel-runs"
sys.path.insert(0, str(KR))
A = KM.arch()
P = CM.params()


@lru_cache(maxsize=None)
def _data():
    runs, aruns = F.gemm_runs(), F.attn_runs()
    return runs, aruns, F.fit(runs, aruns)


def test_stored_params_match_fit():
    f = _data()[2]
    for fld in dataclasses.fields(P):
        stored, fitted = getattr(P, fld.name), getattr(f.P, fld.name)
        if fld.name == "row":
            assert stored.keys() == fitted.keys()
            for t in stored:
                assert stored[t] == pytest.approx(fitted[t], rel=0.01), t
        elif isinstance(stored, dict) or fld.name == "burst":
            assert stored == fitted, fld.name
        else:
            assert stored == pytest.approx(fitted, rel=0.01, abs=0.5), fld.name


def test_traffic_matches_measured_bytes():
    runs = _data()[0]
    errs = []
    for x in runs:
        mb = CM.gemm_traffic(*x["s"], P, x["edges"])
        errs += [abs(x["bytes"][e] / mb[e] - 1) for e in mb if mb[e] and x["bytes"]]
    assert len(errs) > 1000
    assert statistics.median(errs) < 0.005
    assert sorted(errs)[int(0.9 * len(errs))] < 0.02


def test_region_terms_full_and_smaller():
    for e in ("west", "south"):
        assert CM.edge_bpns(e, P, FULL) == P.edge_bpns[e]
        assert CM.edge_bpns(e, P, Region(0, 0, 2, 2)) <= P.edge_bpns[e]
    s = (1024, 768, 768, 128, 96, 128, 4, 4, 1, "Nosplit")
    full = CM.gemm_ns(*s, A, P, FULL)["est_ns"]
    assert CM.gemm_ns(*s, A, P, Region(0, 0, 4, 4))["est_ns"] >= full * 0.999
    # attention head rounds follow the region: G = clusters / (sx * sy)
    t8 = CM.attn_terms(15, 5, 64, 256, 64, 2, 2, 128, 128, 0, A, P, FULL)
    t2 = CM.attn_terms(15, 5, 64, 256, 64, 2, 2, 128, 128, 0, A, P, Region(0, 0, 2, 2))
    assert (t8["rounds"], t2["rounds"]) == (1, 5)
    assert CM.reduce_factor(8, 1, 8) == 1 and CM.reduce_factor(8, 2, 4) == 2 and CM.reduce_factor(4, 2, 8) == 4


def test_rank_switch_defaults_to_old_model():
    import gemm_sweep as G
    import plan_sweep as PS
    s = (64, 768, 768, 64, 96, 128, 8, 1, 8, "splitK")
    assert G.RANK_MODEL == "kernel_model"
    assert G.model_ns(*s) == KM.gemm_ns(*s, A)["est_ns"]
    assert G.model_ns(*s, model="s5") == CM.gemm_ns(*s, A, P)["est_ns"]
    assert PS.ATTN_RANK == "padded_work"
    base = PS.attn_space(15, 5, 50, 241)
    s5 = PS.attn_space(15, 5, 50, 241, rank="s5")
    assert {c["cand"] for c in base} == {c["cand"] for c in s5}
    assert [c["est_ns"] for c in s5] == sorted(c["est_ns"] for c in s5)
    assert "est_ns" not in base[0]


def test_acceptance_full_mesh():
    runs, aruns, f = _data()
    sw = [dict(x, new=CM.gemm_ns(*x["s"], A, P, FULL, x["edges"])["est_ns"]) for x in runs
          if x["kind"] == "sweep" and x["src"] != "gemm_transpose"]
    s = F.summary(F.per_group(sw, "new"))
    assert s["groups"] == 21
    assert s["mean_rho"] >= 0.84 and s["within"] >= 17


def test_rc5b_term_and_postfix_times():
    runs, aruns, f = _data()
    assert len(f.pairs) >= 14 and P.gemm_mnstep_red > 0
    by = {x["r"]["run_dir"]: x for x in f.runs}
    for p in f.pairs:            # every rerun pick carries its S2 time
        assert any(x["t"] == p["new"] and x["t_src"] == "s2" for x in f.runs if x["s"] == p["s"])
    assert all(x["t"] >= x["t_pre"] for x in by.values() if x["s"][-1] == "splitK")
    assert all(x["t"] == x["t_pre"] for x in by.values() if x["s"][-1] != "splitK")


def test_region_terms_fitted():
    # kappa changes nothing at FULL or on sides >= 4; the row model reproduces its S3 runs
    s = (64, 768, 768, 64, 192, 96, 4, 1, 8, "splitK")
    for R in (FULL, Region(0, 0, 4, 4)):
        assert CM.gemm_ns(*s, A, P, R)["est_ns"] == CM.gemm_ns(*s, A, dataclasses.replace(P, edge_link_factor=1.0), R)["est_ns"]
    rr = F.region_runs()
    for t in CM.ROW_TYPES:
        xs = [x for x in rr if x["src"] == "s3" and x["type"] == t]
        assert len(xs) == 15
        assert statistics.mean(abs(CM.row_ns(t, x["rows"], x["n"], P, x["R"]) / x["t"] - 1) for x in xs) < 0.06
    assert CM.row_rows("layernorm", 1024, Region(0, 0, 2, 2)) == 256 and CM.row_rows("rmsnorm", 50, FULL) == 1
    # region model no worse than the stub on the S3 / S1 GEMM and attention runs
    xs = [x for x in rr if x["kernel"] in ("gemm", "attn") and x["src"] != "s2"]
    assert F.region_mae(xs, A, P) < F.region_mae(xs, A, dataclasses.replace(P, edge_link_factor=1.0))
