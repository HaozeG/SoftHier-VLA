"""S4c generator / driver fixes found in the region pilot S6 (stage1-submesh-mapping.md §9.1).

(1) est_ns of reshaped GEMM candidates and of the seeds (plan_runs.fit, opt(), earlier_pick) is the ranking model on
    the region with the plan run's HBM edges (HBM_PLACE), not on the full mesh with the sweeps' default edges.
(2) The region header check (region.header_region_ok) shared by the drivers that write and build configs, and the
    drop of the region branch template's `self.region_* = None` override (region.drop_region_overrides).

Does not import region_sweep.py: it sets the ranking model to S5 for the whole process at import, which would change
the FULL fixture test of test_region.py. The S5 model is switched on here with monkeypatch only.
"""
import sys
from functools import lru_cache
from pathlib import Path

import pytest

KR = Path(__file__).resolve().parents[2] / "kernel-runs"
sys.path.insert(0, str(KR))

import gemm_sweep as G  # noqa: E402
import plan_runs as PR  # noqa: E402
import plan_sweep as P  # noqa: E402

from workload_modeling import cost_model as CM  # noqa: E402
from workload_modeling import region as RG  # noqa: E402
from workload_modeling.region import FULL, Region  # noqa: E402


@lru_cache(maxsize=None)
def _w1():
    return P.variants("W1")[1]


def _run(base):
    """The W1 plan run (key, run, logical shape) of a GEMM key, first padding variant."""
    v = sorted(v for v, (k, _, _) in _w1().items() if k == base)[0]
    k, run, plan = _w1()[v]
    return k, run, PR.logical_shape(plan, k)


ZTO_PZS = "prefix.gemm_241x320x960_zto_pZs"         # Z_TO reshape, Z on the south edge (not the sweep default)


@lru_cache(maxsize=None)
def _params():
    return CM.params()


def _s5(c, R, edges):
    return int(CM.gemm_ns(*PR.gemm_args(c), G.ARCH, _params(), R, edges)["est_ns"])


def test_plan_edges_differ_from_sweep_default():
    _, run, _ = _run(ZTO_PZS)
    assert run["cfg"].get("resha_z_to_enable")
    assert PR.gemm_edges(run) != CM.EDGES_GEMM          # else the edge tests below prove nothing


def test_fit_reshaped_est_on_region_and_edges(monkeypatch):
    """A reshaped (Z_TO) splitK setting: est_ns on 4x4 differs from FULL (reduction on the region's group grid) and
    equals cost_model.gemm_ns on the region with the given edges; on 2x4 (non-square: edges reach different
    bandwidth) the plan's edges and the sweep default give different est_ns for some setting."""
    monkeypatch.setattr(G, "RANK_MODEL", "s5")
    _, run, _ = _run(ZTO_PZS)
    cfg, e = run["cfg"], PR.gemm_edges(run)
    M, N, K = cfg["m_size"], cfg["n_size"], cfg["k_size"]
    R = Region.parse("4x4")
    pool = P.square_all(M, N, K, R) + P.S.enumerate_all(M, N, K, R)
    diff_full = []
    for c in pool:
        for f in PR.fit(c, cfg, R, e):
            assert f["est_ns"] == _s5(f, R, e)
            if f["strategy"] == "splitK":
                ff = PR.fit(c, cfg, FULL, e)
                diff_full += [f["cand"] for g in ff if g["cand"] == f["cand"] and g["est_ns"] != f["est_ns"]]
    assert diff_full, "no reshaped setting whose est_ns on 4x4 differs from FULL"
    R2 = Region.parse("2x4")
    diff_edges = 0
    for c in P.square_all(M, N, K, R2) + P.S.enumerate_all(M, N, K, R2):
        for f, g in zip(PR.fit(c, cfg, R2, e), PR.fit(c, cfg, R2, CM.EDGES_GEMM)):
            assert f["est_ns"] == _s5(f, R2, e) and g["est_ns"] == _s5(g, R2, CM.EDGES_GEMM)
            diff_edges += f["est_ns"] != g["est_ns"]
    assert diff_edges, "the plan's edges never change est_ns on 2x4"


def test_gemm_cands_est_on_region_with_plan_edges(monkeypatch):
    """Every gemm_cands candidate on a region, seeds (upstream opt(), earlier sweep pick) included, carries est_ns =
    S5 on the region with the run's HBM_PLACE edges."""
    monkeypatch.setattr(G, "RANK_MODEL", "s5")
    _, run, logical = _run(ZTO_PZS)
    e = PR.gemm_edges(run)
    for rs in ("4x4", "2x4"):
        R = Region.parse(rs)
        cs = [c for c, _ in P.gemm_cands(run, logical, 10 ** 6, R)]
        assert any(c["source"] != "sweep space" for c in cs)
        for c in cs:
            assert c["est_ns"] == _s5(c, R, e), (rs, c["cand"], c["source"])
        order = [c["est_ns"] for c in cs if c["source"] == "sweep space"]
        assert order == sorted(order)


def test_baseline_est_unchanged():
    """kernel_model (the baseline plans) has neither region nor edges as inputs: fit's est_ns is the same with or
    without them (the FULL fixture test of test_region.py checks the whole candidate lists)."""
    _, run, _ = _run(ZTO_PZS)
    cfg = run["cfg"]
    c = P.square_all(cfg["m_size"], cfg["n_size"], cfg["k_size"])[0]
    a = PR.fit(c, cfg)
    b = PR.fit(c, cfg, Region.parse("4x4"), PR.gemm_edges(run))
    assert [f["est_ns"] for f in a] == [f["est_ns"] for f in b]


# ------------------------------------------------------------------------------------------- header check
def _header(**d):
    return "".join(f"#define REGION_{k} {v}\n" for k, v in d.items()) + "#define OTHER 1\n"


@pytest.mark.parametrize("kernel", ["gemm", "attn", "norm"])
def test_header_region_ok(tmp_path, kernel):
    h = tmp_path / RG.KERNEL_HEADER[kernel]
    R = Region.parse("4x4")
    assert RG.header_region_ok(tmp_path, kernel, R) is None          # not built (no header): nothing to check
    h.write_text(_header(X0=0, Y0=0, RX=4, RY=4))
    assert RG.header_region_ok(tmp_path, kernel, R) is True
    h.write_text(_header(X0=0, Y0=0, RX=8, RY=8))                     # template override: built for the full chip
    assert RG.header_region_ok(tmp_path, kernel, R) is False
    assert RG.header_region_ok(tmp_path, kernel, FULL) is True
    h.write_text(_header(X0=0, Y0=0, RX=4, RY=2))
    assert RG.header_region_ok(tmp_path, kernel, R) is False
    h.write_text(_header(X0=4, Y0=0, RX=4, RY=4))                     # origin checked too
    assert RG.header_region_ok(tmp_path, kernel, R) is False
    h.write_text(_header(RX=4, RY=4))                                 # partial set
    assert RG.header_region_ok(tmp_path, kernel, R) is False
    h.write_text("#define OTHER 1\n")                                 # stage-1 header: whole chip
    assert RG.header_region_ok(tmp_path, kernel, R) is False
    assert RG.header_region_ok(tmp_path, kernel, FULL) is True
    assert RG.header_region_ok(tmp_path, "unknown", R) is None


def test_drivers_use_shared_header_check(tmp_path):
    import region_smoke as RS
    (tmp_path / "gemm.h").write_text(_header(X0=0, Y0=0, RX=8, RY=8))
    assert RS.region_ok(tmp_path, "gemm", "4x4") == "NO"
    assert RS.region_ok(tmp_path, "gemm", "8x8") == "yes"
    assert RS.region_ok(tmp_path, "attn", "4x4") == ""
    src = (KR / "region_sweep.py").read_text()
    assert "RG.header_region_ok(" in src and "def region_ok" not in src


TEMPLATE = ("class C:\n    def __init__(self):\n        self.m_size = 1\n        self.dtype = 'fp16'\n"
            "        self.region_x0 = None\n        self.region_y0 = None\n        self.region_rx = None\n"
            "        self.region_ry = None\n")


def test_region_override_dropped():
    """The region branch's template ends with `self.region_* = None`: apply_region_cfg drops those lines after its
    inserted fields; at FULL, and for a template without them, the text is unchanged."""
    R = Region.parse("4x2")
    t = RG.apply_region_cfg(TEMPLATE, R)
    assert "= None" not in t and RG.region_cfg_written(t, R)
    assert not RG.region_cfg_written(TEMPLATE.replace("self.dtype", "self.region_rx = 4\n        self.dtype"), R)
    assert RG.apply_region_cfg(TEMPLATE, FULL) == TEMPLATE and RG.region_cfg_written(TEMPLATE, FULL)
    plain = "class C:\n    def __init__(self):\n        self.m_size = 1\n        self.dtype = 'fp16'\n"
    assert RG.drop_region_overrides(plain) == plain
    # a None default before the inserted fields (a fixed template) stays: it does not override them
    early = plain.replace("        self.m_size", "        self.region_rx = None\n        self.m_size")
    t = RG.apply_region_cfg(early, R)
    assert t.count("self.region_rx = None") == 1 and RG.region_cfg_written(t, R)
