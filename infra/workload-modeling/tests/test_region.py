"""Region-aware candidate generators (stage1-submesh-mapping.md §9.1 step S4).

(a) At R = FULL every generator returns exactly the candidates of before S4: fixtures/s4_candidates_full.json holds
    digests (and the candidate names of gemm_cands / attn_cands) taken from the generators before they took a
    region, for every W1 and W1-b plan run variant and every sweep shape. To regenerate after an intended change:
    S4_WRITE_FIXTURE=1 uv run pytest tests/test_region.py -k full.
(b) On each region of REGIONS every candidate fits the region and passes the legality filters.
(c) Candidate counts per region for a few shapes are printed (uv run pytest -s tests/test_region.py -k counts).
"""
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import pytest

KR = Path(__file__).resolve().parents[2] / "kernel-runs"
sys.path.insert(0, str(KR))

import attn_sweep  # noqa: E402,F401  (kernel-runs modules: stdlib + workload_modeling only)
import gemm_smallm_sweep as S  # noqa: E402
import gemm_sweep as G  # noqa: E402
import gemm_upstream as GU  # noqa: E402
import plan_runs as PR  # noqa: E402
import plan_sweep as P  # noqa: E402

from workload_modeling import region as RG  # noqa: E402
from workload_modeling.region import FULL, Region  # noqa: E402
from workload_modeling.upstream_rules import attn_opt  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "s4_candidates_full.json"
REGIONS = [Region.parse(s) for s in ("8x4", "4x8", "4x4", "4x2", "2x2", "2x4", "1x1")]


def _dig(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _attn_shape(plan, key, run):
    so = next(so for so in P.ATTN_OPS if f"{so[0]}." in key and so[1] in run["ops"])
    return P.attn_heads(plan, *so)


@lru_cache(maxsize=None)
def _variants(page):
    return sorted(P.variants(page)[1].items())


@lru_cache(maxsize=None)
def _old():
    return P.old_attn_times()


def _full_snapshot():
    """The fixture's entries recomputed with the region-aware generators at R = FULL (the baseline drivers' filter
    set for gemm_cands, which is what they pass)."""
    out = {}
    for page in ("W1", "W1-b"):
        for v, (k, run, plan) in _variants(page):
            if run["kernel"] == "gemm":
                logical = PR.logical_shape(plan, k)
                cfg = run["cfg"]
                M, N, K = cfg["m_size"], cfg["n_size"], cfg["k_size"]
                c = P.gemm_cands(run, logical, 6, region=FULL, filters=RG.BASELINE_FILTERS)
                out[f"gemm_cands|{v}"] = dict(n=len(c), cands=[f["cand"] for f, _ in c], d=_dig(c))
                out[f"square_all|{M}x{N}x{K}"] = dict(d=_dig(P.square_all(M, N, K, FULL)))
                out[f"enumerate_all|{M}x{N}x{K}"] = dict(d=_dig(S.enumerate_all(M, N, K, FULL)))
                out[f"opt|{M}x{N}x{K}"] = dict(d=_dig(GU.opt(M, N, K)))
                out[f"pr_gemm_cands|{v}"] = dict(d=_dig(PR.gemm_cands(run, logical)))
            elif run["kernel"] == "attn":
                c = P.attn_cands(plan, k, run, 4, _old(), region=FULL)
                out[f"attn_cands|{v}"] = dict(n=len(c), cands=[f["cand"] for f, _ in c], d=_dig(c))
                h, hkv, q, kv = _attn_shape(plan, k, run)
                out[f"attn_space|{h}x{hkv}x{q}x{kv}"] = dict(d=_dig(P.attn_space(h, hkv, q, kv, FULL)))
                out[f"attn_opt|{h}x{hkv}x{q}x{kv}"] = dict(d=_dig(attn_opt(h, hkv, q, kv).__dict__))
            else:
                out[f"row_cands|{v}"] = dict(d=_dig(P.row_cands(run)))
    for sh in G.SHAPES:
        out[f"gemm_sweep.candidates|{'x'.join(map(str, sh))}"] = dict(d=_dig(G.candidates(*sh, 6, region=FULL)))
        out[f"upstream_opt|{'x'.join(map(str, sh))}"] = dict(d=_dig(G.upstream_opt(*sh, region=FULL)))
    for sh in S.SHAPES:
        out[f"smallm.candidates|{'x'.join(map(str, sh))}"] = dict(d=_dig(S.candidates(*sh, "struct", region=FULL)))
    return out


# ------------------------------------------------------------------------------------------- region type
def test_full_from_arch():
    from workload_modeling import kernel_model as KM
    A = KM.arch()
    assert (FULL.x0, FULL.y0, FULL.rx, FULL.ry) == (0, 0, A.clusters_x, A.clusters_y)
    assert FULL.is_full and FULL.supported and FULL.n_clusters == A.clusters_x * A.clusters_y


def test_region_validation():
    with pytest.raises(ValueError):
        Region(0, 0, 3, 4)                  # D2: powers of two only
    with pytest.raises(ValueError):
        Region(0, 0, 16, 1)                 # larger than the chip
    with pytest.raises(ValueError):
        Region(6, 0, 4, 4)                  # does not fit
    off = Region(4, 0, 4, 4)                # expressible, but D6: origin (0, 0) only for now
    assert not off.supported and str(off) == "4x4@4,0"
    with pytest.raises(NotImplementedError):
        off.require_supported()
    with pytest.raises(NotImplementedError):
        P.attn_space(12, 12, 1024, 1024, off)
    assert Region.parse("4x2") == Region(0, 0, 4, 2) and Region.parse("4x4@4,0") == off
    rs = RG.region_set()
    assert len(rs) == 15 and FULL not in rs and len(set(rs)) == 15


def test_region_cfg_fields():
    assert RG.region_cfg_fields(FULL) == {}
    text = "class X:\n    def __init__(self):\n        self.m_size = 1\n        self.dtype = 'fp16'\n"
    assert RG.apply_region_cfg(text, FULL) == text          # existing configs stay byte-identical
    r = Region(0, 0, 4, 2)
    assert RG.region_cfg_fields(r) == dict(region_x0=0, region_y0=0, region_rx=4, region_ry=2)
    t = RG.apply_region_cfg(text, r)
    assert "        self.region_rx = 4\n        self.region_ry = 2\n        self.dtype" in t


def test_gemm_write_cfg_full_unchanged(tmp_path):
    if not G.TEMPLATE.exists():
        pytest.skip("kernel submodule not initialised")
    c = G.candidates(1024, 768, 768, 1)[0]
    G.write_cfg(tmp_path / "a.py", 1024, 768, 768, c)
    G.write_cfg(tmp_path / "b.py", 1024, 768, 768, c, region=FULL)
    G.write_cfg(tmp_path / "c.py", 1024, 768, 768, c, region=Region(0, 0, 8, 4))
    a, b, r = ((tmp_path / f).read_text() for f in ("a.py", "b.py", "c.py"))
    assert a == b and "region" not in a and "self.region_ry = 4" in r


def test_filters_named_and_on():
    assert set(RG.SWITCH) == set(RG.FILTERS) and all(RG.SWITCH.values())
    assert RG.DEFAULT_FILTERS == set(RG.FILTERS)
    assert RG.BASELINE_FILTERS == {RG.C6_NONSQUARE_M_ITER.name}
    assert {f.constraint for f in RG.FILTERS.values()} == {"C4", "C5", "C6"}


# ------------------------------------------------------------------------------------------- (a) FULL = today
def test_full_region_reproduces_todays_candidates():
    now = _full_snapshot()
    if os.environ.get("S4_WRITE_FIXTURE"):
        FIXTURE.write_text(json.dumps(now, indent=0, sort_keys=True))
    ref = json.loads(FIXTURE.read_text())
    assert sorted(now) == sorted(ref)
    diff = [k for k in ref if ref[k] != now[k]]
    assert not diff, diff[:10]


def test_default_filters_at_full_drop_only_known_wrong_splitk():
    """With every filter on, FULL drops only splitK candidates that the C4 / C5 rule calls wrong (and that the
    baseline candidate lists contain); everything else is the baseline list."""
    for v, (k, run, plan) in _variants("W1"):
        if run["kernel"] != "gemm":
            continue
        logical = PR.logical_shape(plan, k)
        base = {f["cand"]: f for f, _ in P.gemm_cands(run, logical, 6, filters=RG.BASELINE_FILTERS)}
        new = {f["cand"]: f for f, _ in P.gemm_cands(run, logical, 6)}
        for name in set(base) - set(new):
            f = base[name]
            assert f["strategy"] == "splitK" and RG.gemm_violations(f, FULL) != [], (v, name)


# ------------------------------------------------------------------------------------------- (b) legality
@pytest.mark.parametrize("R", REGIONS, ids=str)
def test_region_candidates_legal(R):
    for v, (k, run, plan) in _variants("W1"):
        if run["kernel"] == "gemm":
            logical = PR.logical_shape(plan, k)
            cfg = run["cfg"]
            M, N, K = cfg["m_size"], cfg["n_size"], cfg["k_size"]
            cs = [f for f, _ in P.gemm_cands(run, logical, 6, region=R)]
            assert cs, (str(R), v)
            for f in cs:
                assert RG.gemm_fits(f, R) and not RG.gemm_violations(f, R), (str(R), v, f["cand"])
                assert f["region"] == R
            for c in P.square_all(M, N, K, R) + S.enumerate_all(M, N, K, R) + GU.opt(M, N, K, R):
                assert RG.gemm_fits(c, R), (str(R), v, c["cand"])
        elif run["kernel"] == "attn":
            h, hkv, q, kv = _attn_shape(plan, k, run)
            pad = (run["cfg"]["q_pad"], run["cfg"]["kv_pad"])
            sub = [c for c in P.attn_space(h, hkv, q, kv, R) if (c["q_pad"], c["kv_pad"]) == pad]
            fixed = P.attn_space(h, hkv, q, kv, R, pad=pad)
            assert {c["cand"] for c in sub} <= {c["cand"] for c in fixed}      # fixed padding: a superset
            for c in P.attn_space(h, hkv, q, kv, R) + fixed:
                assert RG.attn_legal(c, hkv, R), (str(R), v, c["cand"])
            for c, _ in P.attn_cands(plan, k, run, 4, _old(), region=R):
                assert RG.attn_legal(c, hkv, R) and (c["q_pad"], c["kv_pad"]) == (run["cfg"]["q_pad"],
                                                                                   run["cfg"]["kv_pad"]), (str(R), v)
        else:
            (c, _), = P.row_default_cands(run, R)
            assert c["cand"] == "default" and c["pipeline"] == 0 and c["region"] == R
    for sh in G.SHAPES:
        for c in G.candidates(*sh, 6, region=R):
            assert RG.gemm_legal(c, R), (str(R), sh, c["cand"])


def test_c4_excludes_splitk_below_chip():
    R = Region(0, 0, 8, 4)
    assert all(c["strategy"] != "splitK" or not RG.gemm_legal(c, R) for c in S.enumerate_all(50, 720, 2048, R))
    assert any(c["strategy"] == "splitK" for c in S.enumerate_all(50, 720, 2048, R))   # generated, then filtered
    off = RG.DEFAULT_FILTERS - {RG.C4_SPLITK_FULL_CHIP.name, RG.C5_SPLITK_N_ITER.name}
    assert any(c["strategy"] == "splitK" and RG.gemm_legal(c, R, off) for c in S.enumerate_all(50, 720, 2048, R))


# ------------------------------------------------------------------------------------------- (c) counts
COUNT_GEMM = ("vision.gemm_1024x768x768", "prefix.gemm_241x960x960", "expert.gemm_50x720x2048")
COUNT_ATTN = ("vision.", "prefix.", "expert.flatattention_15x50x241")


def test_candidate_counts_per_region(capsys):
    """Legal pool size per region (fitted, filtered, before the top-N cut) and returned candidates (top 6 + seeds)."""
    rows = []
    vs = _variants("W1")
    for R in [FULL] + REGIONS:
        for pre in COUNT_GEMM:
            v, (k, run, plan) = next((v, x) for v, x in vs if v.startswith(pre) and x[1]["kernel"] == "gemm")
            cfg = run["cfg"]
            M, N, K = cfg["m_size"], cfg["n_size"], cfg["k_size"]
            pool = {f["cand"] for c in P.square_all(M, N, K, R) + S.enumerate_all(M, N, K, R)
                    for f in PR.fit(c, cfg) if RG.gemm_legal(dict(f, m_iter=f["m_size"] // (f["scale_y"] * f["m_tile"])), R)}
            got = P.gemm_cands(run, PR.logical_shape(plan, k), 6, region=R)
            rows.append((str(R), v.split("@")[0], len(pool), len(got)))
        for pre in COUNT_ATTN:
            v, (k, run, plan) = next((v, x) for v, x in vs if v.startswith(pre) and x[1]["kernel"] == "attn")
            h, hkv, q, kv = _attn_shape(plan, k, run)
            pad = (run["cfg"]["q_pad"], run["cfg"]["kv_pad"])
            sp = [c for c in P.attn_space(h, hkv, q, kv) if (c["q_pad"], c["kv_pad"]) == pad] if R.is_full else \
                P.attn_space(h, hkv, q, kv, R, pad=pad)
            got = P.attn_cands(plan, k, run, 4, _old(), region=R)
            rows.append((str(R), v.split("@")[0] + f" (q{run['cfg']['q_pad']} kv{run['cfg']['kv_pad']})", len(sp),
                         len(got)))
    with capsys.disabled():
        print("\nregion  key                                                  legal pool  returned")
        for r in rows:
            print(f"{r[0]:6}  {r[1]:52} {r[2]:>10}  {r[3]:>8}")
    assert all(n > 0 for _, key, _, n in rows if "gemm" in key)
