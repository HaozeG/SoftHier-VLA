"""Kernel explorer: group placement and the baseline checks (pick, constants, placement vs trace, sums)."""

from workload_modeling import kernel_explorer as kx


def test_placement_matches_grid_sync_group_init():
    # 2 x 4 groups, 5 busy: groups numbered row-major over 4 x 2 blocks; group 4 sits at x 0-1, y 4-7
    pl = kx.placement(2, 4, 5)
    active = [i for i, p in enumerate(pl) if p["g"] >= 0]
    assert len(active) == 40
    assert pl[0]["g"] == 0 and pl[2]["g"] == 1 and pl[6]["g"] == 3
    assert pl[4 * 8 + 0]["g"] == 4 and pl[4 * 8 + 2]["g"] == -1
    assert (pl[8 + 1]["cx"], pl[8 + 1]["cy"]) == (1, 1)
    # one 8 x 8 group: everyone works
    assert all(p["g"] == 0 for p in kx.placement(8, 8, 1))


def test_gemm_iterations_follow_summagemm():
    s = kx.gemm_setting(dict(scale_x="4", scale_y="2", groups="8", m_tile="32", n_tile="192", k_tile="96",
                             m_size="64", n_size="768", k_size="768", strategy="splitK"), (32, 64, 32), 1024.0)
    assert (s["active"], s["m_iter"], s["n_iter"], s["k_iter"]) == (64, 1, 1, 1)


def test_all_baseline_checks_pass():
    ex = kx.Explorer()
    bad = [c for c in ex.checks if not c["ok"]]
    assert not bad, bad
    kinds = {c["kind"] for c in ex.checks}
    # every page is under the deployment plan: no sweep-preset kernels, so no constants / placement checks
    assert {"pick", "sum", "hbm >= 0"} <= kinds <= {"pick", "sum", "own runs", "reproducible", "placement", "hbm >= 0",
                                                    "region pick", "region ref", "region sum"}
    assert all(k["plan"] for k in ex.kernels.values())


def test_bandwidth_metrics_follow_definitions():
    # measured bytes per edge come from results/hbm_bytes_h1.csv for the selected run; per-edge peaks add up to the
    # HBM peak; BWU_traffic = measured bytes / (time x peak); no metric on unique bytes is left (D8)
    ex = kx.Explorer()
    for k in ex.kernels.values():
        h = k["hbm"]
        assert h is not None and h["run_dir"] == k["selected"]["run_dir"].strip(), k["name"]
        assert abs(sum(e["peak"] for e in h["edges"].values()) - ex.bw) < 1
        t = k["time_ns"] * 1e-9
        assert abs(h["traffic"] - sum(e["traffic"] for e in h["edges"].values())) <= 1
        assert abs(h["bwu_traffic"] - h["traffic"] / (t * ex.bw)) < 1e-12
        for e in h["edges"].values():
            assert abs(e["bwu_traffic"] - e["traffic"] / (t * e["peak"])) < 1e-12
        assert not {"bwu_unique", "roof_ns", "bound", "hbm_eff_bw"} & set(k)
        assert not {"unique_run", "reread", "floor_ns"} & set(h)


def test_op_properties_follow_the_op_model():
    # AI = FLOP / (activation + weight bytes), each tensor once at 2 B; attention: Q, K, V, O and no weights
    ex = kx.Explorer()
    seen = set()
    for k in ex.kernels.values():
        assert k["act_call"] > 0, k["name"]
        assert abs(k["ai"] - k["flop_call"] / (k["act_call"] + k["weights_call"])) < 1e-9
        seen.add(k["kind"])
        if k["kind"] == "attn":
            assert k["weights_call"] == 0
            h, sq, skv, d = k["shape"]
            hkv = ex.dims.t_kv_heads if h == ex.dims.t_heads else h
            assert k["act_call"] == 2 * 2 * (h * sq * d + hkv * skv * d), k["name"]
        if k["kind"] == "gemm":
            M, N, K = k["shape"]
            assert k["act_call"] == 2 * (M * K + M * N) and k["weights_call"] == 2 * K * N, k["name"]
    assert seen == {"gemm", "attn", "row"}
    for rows in ex.stage_tables.values():
        for r in rows:
            assert r["act_mb"] > 0 and r["ai"] > 0


def test_redmule_constants_match_h1_arch_file():
    # constants.yaml arch.h1 is the one source for the explorer; this guards it against drift from the arch file
    import re
    from workload_modeling import constants
    c = constants.load()
    arch = (kx.KR / "arch" / "arch_h1.py").read_text()
    val = {k: int(re.search(rf"redmule_ce_{k}\s*=\s*(\d+)", arch).group(1)) for k in ("height", "width", "pipe")}
    assert (val["height"], val["width"], val["pipe"]) == tuple(
        int(c.value(f"arch.h1.redmule_{k}")) for k in ("h", "w", "pipe"))
    assert kx.redmule_blocks(c) == (32, 64, 32)


def test_redmule_array_eff_counts_whole_blocks():
    blk = (32, 64, 32)
    assert kx.redmule_array_eff(128, 128, 128, blk) == 1.0
    assert kx.redmule_array_eff(128, 96, 128, blk) == 0.75      # 96 columns -> two 64-column blocks
    assert kx.redmule_array_eff(32, 32, 256, blk) == 0.5
    assert abs(kx.redmule_array_eff(64, 160, 192, blk) - 160 / 192) < 1e-12


def test_f_pad_includes_array_padding():
    ex = kx.Explorer()
    for k in ex.kernels.values():
        if k["kind"] == "gemm":
            assert k["f_pad_array"] == k["selected"]["setting"]["f_array"]
            assert abs(k["f_pad"] - k["f_pad_shape"] * k["f_pad_array"]) < 1e-12
            assert abs(k["f_pad"] * k["f_occ"] * k["f_rest"] - k["mfu"]) < 1e-12
    assert all(k["f_pad_array"] == 1.0 for k in ex.kernels.values() if k["kind"] == "attn")
    # upstream's setting for vision 1024x768x768 under the plan (tile 128x96) loses a quarter of the array to
    # block fill
    c = next(c for c in ex.kernels["vision.gemm_1024x768x768"]["candidates"]
             if c["cand"] == "Nosplit_x8y8g1_t128x96x128")
    assert c["setting"]["f_array"] == 0.75 and c["setting"]["tile_blk"][:2] == [128, 128]
    # 50x32x720 (splitK tile 32x32x32): the 32 output columns fill half of a 64-column block
    k = ex.kernels["expert.gemm_50x32x720"]
    assert k["f_pad_array"] == 0.5
    assert k["f_pad_text"].endswith("x block fill 0.50 (tile N 32 uses 32 of 64 block columns)")


def test_mesh_comes_from_constants():
    from workload_modeling import constants
    c = constants.load()
    assert (kx.MESH_X, kx.MESH_Y) == (c.value("arch.h1.clusters_x"), c.value("arch.h1.clusters_y"))
    assert kx.NCL == c.clusters("h1")


def test_kernel_model_is_the_explorer_model():
    # one model: the GEMM sweeps' ranking (gemm_sweep.model_ns) and the explorer's settings use kernel_model
    from workload_modeling import kernel_model as km
    A = km.arch()
    assert (A.blk_m, A.blk_n, A.blk_k, A.cyc_per_k) == (32, 64, 32, 2)
    assert km.call_ns(128, 96, 128, A, overhead=False) == 4 * 2 * 128 * 2     # 96 columns time as two 64-column blocks
    assert km.block_fill(128, 96, 128, A) == 0.75
    G = kx._drivers()[0]
    r = km.gemm_ns(1024, 768, 768, 128, 96, 128, 8, 8, 1, "Nosplit", A)
    assert G.model_ns(1024, 768, 768, 128, 96, 128, 8, 8, 1, "Nosplit") == r["est_ns"]
    ex = kx.Explorer()
    c = next(c for c in ex.kernels["vision.gemm_1024x768x768"]["candidates"]
             if c["cand"] == "Nosplit_x8y8g1_t128x96x128")
    assert c["est_ns"] == round(r["est_ns"])


def test_w1_page_is_the_upstream_plan():
    # W1 reads the deployment-plan group: one kernel per plan run key, selected = fastest checked plan run
    import csv
    ex = kx.Explorer()
    w1 = next(p for p in ex.pages if p["name"] == "W1")
    assert w1["group"] == "h1_plan"
    plan = {k: v for k, v in ex.kernels.items() if v["plan"]}
    assert len(plan) == len(ex.plan_runs)
    # upstream's attention setting failed the check: kept as a failed run next to the recorded fix
    a = ex.kernels["prefix.flatattention_15x241x241x64"]
    assert [f["cand"] for f in a["failed"]] == ["attn_s2x4_b384x256"]
    assert a["selected"]["cand"] == "attn_s2x4_b256x256" and "row tile" in a["selected"]["fix"]
    # the action output projection: upstream's only setting failed, the fallback is labelled as such
    g = ex.kernels["expert.gemm_50x32x720"]
    assert g["selected"]["origin"].startswith("fallback")
    # the page's composed time is plan_runs.py pick's sum, revised for the splitK race fix (S2b overlay)
    pick = [r for r in csv.DictReader(open(kx.RES / "baseline_s2b_h1.csv")) if r["group"] == "h1_plan"]
    assert len(pick) == len(list(csv.DictReader(open(kx.RES / "plan_pick_h1.csv"))))
    assert abs(float(w1["sums"]["total_ms"]) - sum(int(r["count"]) * int(r["ns"]) for r in pick) / 1e6) < 0.006
    assert all(c["ok"] for c in ex.checks)


def test_glossary_covers_every_name_on_the_page():
    # every naming element a reader meets in kernel and candidate names has a glossary entry (cold-read feedback)
    import re
    ex = kx.Explorer()
    text = " ".join(e["term"] + " " + e["meaning"] for e in kx.glossary(ex))
    names = set(ex.kernels) | {c["cand"] for k in ex.kernels.values() for c in k["candidates"]}
    for n in names:
        for suf in re.findall(r"_p(?:[A-Z][ws])+$", n.rsplit(".", 1)[-1]):
            assert f"`{suf}`" in text, suf
    for token in ("_zto", "_xfrom", "addi", "head-major", "TALL", "W1-b", "h1_plan", "h1_psweep", "x<X>y<Y>g<G>",
                  "attn_s<sx>x<sy>", "arithmetic intensity", "activation size", "weight size", "f_pad"):
        assert token in text, token
    assert any(re.search(r"_x\d+y\d+g\d+_t", n) for n in names)


def test_stage_table_expert_split_and_one_mfu():
    ex = kx.Explorer()
    for p in ex.pages:
        rows = ex.stage_tables[p["name"]]
        stage = {r["stage"]: r for r in rows if r["kind"] == "stage"}
        step = next(r for r in rows if r["kind"] == "step")
        once = next(r for r in rows if r["kind"] == "call")
        assert abs(ex.dims.steps * step["ms"] + once["ms"] - stage["expert"]["ms"]) < 1e-6
        assert abs(sum(r["ms"] for r in stage.values()) - float(p["sums"]["total_ms"])) < 0.006
        # MFU: the operator-graph page's definition, to its printed digit
        for s in p["sums"]["stages"]:
            assert f"{100 * stage[s['stage']]['mfu']:.1f}" == s["mfu"]
    # the expert re-reads its weights every step: per-step reads at most the footprint
    w1 = {r["label"]: r for r in ex.stage_tables["W1"]}
    step = next(r for r in ex.stage_tables["W1"] if r["kind"] == "step")
    assert step["weights_mb"] <= w1["expert"]["footprint_mb"]


def test_every_displayed_pick_has_hbm_data_or_is_marked_missing():
    # the mesh view's HBM edges and the BWU columns: each pick shown (plan bundles, region references and picks, H1
    # and H1b) carries measured bytes, or an explicit hbm_missing reason; GB/s = BWU_traffic x edge peak (kernel
    # time, not the whole simulation); every plan kernel carries its arrays' edges, equal to tensor_edges_h1.csv
    import csv
    ex = kx.Explorer()
    d = ex.data()
    assert set(d["arch"]["hbm"]["edges"]) == set(kx.HBM_EDGES)
    picks = [(f"{p['id']} {k['name']}", k["hbm"], k["hbm_missing"], k["time_ns"], k["hbm_place"])
             for p in d["plans"] for k in p["kernels"].values()]
    for R in (d["regions"], d["regions_h1b"]):
        for k in R["keys"]:
            for name, q in [("8x8", k["ref"])] + list(k["by"].items()):
                if q and q.get("ns") is not None:
                    picks.append((f"{R['hw']} {name} {k['key']}", q["hbm"], q["hbm_missing"], q["ns"], k["place"]))
    assert len(picks) > 400
    for what, h, missing, ns, place in picks:
        assert (h is None) != (missing is None), what
        assert place and {t["edge"] for t in place} <= set(kx.HBM_EDGES), what
        if h:
            assert abs(h["t_ns"] - ns) < 1e-6, what
            for e in h["edges"].values():
                assert abs(e["gbps"] * 1e9 - e["bwu_traffic"] * e["peak"]) < 1e-3 * e["peak"], what
    te = {r["run_dir"]: dict(x.split(":") for x in r["edges"].split())
          for r in csv.DictReader((kx.RES / "tensor_edges_h1.csv").open())}
    n = 0
    for k in ex.kernels.values():
        got = te.get(k["selected"]["run_dir"].strip())
        if not got:
            continue
        n += 1
        for t in k["hbm_place"]:
            key = t["name"] if t["name"] in got else t["name"] + "_E"
            assert got.get(key, t["edge"]) == t["edge"], (k["name"], t)
    assert n > 10


def test_region_hbm_stage_summary_sums_the_picks():
    # per region and stage: calls x measured bytes per edge / (composed time x edge peak); W1 = all stages
    ex = kx.Explorer()
    for R in (ex.region, ex.region_h1b):
        for reg in R["regions"] + [R["ref"]]:
            hs = reg["hbm_stages"]
            for e in kx.HBM_EDGES:
                assert sum(hs[st]["bytes"][e] for st in R["stages"]) == hs["W1"]["bytes"][e]
                for st, v in hs.items():
                    t = reg["stages"][st]["ns"] * 1e-9
                    assert abs(v["bwu"][e] - v["bytes"][e] / (t * ex.hbm_arch()["edges"][e]["peak"])) < 1e-12
            assert not hs["W1"]["missing"], (R["hw"], reg["name"])


def test_hbm_ingress_bound_from_the_arch():
    # one NoC link = noc_link_bits x clock (128 GB/s on H1); a region's ingress into an edge = its rows (west) or
    # columns (south); bound = min(edge peak, links x link) (estimate from the GVSoC source)
    ex = kx.Explorer()
    a = ex.hbm_arch()
    assert a["link_gbps"] == 128 and a["edges"]["west"]["links"] == 8 and a["edges"]["south"]["chan"] == 8
    assert ex.ingress_bound("west", 2) == 256e9 and ex.ingress_bound("south", 8) == 512e9
    assert "req_muxed" in a["rule"] and "114-150" in a["rule"]


def test_region_variants_list_every_run_of_the_set():
    # per key and region every run of the region sweep and the pilot (a pilot run also in the sweep once); exactly
    # one is the pick (its run folder); non-row runs carry a mapping (header, else the run name); HBM bytes or a
    # missing reason; H1 lists no 8 x 8 runs (its reference is the S2 rerun), H1b lists its 8 x 8 region
    import csv
    ex = kx.Explorer()
    for R, files, pilot in ((ex.region, ("region_sweep_h1.csv", "region_sweep_s7b_h1.csv"), "region_pilot_h1.csv"),
                            (ex.region_h1b, ("region_sweep_h1b.csv",), "runs_h1b_pilot.csv")):
        rows = [r for f in files for r in csv.DictReader((kx.RES / f).open())]
        dirs = {(r["region"], r["run_dir"].strip()) for r in rows}
        for r in csv.DictReader((kx.RES / pilot).open()):
            dirs.add((r["region"], r["run_dir"].strip()))
        keys = {k["key"] for k in R["keys"]}
        shown = set()
        for k in R["keys"]:
            for reg, vs in k["variants"].items():
                # a pilot-only region (H1b 2x4: not a region of the set, no pick) is never selectable on the page
                shown_regions = {r["name"] for r in R["regions"]} | ({"8x8"} if R["hw"] == "h1b" else set())
                assert sum(v["pick"] for v in vs) == (1 if reg in shown_regions else 0), (R["hw"], k["key"], reg)
                for v in vs:
                    shown.add((reg, v["run_dir"]))
                    assert (v["hb"] is None) != (v["hbm_missing"] is None)
                    assert k["kind"] == "row" or v["setting"], (k["key"], reg, v["cand"])
        assert ("8x8" in {r for k in R["keys"] for r in k["variants"]}) == (R["hw"] == "h1b")
        want = {d for d in dirs if R["hw"] == "h1b" or d[0] != "8x8"}
        # runs of keys outside W1 (none expected) would be the only ones not shown
        assert want - shown == set() or all(not any(k in d[1] for k in keys) for d in want - shown)
