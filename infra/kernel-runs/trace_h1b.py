#!/usr/bin/env python3
"""H1b trace set -> the calibration inputs of the H1b cost model (no simulation).

    trace_h1b.py      -> results/trace_summary_h1b.json, results/trace_dma_h1b.json

Traced runs: $SHVLA_DATA/stage1-h1b/traces/<name>/ (run_kernel.sh --trace-only on arch_h1b.py; configs of H1 traced
runs from results/traces_h1.csv, same names): GEMM Nosplit (2D groups), splitN (2D and 1D groups), splitK (2D and 1D
groups); FlatAttention async and collective. Same tooling as H1: trace_summary.summarize (unit busy fractions in the
kernel window) and cost_inputs.trace (iDMA transfers by kind), plus the setting from kernel_cfg.py, so that
workload_modeling.cost_fit_h1b can calibrate the DMA / multicast / reduction latencies, the RedMulE call overhead and
the Spatz time per score element from these files alone. Durations and busy times are measured.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cost_inputs as CI  # noqa: E402
import trace_summary as TS  # noqa: E402

DATA = Path(os.environ.get("SHVLA_DATA", Path.home() / ".cache/softhier-vla"))
ROOT = DATA / "stage1-h1b" / "traces"


def main():
    summ, dma = {}, {}
    for d in sorted(ROOT.iterdir()):
        if not (d / "perfetto.json").exists():
            print(f"{d.name}: no perfetto.json, skipped")
            continue
        kern = "gemm" if (d / "gemm_cfg.py").exists() else "attn"
        log = (d / "runv.log").read_text(errors="replace")
        bad = sum(int(x) for x in __import__("re").findall(r"\[check\] cluster \d+: rows \d+, bad (\d+)", log))
        s = TS.summarize(d)
        row = CI._region_row("h1b", d.name, kern, kern, d, s["period_ns"], bad)
        row["run_dir"] = "$SHVLA_DATA/" + str(d.relative_to(DATA))
        summ[d.name] = dict(kernel=kern, status="ok" if bad == 0 else "wrong", measured_ns=s["period_ns"],
                            dir=row["run_dir"], setting=row, **s)
        if kern == "gemm":
            dma[d.name] = dict(period_ns=s["period_ns"], events=CI.trace(d, s["t0_us"] * 1000, s["period_ns"]))
        print(f"{d.name}: {s['period_ns']} ns, bad {bad}")
    (HERE / "results/trace_summary_h1b.json").write_text(json.dumps(summ, indent=1, sort_keys=True) + "\n")
    (HERE / "results/trace_dma_h1b.json").write_text(json.dumps(dma, indent=1, sort_keys=True) + "\n")
    print(f"wrote results/trace_summary_h1b.json ({len(summ)}), results/trace_dma_h1b.json ({len(dma)})")


if __name__ == "__main__":
    main()
