#!/usr/bin/env python3
"""Run a manifest of kernel configs on one arch, in several processes at once (H1b step: smoke, cost-fit reruns,
reference runs).

    manifest_runs.py run   <manifest.csv> [--set S]... [--limit N]
    manifest_runs.py table <manifest.csv> [--set S]...

Manifest columns: set, name, kernel, region, run_dir, ref_ns, ref_run_dir, note, and the result columns measured_ns,
bad, max_ulp, status, wall_s, commit. run_dir is written as "$SHVLA_DATA/..." (expanded when read), so the file names
no host path; the run folder holds the config to run as <kernel>_cfg.py (h1b_manifest.py writes the manifest and packs the
configs). ref_ns is the
reference time of the same config (H1), ref_run_dir its run folder.

`run` works like region_sweep.py run --set s7b: each process claims a pending row under the lock <manifest>.lock
(claim file <run_dir>/.claim with the pid; a claim whose pid is gone is taken over), runs run_kernel.sh with --arch
$SHVLA_ARCH (default arch_h1.py) on its own simulator tree ($SOFTHIER_HOME) and kernel checkout ($KREPO), and merges the
result into the manifest under the same lock. A folder whose run.log already has a time and checks is parsed, not
rerun. Status: ok, wrong (bad > 0), no check, run failed, timeout, build failed, region mismatch (the generated
header's REGION_* differ from the row's region; 8x8: no REGION_* defines). Measured times are `measured`.
"""
import argparse
import contextlib
import csv
import fcntl
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "workload-modeling"))      # workload_modeling (header region check)
FIELDS = ["set", "name", "kernel", "region", "run_dir", "ref_ns", "ref_run_dir", "note", "measured_ns", "bad",
          "max_ulp", "status", "wall_s", "commit"]
DATA_ROOT = Path(os.environ.get("SHVLA_DATA", Path.home() / ".cache/softhier-vla"))


def portable(p: Path) -> str:
    try:
        return "$SHVLA_DATA/" + str(Path(p).relative_to(DATA_ROOT))
    except ValueError:
        return str(p)


def rdir(s: str) -> Path:
    return Path(os.path.expandvars(s))


def load(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {(r["set"], r["name"]): r for r in csv.DictReader(f)}


def save(rows: dict, path: Path):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for k in rows:
            w.writerow({x: rows[k].get(x, "") for x in FIELDS})
    tmp.replace(path)


@contextlib.contextmanager
def locked(path: Path):
    with open(str(path) + ".lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def claim(d: Path) -> bool:
    f = d / ".claim"
    if f.exists():
        try:
            os.kill(int(f.read_text().split()[0]), 0)
            return False
        except (ValueError, IndexError, ProcessLookupError):
            f.unlink()
        except PermissionError:
            return False
    f.write_text(f"{os.getpid()} {os.environ.get('SOFTHIER_HOME', '')}\n")
    return True


def parse_log(d: Path):
    log = (d / "run.log").read_text(errors="replace") if (d / "run.log").exists() else ""
    t = re.search(r"Execution period is (\d+) ns", log)
    bad, mu, n = 0, 0, 0
    for m in re.finditer(r"\[check\] cluster \d+: rows \d+, bad (\d+) \(nan \d+\), max_ulp (\d+)", log):
        bad += int(m.group(1)); mu = max(mu, int(m.group(2))); n += 1
    return (int(t.group(1)) if t else None), (bad if n else None), (mu if n else None), n


def status_of(t, bad, n, out, wall, timeout):
    if "build failed" in out:
        return "build failed"
    if t is None:
        return "timeout" if wall >= timeout - 5 else "run failed"
    if n == 0:
        return "no check"
    return "ok" if bad == 0 else "wrong"


def header_ok(d: Path, kernel: str, region: str):
    """workload_modeling.region.header_region_ok: the generated kernel header was built for the row's region (8x8:
    no REGION_* defines); None if there is nothing to check."""
    from workload_modeling.region import Region, header_region_ok
    return header_region_ok(d, kernel, Region.parse(region))


def cmd_run(a):
    path = Path(a.manifest).resolve()
    rows = load(path)
    todo = [k for k, r in rows.items() if r["status"] in ("", "pending") and (not a.set or k[0] in a.set)]
    if a.limit:
        todo = todo[:a.limit]
    env = dict(os.environ)
    env.setdefault("SHVLA_SIM_TIMEOUT", "2400")
    timeout = int(env["SHVLA_SIM_TIMEOUT"])
    arch = env.get("SHVLA_ARCH") or str(HERE / "arch/arch_h1.py")
    print(f"{len(todo)} rows, arch {Path(arch).name}, timeout {timeout} s", flush=True)
    t_all, done = time.time(), 0
    for k in todo:
        if a.stop_if and Path(a.stop_if).exists():
            print(f"stop file {a.stop_if} exists: stopping", flush=True)
            break
        with locked(path):
            r = load(path)[k]
            d = rdir(r["run_dir"])
            if r["status"] not in ("", "pending") or not claim(d):
                continue
        t, bad, mu, n = parse_log(d)
        wall = 0.0
        if t is not None and n:
            out = (d / "run_kernel.out").read_text() if (d / "run_kernel.out").exists() else ""
        else:
            for f in ("run.log", "build.log", "run_kernel.out"):
                (d / f).unlink(missing_ok=True)
            t0 = time.time()
            p = subprocess.run([str(HERE / "run_kernel.sh"), r["kernel"], str(d / f"{r['kernel']}_cfg.py"), str(d),
                                "--arch", arch], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
            wall = time.time() - t0
            out = f"exit {p.returncode}\n{p.stdout}"
            (d / "run_kernel.out").write_text(out)
            t, bad, mu, n = parse_log(d)
        cf = d / "kernel_repo_commit.txt"
        st = status_of(t, bad, n, out, wall, timeout)
        if r.get("region") and header_ok(d, r["kernel"], r["region"]) is False:   # REGION_* of the header != region
            st = "region mismatch"
        res = dict(measured_ns="" if t is None else t, bad="" if bad is None else bad,
                   max_ulp="" if mu is None else mu, status=st,
                   wall_s=f"{wall:.0f}" if wall else r.get("wall_s", ""),
                   commit=cf.read_text().split()[0][:7] if cf.exists() else "")
        with locked(path):
            rows = load(path)
            rows[k].update(res)
            save(rows, path)
            (d / ".claim").unlink(missing_ok=True)
        done += 1
        print(f"[{done}] {k[0]} {k[1]:<70} {res['measured_ns'] or '-':>8} ns (ref {r['ref_ns'] or '-':>8}) "
              f"{res['status']:<10} {wall:4.0f} s  {time.time() - t_all:6.0f} s total", flush=True)


def cmd_table(a):
    rows = [r for r in load(Path(a.manifest)).values() if not a.set or r["set"] in a.set]
    for r in rows:
        x = (f"{int(r['measured_ns']) / int(r['ref_ns']):.3f}" if r["measured_ns"] and r["ref_ns"] else "-")
        if a.check_headers and r["status"] and r.get("region"):
            h = header_ok(rdir(r["run_dir"]), r["kernel"], r["region"])
            if h is not True:
                print(f"HEADER {'MISMATCH' if h is False else 'not found'}: {r['set']} {r['name']}")
        print(f"{r['set']:<8} {r['name']:<72} {r['kernel']:<5} {r['measured_ns'] or '-':>8} {r['ref_ns'] or '-':>8} "
              f"x{x:<6} {r['status'] or 'pending':<10} bad {r['bad'] or '-'} ulp {r['max_ulp'] or '-'} {r['wall_s']} s")
    st = {}
    for r in rows:
        st[r["status"] or "pending"] = st.get(r["status"] or "pending", 0) + 1
    print(st)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["run", "table"])
    ap.add_argument("manifest")
    ap.add_argument("--set", action="append")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--stop-if", help="run: stop before the next claim once this file exists")
    ap.add_argument("--check-headers", action="store_true", help="table: check REGION_* of each run's header")
    a = ap.parse_args()
    {"run": cmd_run, "table": cmd_table}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
