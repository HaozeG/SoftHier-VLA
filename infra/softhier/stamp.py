#!/usr/bin/env python3
"""Build stamp for the GVSoC simulator: records what the installed build was made from.

  stamp.py write <arch>   write third_party/gvsoc/.shvla_stamp.json for the current tree
  stamp.py check <arch>   exit 0 if the stamp matches the current tree, 1 (difference printed) if not
  stamp.py permalinks [<arch>]   GitHub links: GVSoC upstream base (+ applied series hash, omitted patches) and
                                 every nested submodule
  stamp.py series-hash [<arch>]  SHA-256 of the GVSoC patch series (infra/softhier/gvsoc-patches/): the applied set
                                 (series minus the arch's OMIT) and the full series
  stamp.py restamp <dir> --arch <arch> [--dry-run]
                                 rewrite only the gvsoc_series part of every sim_stamp.json / .shvla_stamp.json under
                                 <dir> made with <arch> to the current scheme (no rebuild; see cmd_restamp)

The stamp holds: arch path (relative to $SHVLA_ROOT) and SHA-256; commit of GVSoC and of every
nested submodule; per repository the SHA-256 of `git diff HEAD` plus
`git status --porcelain --untracked-files=no`; and the model folders softhier-mlir's run_sim
picks at run time (install/models_fast, install/models_fix: existence and SHA-256 over the .so
files; values of SOFTHIER_MODEL_DIR and SOFTHIER_STOCK_MODELS); and the build's effective
PWR_INTERVAL_PS (CMake cache); and the GVSoC patch series: `omit` (patches of the series the build leaves out, from
the expectation's OMIT; [] for H1), `series_sha256` (SHA-256 over `series` and every APPLIED patch, i.e. series
minus omit, each as name NUL bytes NUL), `series_sha256_all` (same over the full series, so it stays visible that
the patch files themselves are unchanged), the base commit, the expected tree and the tree of HEAD. With nothing
omitted the two hashes are equal. `check` fails if OMIT names a patch not in the series, if the applied-set
SHA-256 no longer matches SERIES_SHA256 in gvsoc-patches/expected (or the variant file), if HEAD^{tree} is not
the expected tree, or if the base commit is not an ancestor of HEAD. `check` also fails if that value differs from $SHVLA_PWR_INTERVAL_PS
(default 9000000000000000, as in infra/env.sh).
A hardware variant on its own simulator tree has gvsoc-patches/expected.<arch file stem> (e.g. expected.arch_h1b,
the series without patch 0010: OMIT=0010-...patch; several patches comma- or space-separated); `check <arch>`
then uses that file instead of gvsoc-patches/expected.
Stamps written before `omit` / `series_sha256_all` existed still pass `check` when nothing is omitted (missing
omit = [], missing series_sha256_all = series_sha256); the `restamped` marker is not compared.
Untracked files are not covered; build products are untracked by design.
Standard library only.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SHVLA_ROOT") or HERE.parent.parent).resolve()
GVSOC = Path(os.environ.get("SOFTHIER_HOME") or ROOT / "third_party" / "gvsoc").resolve()
STAMP = GVSOC / ".shvla_stamp.json"
PATCHES = HERE / "gvsoc-patches"
DEFAULT_PWR_INTERVAL_PS = "9000000000000000"


def git(repo, *args):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed in {repo}: {r.stderr.strip()}")
    return r.stdout


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def series_files():
    """Names listed in gvsoc-patches/series (comments and blank lines skipped)."""
    return [l.strip() for l in (PATCHES / "series").read_text().splitlines()
            if l.strip() and not l.lstrip().startswith("#")]


def series_sha256(omit=()):
    """SHA-256 over `series` and each listed patch in order, leaving out the patches in `omit`: name, NUL, bytes,
    NUL. With omit empty this is the hash of the full series (unchanged scheme); with omit it covers exactly the
    patches applied. `series` itself is always hashed first. Exits if omit names a patch not in the series."""
    files = series_files()
    unknown = [n for n in omit if n not in files]
    if unknown:
        sys.exit(f"OMIT names {', '.join(unknown)}, not in gvsoc-patches/series")
    h = hashlib.sha256()
    for name in ["series", *[n for n in files if n not in omit]]:
        if not (PATCHES / name).is_file():
            sys.exit(f"gvsoc-patches/series lists {name}, which is missing")
        h.update(name.encode() + b"\0" + (PATCHES / name).read_bytes() + b"\0")
    return h.hexdigest()


def expected_file(arch=None):
    """The expectation a build for `arch` must meet: gvsoc-patches/expected.<arch file stem> if it exists (a hardware
    variant on its own simulator tree, e.g. expected.arch_h1b: the series without patch 0010), else
    gvsoc-patches/expected. The stamp records the arch path and hash, so a run with another arch file never passes
    `check` on a variant build, and a variant run never passes on a tree that is not its expected TREE."""
    if arch is not None:
        v = PATCHES / f"expected.{Path(arch).stem}"
        if v.is_file():
            return v
    return PATCHES / "expected"


def expected(arch=None):
    """gvsoc-patches/expected (or the arch's variant file): BASE, TREE, SERIES_SHA256 and optional OMIT (key=value
    lines; OMIT lists patch file names, comma- or space-separated)."""
    out = {}
    for line in expected_file(arch).read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def omit_list(exp):
    """Patch names listed in the expectation's OMIT ([] if absent)."""
    return [n for n in re.split(r"[,\s]+", exp.get("OMIT", "")) if n]


def series_hashes(arch=None):
    """The arch's static series fields: omit, series_sha256 (applied set), series_sha256_all (full series)."""
    omit = omit_list(expected(arch))
    unknown = [n for n in omit if n not in series_files()]
    return {
        "omit": omit,
        "series_sha256": None if unknown else series_sha256(omit),
        "series_sha256_all": series_sha256(),
        "omit_unknown": unknown,
    }


def series_state(arch=None):
    exp = expected(arch)
    r = subprocess.run(["git", "-C", str(GVSOC), "merge-base", "--is-ancestor", exp["BASE"], "HEAD"])
    sh = series_hashes(arch)
    return {
        "omit": sh["omit"],
        "series_sha256": sh["series_sha256"],
        "series_sha256_all": sh["series_sha256_all"],
        "base": exp["BASE"],
        "expected_tree": exp["TREE"],
        "tree": git(GVSOC, "rev-parse", "HEAD^{tree}").strip(),
        "base_is_ancestor": r.returncode == 0,
    }


def repos():
    """GVSoC plus every nested submodule: {relative path: absolute path}."""
    out = {".": GVSOC}
    for line in git(GVSOC, "submodule", "status", "--recursive").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            out[parts[1]] = GVSOC / parts[1]
    return out


def repo_entry(path):
    diff = git(path, "diff", "HEAD")
    status = git(path, "status", "--porcelain", "--untracked-files=no")
    return {
        "commit": git(path, "rev-parse", "HEAD").strip(),
        "diff_sha256": sha256_bytes((diff + "\n--status--\n" + status).encode()),
    }


def models_entry(name):
    d = GVSOC / "install" / name
    if not d.is_dir():
        return {"exists": False, "so_sha256": None}
    h = hashlib.sha256()
    for so in sorted(d.rglob("*.so")):
        h.update(str(so.relative_to(d)).encode() + b"\0" + sha256_file(so).encode() + b"\0")
    return {"exists": True, "so_sha256": h.hexdigest()}


def pwr_interval_ps():
    """PWR_INTERVAL_PS the build was configured with (build/CMakeCache.txt), None if absent."""
    cache = GVSOC / "build" / "CMakeCache.txt"
    if cache.is_file():
        m = re.search(r"^PWR_INTERVAL_PS:[A-Z]+=(.*)$", cache.read_text(), re.M)
        if m:
            return m.group(1).strip()
    return None


def current(arch):
    arch_abs = Path(arch).resolve()
    try:
        rel = str(arch_abs.relative_to(ROOT))
    except ValueError:
        rel = str(arch_abs)
    return {
        "arch": {"path": rel, "sha256": sha256_file(arch_abs)},
        "repos": {k: repo_entry(v) for k, v in sorted(repos().items())},
        "gvsoc_series": series_state(arch),
        "pwr_interval_ps": pwr_interval_ps(),
        "models": {n: models_entry(n) for n in ("models_fast", "models_fix")},
        "env": {k: os.environ.get(k) for k in ("SOFTHIER_MODEL_DIR", "SOFTHIER_STOCK_MODELS")},
    }


def flatten(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flatten(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}", v


def cmd_write(arch):
    STAMP.write_text(json.dumps(current(arch), indent=2, sort_keys=True) + "\n")
    print(f"stamp written: {STAMP}")
    return 0


def normalized(stamp):
    """Flattened stamp for comparison: a stamp from before `omit` / `series_sha256_all` reads as omit [] and
    series_sha256_all = series_sha256 (true for it: nothing was omitted then); `restamped` is a note, not compared."""
    flat = dict(flatten(stamp))
    flat.setdefault("gvsoc_series.omit", [])
    if not flat["gvsoc_series.omit"]:
        flat.setdefault("gvsoc_series.series_sha256_all", flat.get("gvsoc_series.series_sha256"))
    flat.pop("gvsoc_series.restamped", None)
    return flat


def series_problems(arch):
    """`check`'s static series checks (no GVSoC tree needed): OMIT names patches of the series, and the applied-set
    hash equals the expectation's SERIES_SHA256."""
    sh, exp, name = series_hashes(arch), expected(arch), expected_file(arch).name
    out = []
    if sh["omit_unknown"]:
        out.append(f"  gvsoc-patches/{name}: OMIT names {', '.join(sh['omit_unknown'])}, not in gvsoc-patches/series")
    elif sh["series_sha256"] != exp.get("SERIES_SHA256"):
        out.append(f"  gvsoc series files: applied-set sha256 {sh['series_sha256']} (omit {sh['omit']}) but "
                   f"gvsoc-patches/{name} says {exp.get('SERIES_SHA256')!r} (re-export: infra/softhier/README.md)")
    return out


def cmd_check(arch):
    if not STAMP.is_file():
        print(f"stamp missing: {STAMP} (run infra/softhier/build_arch.sh {arch})")
        return 1
    problems = series_problems(arch)
    if problems:  # series_state would exit on an unknown OMIT name; report it as a mismatch instead
        print("stamp MISMATCH:")
        print("\n".join(problems))
        return 1
    want = normalized(json.loads(STAMP.read_text()))
    have = normalized(current(arch))
    diffs = [f"  {k}: stamp={want.get(k)!r} now={have.get(k)!r}"
             for k in sorted(set(want) | set(have)) if want.get(k) != have.get(k)]
    ser = series_state(arch)
    if ser["tree"] != ser["expected_tree"]:
        diffs.append(f"  gvsoc tree: HEAD^{{tree}}={ser['tree']} is not base+series {ser['expected_tree']} "
                     f"(run infra/softhier/apply_gvsoc_patches.sh)")
    if not ser["base_is_ancestor"]:
        diffs.append(f"  gvsoc base {ser['base']} is not an ancestor of HEAD")
    expect = os.environ.get("SHVLA_PWR_INTERVAL_PS") or DEFAULT_PWR_INTERVAL_PS
    if have.get("pwr_interval_ps") != expect:
        diffs.append(f"  pwr_interval_ps: build={have.get('pwr_interval_ps')!r} expected "
                     f"SHVLA_PWR_INTERVAL_PS={expect!r} (rebuild with build_arch.sh)")
    if diffs:
        print("stamp MISMATCH:")
        print("\n".join(diffs))
        return 1
    print("stamp OK")
    return 0


def cmd_permalinks(arch=None):
    for rel, path in repos().items():
        if rel == ".":
            ser = series_state(arch)
            omitted = (f" without {', '.join(ser['omit'])} (full series sha256 {ser['series_sha256_all'][:16]})"
                       if ser["omit"] else "")
            print(f"GVSoC: https://github.com/gvsoc/gvsoc/tree/{ser['base']} (upstream base) + patch series "
                  f"infra/softhier/gvsoc-patches applied-set sha256 {ser['series_sha256'][:16]}{omitted}, "
                  f"tree {ser['tree']}"
                  + ("" if ser["tree"] == ser["expected_tree"] else " (NOT the expected tree)"))
            continue
        url = git(path, "config", "--get", "remote.origin.url").strip()
        url = re.sub(r"\.git$", "", url)
        if url.startswith("git@github.com:"):
            url = "https://github.com/" + url[len("git@github.com:"):]
        print(f"{'GVSoC' if rel == '.' else rel}: {url}/tree/{git(path, 'rev-parse', 'HEAD').strip()}")
    return 0


# Tree and old full-series hash a stamp must carry to be restamped for an arch (guard against rewriting anything
# but the builds this scheme change is about); arch file stem -> (tree, series_sha256 before the change).
RESTAMP_FROM = {
    "arch_h1b": ("6b82d29fe8bd9a19ae0f7e5261c8208cf14cccaa",
                 "2b41fce8f2f34d2dffd4efb9a33fe619efe9fa01d12ae157055c9d8308aae377"),
    "arch_h1_no0010": ("6b82d29fe8bd9a19ae0f7e5261c8208cf14cccaa",
                       "2b41fce8f2f34d2dffd4efb9a33fe619efe9fa01d12ae157055c9d8308aae377"),
}
RESTAMP_NOTE = "infra/softhier/stamp.py restamp (no rebuild; tree unchanged)"


def restamp_one(stamp, arch):
    """New gvsoc_series for one stamp dict: ("new", series) | ("already", None) | ("skip", reason)."""
    stem = Path(arch).stem
    ser = stamp.get("gvsoc_series", {})
    sh = series_hashes(arch)
    if sh["omit_unknown"]:
        sys.exit(f"OMIT names {', '.join(sh['omit_unknown'])}, not in gvsoc-patches/series")
    tree, old = RESTAMP_FROM[stem]
    if ser.get("tree") != tree:
        return "skip", f"tree {ser.get('tree')} is not {tree}"
    if (ser.get("omit") == sh["omit"] and ser.get("series_sha256") == sh["series_sha256"]
            and ser.get("series_sha256_all") == sh["series_sha256_all"]):
        return "already", None
    if ser.get("series_sha256") != old or "omit" in ser:
        return "skip", f"series_sha256 {ser.get('series_sha256')} is not the pre-change {old[:16]}"
    if sh["series_sha256_all"] != old:
        sys.exit(f"full-series sha256 is now {sh['series_sha256_all']}, not {old}: the patch files changed")
    new = dict(ser, omit=sh["omit"], series_sha256=sh["series_sha256"],
               series_sha256_all=sh["series_sha256_all"], restamped=RESTAMP_NOTE)
    return "new", new


def cmd_restamp(root, arch, dry_run=False):
    """Rewrite the gvsoc_series part of every sim_stamp.json (run folder) and .shvla_stamp.json (installed build)
    under `root` whose arch is `arch` (by file name) to the current scheme: omit, applied-set series_sha256,
    series_sha256_all, plus a `restamped` note. Only stamps on the tree and old series hash of RESTAMP_FROM are
    changed; others are listed as skipped. Idempotent: stamps already in the new form are counted, not touched.
    Nothing else in the stamp changes, and no simulation or build runs."""
    if Path(arch).stem not in RESTAMP_FROM:
        sys.exit(f"restamp: no RESTAMP_FROM entry for {Path(arch).stem}")
    counts = {"new": 0, "already": 0, "skip": 0}
    for p in sorted(Path(root).rglob("*.json")):
        if p.name not in ("sim_stamp.json", ".shvla_stamp.json"):
            continue
        stamp = json.loads(p.read_text())
        if Path(stamp.get("arch", {}).get("path", "")).name != Path(arch).name:
            continue
        what, new = restamp_one(stamp, arch)
        counts[what] += 1
        if what == "skip":
            print(f"skip {p}: {new if new else ''}".rstrip())
        elif what == "new" and not dry_run:
            stamp["gvsoc_series"] = new
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n")
            os.replace(tmp, p)
    print(f"restamp {root} ({Path(arch).name}){' [dry run]' if dry_run else ''}: rewritten {counts['new']}, "
          f"already new {counts['already']}, skipped {counts['skip']}")
    return 1 if counts["skip"] else 0


def main(argv):
    if len(argv) == 3 and argv[1] in ("write", "check"):
        if not Path(argv[2]).is_file():
            sys.exit(f"arch file not found: {argv[2]}")
        return cmd_write(argv[2]) if argv[1] == "write" else cmd_check(argv[2])
    if len(argv) in (2, 3) and argv[1] == "series-hash":
        sh = series_hashes(argv[2] if len(argv) == 3 else None)
        if sh["omit_unknown"]:
            sys.exit(f"OMIT names {', '.join(sh['omit_unknown'])}, not in gvsoc-patches/series")
        print(f"series_sha256 (applied) {sh['series_sha256']}")
        print(f"series_sha256_all       {sh['series_sha256_all']}")
        print(f"omit                    {' '.join(sh['omit']) or '-'}")
        return 0
    if len(argv) in (2, 3) and argv[1] == "permalinks":
        return cmd_permalinks(argv[2] if len(argv) == 3 else None)
    if len(argv) in (5, 6) and argv[1] == "restamp" and argv[3] == "--arch" and argv[5:] in ([], ["--dry-run"]):
        return cmd_restamp(argv[2], argv[4], dry_run=len(argv) == 6)
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
