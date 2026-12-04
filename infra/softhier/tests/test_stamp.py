"""stamp.py: OMIT list, applied-set series hash, check's backward compatibility, restamp.

Standard library only: python3 -m unittest discover infra/softhier/tests (pytest also collects it).
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("stamp", HERE.parent / "stamp.py")
stamp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stamp)

H1_FULL = "2b41fce8f2f34d2dffd4efb9a33fe619efe9fa01d12ae157055c9d8308aae377"
H1B_TREE = "6b82d29fe8bd9a19ae0f7e5261c8208cf14cccaa"
P0010 = "0010-G3.3-gvsoc-instr_mem-width_log2-default-fetch-bandwi.patch"
ARCH = HERE.parent.parent / "kernel-runs" / "arch"


def ref_hash(patches, names):
    h = hashlib.sha256()
    for n in names:
        h.update(n.encode() + b"\0" + (patches / n).read_bytes() + b"\0")
    return h.hexdigest()


class FakePatches(unittest.TestCase):
    """A small series in a temp folder, so the hash scheme is checked independently of the real patches."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = Path(self.tmp.name)
        for n, body in [("a.patch", b"A"), ("b.patch", b"B"), ("c.patch", b"C")]:
            (self.p / n).write_bytes(body)
        (self.p / "series").write_text("# comment\na.patch\nb.patch\n\nc.patch\n")
        self.saved = stamp.PATCHES
        stamp.PATCHES = self.p

    def tearDown(self):
        stamp.PATCHES = self.saved
        self.tmp.cleanup()

    def write_variant(self, omit, sha):
        (self.p / "expected.arch_v").write_text(f"# variant\nOMIT={omit}\nBASE=b\nTREE=t\nSERIES_SHA256={sha}\n")

    def test_no_omit_is_full_series(self):
        self.assertEqual(stamp.series_sha256(), ref_hash(self.p, ["series", "a.patch", "b.patch", "c.patch"]))
        self.assertEqual(stamp.series_sha256(()), stamp.series_sha256())

    def test_omit_hashes_applied_set_only(self):
        self.assertEqual(stamp.series_sha256(["b.patch"]), ref_hash(self.p, ["series", "a.patch", "c.patch"]))
        self.assertEqual(stamp.series_sha256(["a.patch", "c.patch"]), ref_hash(self.p, ["series", "b.patch"]))
        self.assertNotEqual(stamp.series_sha256(["b.patch"]), stamp.series_sha256())

    def test_omit_list_parsing(self):
        self.write_variant("a.patch, c.patch", "x")
        self.assertEqual(stamp.omit_list(stamp.expected("arch_v.py")), ["a.patch", "c.patch"])
        self.write_variant("a.patch c.patch", "x")
        self.assertEqual(stamp.omit_list(stamp.expected("arch_v.py")), ["a.patch", "c.patch"])
        self.assertEqual(stamp.omit_list({}), [])

    def test_series_problems(self):
        good = ref_hash(self.p, ["series", "a.patch", "c.patch"])
        self.write_variant("b.patch", good)
        self.assertEqual(stamp.series_problems("arch_v.py"), [])
        sh = stamp.series_hashes("arch_v.py")
        self.assertEqual((sh["omit"], sh["series_sha256"]), (["b.patch"], good))
        self.assertEqual(sh["series_sha256_all"], stamp.series_sha256())
        # full-series hash where the applied-set hash is required: mismatch
        self.write_variant("b.patch", stamp.series_sha256())
        self.assertIn("applied-set sha256", " ".join(stamp.series_problems("arch_v.py")))
        # OMIT names a patch not in the series
        self.write_variant("z.patch", good)
        self.assertIn("not in gvsoc-patches/series", " ".join(stamp.series_problems("arch_v.py")))
        with self.assertRaises(SystemExit):
            stamp.series_sha256(["z.patch"])


class RealSeries(unittest.TestCase):
    def test_h1_hash_unchanged(self):
        self.assertEqual(stamp.series_sha256(), H1_FULL)
        self.assertEqual(stamp.expected(ARCH / "arch_h1.py")["SERIES_SHA256"], H1_FULL)
        sh = stamp.series_hashes(ARCH / "arch_h1.py")
        self.assertEqual((sh["omit"], sh["series_sha256"], sh["series_sha256_all"]), ([], H1_FULL, H1_FULL))

    def test_variants_carry_applied_set_hash(self):
        for a in ("arch_h1b.py", "arch_h1_no0010.py"):
            sh = stamp.series_hashes(ARCH / a)
            self.assertEqual(sh["omit"], [P0010])
            self.assertEqual(sh["series_sha256_all"], H1_FULL)
            self.assertNotEqual(sh["series_sha256"], H1_FULL)
            self.assertEqual(stamp.series_problems(ARCH / a), [], a)


class Normalized(unittest.TestCase):
    def test_old_h1_stamp_equals_new(self):
        old = {"gvsoc_series": {"series_sha256": H1_FULL, "tree": "t"}}
        new = {"gvsoc_series": {"series_sha256": H1_FULL, "series_sha256_all": H1_FULL, "omit": [], "tree": "t"}}
        self.assertEqual(stamp.normalized(old), stamp.normalized(new))

    def test_restamped_note_not_compared_but_omit_is(self):
        a = {"gvsoc_series": {"series_sha256": "n", "series_sha256_all": H1_FULL, "omit": [P0010]}}
        b = {"gvsoc_series": dict(a["gvsoc_series"], restamped="x")}
        self.assertEqual(stamp.normalized(a), stamp.normalized(b))
        old_h1b = {"gvsoc_series": {"series_sha256": H1_FULL}}  # pre-change H1b stamp: not equal to the new form
        self.assertNotEqual(stamp.normalized(old_h1b), stamp.normalized(a))


class Restamp(unittest.TestCase):
    def run_restamp(self, root, arch):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = stamp.cmd_restamp(str(root), str(arch))
        return rc, out.getvalue()

    def test_restamp_idempotent_and_guarded(self):
        arch = ARCH / "arch_h1b.py"
        new = stamp.series_hashes(arch)["series_sha256"]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            base = {"arch": {"path": "infra/kernel-runs/arch/arch_h1b.py", "sha256": "s"}, "pwr_interval_ps": "9",
                    "gvsoc_series": {"base": "b", "base_is_ancestor": True, "expected_tree": H1B_TREE,
                                     "series_sha256": H1_FULL, "tree": H1B_TREE}}
            files = {"ok/sim_stamp.json": base,
                     "badtree/sim_stamp.json": {**base, "gvsoc_series": {**base["gvsoc_series"], "tree": "x"}},
                     "h1/sim_stamp.json": {**base, "arch": {"path": "infra/kernel-runs/arch/arch_h1.py"}}}
            for rel, s in files.items():
                (d / rel).parent.mkdir(parents=True)
                (d / rel).write_text(json.dumps(s, indent=2, sort_keys=True) + "\n")
            h1_before = (d / "h1/sim_stamp.json").read_text()
            rc, out = self.run_restamp(d, arch)
            self.assertEqual(rc, 1)
            self.assertIn("rewritten 1, already new 0, skipped 1", out)
            got = json.loads((d / "ok/sim_stamp.json").read_text())
            ser = got["gvsoc_series"]
            self.assertEqual((ser["omit"], ser["series_sha256"], ser["series_sha256_all"]), ([P0010], new, H1_FULL))
            self.assertIn("no rebuild", ser["restamped"])
            self.assertEqual({k: v for k, v in got.items() if k != "gvsoc_series"},
                             {k: v for k, v in base.items() if k != "gvsoc_series"})
            self.assertEqual((d / "h1/sim_stamp.json").read_text(), h1_before)  # other arch untouched
            text = (d / "ok/sim_stamp.json").read_text()
            rc, out = self.run_restamp(d, arch)
            self.assertIn("rewritten 0, already new 1, skipped 1", out)
            self.assertEqual((d / "ok/sim_stamp.json").read_text(), text)


if __name__ == "__main__":
    sys.exit(unittest.main())
