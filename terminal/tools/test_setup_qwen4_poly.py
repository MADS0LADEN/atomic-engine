"""Qwen4 Poly uses the same pinned weights and a separate runtime configuration."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup


class Qwen4Poly(unittest.TestCase):
    def test_catalog(self):
        original = setup.FAMILIES["qwen4"]
        poly = setup.FAMILIES["qwen4-poly"]
        self.assertEqual(poly["engine"], "poly")
        self.assertNotEqual(original.get("engine"), "poly")
        self.assertNotEqual(original["tag"], poly["tag"])
        self.assertEqual(poly["hf"], original["hf"])
        self.assertEqual(set(poly["models"]), set(setup.family_models("qwen4")))
        files = []
        for name in poly["models"]:
            for i in range(1, setup.model_shards(poly, name) + 1):
                file = setup.model_file(poly, name, i)
                self.assertEqual(file, setup.model_file(original, name, i))
                files.append(file)
        self.assertCountEqual(files, setup.QWEN4_FILES)

    def test_auto_leaves_draft_selection_to_worker(self):
        choice = setup.qwen4_poly_draft(True, None, cuda=True)
        self.assertIsNone(choice)
        args = setup.qwen4_poly_args(choice, "auto")
        self.assertEqual(args, ["--kv", "fp16", "--lookup", "0", "--ple-io", "auto"])

    def test_manual_and_saved_choices(self):
        self.assertIs(setup.qwen4_poly_draft(False, None, cuda=True), False)
        self.assertIs(setup.qwen4_poly_draft(False, "off", cuda=True), False)
        self.assertIs(setup.qwen4_poly_draft(True, "on", cuda=True), True)
        self.assertIs(setup.qwen4_poly_draft(True, None, cuda=False), False)

    def test_fast_setup(self):
        for backend in ("cuda", "hip", "metal"):
            for mtp in (None, "off"):
                a = Namespace(family=None, backend=None, model="AD-IQ3_S", context=12345,
                              host=None, mtp=mtp, **{f"qwen4_{backend}_fast": True})
                setup.qwen4_fast_setup(ArgumentParser(), a, backend)
                self.assertEqual((a.family, a.mtp, a.host), ("qwen4-poly", mtp or "on", "127.0.0.1"))
                self.assertEqual((a.model, a.context), ("AD-IQ3_S", 12345))
                self.assertEqual(a.backend, backend if backend in ("cuda", "hip") else None)

    def test_fast_setup_is_opt_in(self):
        a = Namespace(family="qwen4", mtp=None)
        setup.qwen4_fast_setup(ArgumentParser(), a, "cuda")
        self.assertEqual(vars(a), {"family": "qwen4", "mtp": None})

    def test_embedded_only(self):
        for mode in ("auto", "mmap", "ram"):
            for mtp in (False, True):
                args = setup.qwen4_poly_args(mtp, mode)
                self.assertEqual("--qwen4-mtp" in args, mtp)
                self.assertNotIn("--draft-model", args)
                self.assertEqual(args[args.index("--window")+1], "2" if mtp else "1")
                self.assertEqual(args[args.index("--lookup")+1], "0")
                self.assertEqual(args[args.index("--ple-io")+1], mode)


if __name__ == "__main__":
    unittest.main()
