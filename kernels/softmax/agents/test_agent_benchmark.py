"""Offline tests: no candidate imports, CUDA context, or generated-code execution."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve()
SPEC = importlib.util.spec_from_file_location("mma_agent_benchmark", HERE.parent / "benchmark.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ManifestTests(unittest.TestCase):
    def test_example_manifest_loads_and_source_is_inside_repo(self):
        manifest, path = MODULE.load_manifest(HERE.parent / "candidates.json")
        self.assertEqual(len(manifest["candidates"]), 1)
        self.assertTrue(path.is_file())
        self.assertTrue((MODULE.ROOT / manifest["candidates"][0]["path"]).is_file())

    def test_duplicate_names_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            path.write_text(json.dumps({"candidates": [
                {"name": "dup", "path": "kernels/softmax/agents/examples/torch_softmax.py"},
                {"name": "dup", "path": "kernels/softmax/agents/examples/torch_softmax.py"}
            ]}))
            with self.assertRaisesRegex(ValueError, "unique"):
                MODULE.load_manifest(path)

    def test_source_hash_is_sha256(self):
        digest = MODULE.sha256(HERE.parent / "examples" / "torch_softmax.py")
        self.assertEqual(len(digest), 64)
        int(digest, 16)


if __name__ == "__main__":
    unittest.main()
