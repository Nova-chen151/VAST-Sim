from pathlib import Path
import hashlib
import importlib.util
import json
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class DriveWAMVerificationTests(unittest.TestCase):
    def module(self):
        path = ROOT / "scripts/verify_drivewam_bundle.py"
        self.assertTrue(path.exists())
        spec = importlib.util.spec_from_file_location("verify_drivewam", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def fixture(self, root):
        records = []
        for name, content in [("config.json", b'{}'), ("diffusion_pytorch_model.safetensors", b'checkpoint')]:
            p = root / "checkpoints/ego/DriveWAM/physicalai" / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(content)
            records.append(dict(path=str(p.relative_to(root)), bytes=len(content),
                                sha256=hashlib.sha256(content).hexdigest()))
        (root / "checkpoints/imported_files.json").write_text(json.dumps({"files": records}))

    def test_manifest_is_created_only_after_actual_digest_checks(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            self.fixture(root)
            p = module.verify(root)
            marker = json.loads(p.read_text())
            self.assertEqual(len(marker['files']), 2)
            self.assertEqual(marker['verification'], 'full_sha256_against_supplied_source_manifest')
            before = p.read_bytes()
            module.verify(root)
            self.assertEqual(before, p.read_bytes())

    def test_corruption_is_rejected_without_publishing_a_marker(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            self.fixture(root)
            p = root / "checkpoints/ego/DriveWAM/physicalai/diffusion_pytorch_model.safetensors"
            p.write_bytes(b'corruption')  # Same byte length; size alone is insufficient.
            with self.assertRaises(ValueError):
                module.verify(root)
            self.assertFalse((p.parent.parent / 'verified_files.json').exists())


if __name__ == '__main__':
    unittest.main()
