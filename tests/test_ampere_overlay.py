from pathlib import Path
import hashlib
import importlib.util
import json
import tempfile
import unittest
import zipfile

spec=importlib.util.spec_from_file_location('overlay',Path(__file__).resolve().parents[1]/'scripts/install_ampere_overlay.py')
overlay=importlib.util.module_from_spec(spec);spec.loader.exec_module(overlay)

class OverlayTests(unittest.TestCase):
    def test_install_preserves_base_and_records_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);base=root/'runtime/vast_python';base.mkdir(parents=True)
            old=base/'existing.so';old.write_bytes(b'original')
            wheel=root/'test.whl'
            with zipfile.ZipFile(wheel,'w') as z:z.writestr('package/kernel.so',b'kernel')
            expected={wheel.name:hashlib.sha256(wheel.read_bytes()).hexdigest()}
            target=overlay.install(root,root,expected)
            self.assertEqual(old.read_bytes(),b'original')
            self.assertEqual((target/'package/kernel.so').read_bytes(),b'kernel')
            self.assertTrue((target/'VAST_OVERLAY.json').is_file())
            with self.assertRaises(FileExistsError):overlay.install(root,root,expected)
    def test_mismatch_does_not_publish_overlay(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'bad.whl').write_bytes(b'bad')
            with self.assertRaises(ValueError):overlay.install(root,root,{'bad.whl':'0'*64})
            self.assertFalse((root/'runtime/vast_cuda80').exists())
    def test_parent_escape_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);wheel=root/'unsafe.whl'
            with zipfile.ZipFile(wheel,'w') as z:z.writestr('../escape',b'bad')
            with self.assertRaises(ValueError):overlay.install(root,root,{wheel.name:hashlib.sha256(wheel.read_bytes()).hexdigest()})
            self.assertFalse((root/'runtime/vast_cuda80').exists())
    def test_host_built_extension_replaces_incompatible_binary(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);wheel=root/'test.whl';name='selective_scan_cuda.cpython-311-x86_64-linux-gnu.so'
            with zipfile.ZipFile(wheel,'w') as z:z.writestr(name,b'incompatible')
            build=root/'build';build.mkdir();(build/name).write_bytes(b'compatible')
            (build/'build_receipt.json').write_text(json.dumps({
                'source_sha256':overlay.MAMBA_SOURCE_SHA256,'extension':name,
                'extension_sha256':hashlib.sha256(b'compatible').hexdigest()}))
            target=overlay.install(root,root,{wheel.name:hashlib.sha256(wheel.read_bytes()).hexdigest()},build)
            self.assertEqual((target/name).read_bytes(),b'compatible')

if __name__=='__main__':unittest.main()
