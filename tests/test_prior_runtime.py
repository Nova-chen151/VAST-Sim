"""Check device-scoped runtime overlays without CUDA or loading any model."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

class PriorRuntimeTests(unittest.TestCase):
    def launch(self, cap, visible='0', explicit=None):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder).resolve()
            prefix=root/'runtime/vast_python';(prefix/'bin').mkdir(parents=True)
            (prefix/'bin/python3.11').write_text('#!/bin/bash\nprintf "%s" "$PYTHONPATH"\n')
            (prefix/'bin/python3.11').chmod(0o755)
            overlay=root/'runtime/vast_cuda80';overlay.mkdir()
            fake=root/'nvidia-smi';fake.write_text('#!/bin/bash\necho '+cap+'\n');fake.chmod(0o755)
            env=dict(os.environ,DRIFT_A_ROOT=str(root),DRIFT_A_PYTHON_ROOT=str(prefix),
                     PATH=str(root)+':'+os.environ['PATH'],CUDA_VISIBLE_DEVICES=visible)
            env.pop('VAST_PYTHON_OVERLAY',None)
            if explicit is not None:env['VAST_PYTHON_OVERLAY']=str(root/explicit)
            r=subprocess.run(['bash',str(ROOT/'integrations/alpasim/tools/prior_python.sh')],
                             env=env,text=True,capture_output=True)
            return r,root,overlay
    def test_a800_uses_isolated_overlay(self):
        r,root,overlay=self.launch('8.0')
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertEqual(r.stdout,str(overlay)+':'+str(root))
    def test_l40_keeps_original_runtime(self):
        r,root,_=self.launch('8.9');self.assertEqual(r.stdout,str(root))
    def test_cpu_keeps_original_runtime(self):
        r,root,_=self.launch('8.0',visible='');self.assertEqual(r.stdout,str(root))
    def test_explicit_missing_overlay_fails(self):
        r,_,_=self.launch('8.0',explicit='missing')
        self.assertNotEqual(r.returncode,0)
        self.assertIn('overlay',r.stderr.lower())

if __name__=='__main__':unittest.main()
