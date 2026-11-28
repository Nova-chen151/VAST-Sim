"""Validate all shipped renderer profiles without loading weights or ML libraries."""
import hashlib,json,pathlib,subprocess,sys,unittest
ROOT=pathlib.Path(__file__).resolve().parents[1]
class AlpasimProfileTests(unittest.TestCase):
 def test_all_fifteen_profiles_remain_pinned(self):
  profiles=list((ROOT/'configs/alpasim').glob('*/*/profile.json'))
  self.assertEqual(len(profiles),15)
  for p in profiles:
   d=json.loads(p.read_text());self.assertEqual(p.parent.name,d['ego']);self.assertEqual(p.parent.parent.name,d['backend'])
   for name,h in d['sha256'].items():self.assertEqual(hashlib.sha256((p.parent/name).read_bytes()).hexdigest(),h,str(p))
 def test_root_cli_lists_nurec_and_omnidreams_without_runtime(self):
  r=subprocess.run([sys.executable,str(ROOT/'run_alpasim.py'),'list'],capture_output=True,text=True)
  self.assertEqual(r.returncode,0,r.stderr);self.assertEqual(len(r.stdout.strip().splitlines()),9)
  self.assertIn('alpamayo-r1 nurec omnidreams',r.stdout)
 def test_one_prior_implementation_and_one_weight_location(self):
  p=ROOT/'third_party/alpasim/experiments/drift_a_traffic/interactive_flow_prior.py'
  self.assertIn('from vast.runtime import load_model',p.read_text())
  self.assertFalse((ROOT/'integrations/alpasim/source').exists())
  self.assertIn('checkpoints/vast_sim/womd/best_ema.ckpt',(ROOT/'integrations/alpasim/tools/vast.py').read_text())
if __name__=='__main__':unittest.main()
