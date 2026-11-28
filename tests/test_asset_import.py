import importlib.util, pathlib, tempfile, unittest, os
ROOT=pathlib.Path(__file__).resolve().parents[1]
class AssetImportTests(unittest.TestCase):
 def module(self):
  p=ROOT/'scripts/import_alpasim_bundle.py'
  self.assertTrue(p.exists(),'asset importer is required')
  spec=importlib.util.spec_from_file_location('asset_import',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
 def test_weights_and_old_model_source_are_separated(self):
  m=self.module()
  self.assertEqual(m.destination('Ego/SimWAM/weights/a.pt'),'checkpoints/ego/SimWAM/weights/a.pt')
  self.assertEqual(m.destination('assets/prior/model/natural_prior.ckpt'),'checkpoints/vast_sim/womd/best_ema.ckpt')
  self.assertIsNone(m.destination('assets/prior/runtime/src/rasta/model/afm.py'))
 def test_internal_links_follow_relocated_weights_and_source_survives(self):
  m=self.module()
  with tempfile.TemporaryDirectory() as tmp:
   src=pathlib.Path(tmp)/'src';dst=pathlib.Path(tmp)/'VAST'
   p=src/'Ego/A/model.bin';p.parent.mkdir(parents=True);p.write_bytes(b'weights')
   alias=src/'weights/model';alias.parent.mkdir();alias.symlink_to('../Ego/A')
   records=m.import_tree(src,dst,mode='hardlink')
   target=dst/'checkpoints/ego/A/model.bin';self.assertTrue(os.path.samefile(p,target))
   self.assertEqual((dst/'checkpoints/weights/model/model.bin').read_bytes(),b'weights')
   self.assertTrue((dst/'checkpoints/weights/model').resolve().is_relative_to(dst.resolve()))
 def test_conflicting_destination_is_never_overwritten(self):
  m=self.module()
  with tempfile.TemporaryDirectory() as tmp:
   src=pathlib.Path(tmp)/'src';dst=pathlib.Path(tmp)/'VAST'
   p=src/'Ego/A/model.bin';p.parent.mkdir(parents=True);p.write_bytes(b'one')
   q=dst/'checkpoints/ego/A/model.bin';q.parent.mkdir(parents=True);q.write_bytes(b'two')
   with self.assertRaises(FileExistsError):m.import_tree(src,dst,mode='hardlink')
   self.assertEqual(q.read_bytes(),b'two')
 def test_alpamayo15_view_keeps_both_processor_families(self):
  m=self.module()
  with tempfile.TemporaryDirectory() as tmp:
   root=pathlib.Path(tmp).resolve()
   targets={
    'models--nvidia--Cosmos-Reason2-8B':'checkpoints/shared/hub_views/alpamayo2',
    'models--Qwen--Qwen3-VL-8B-Instruct':'checkpoints/shared/alpasim_hf_cache/hub',
    'models--Qwen--Qwen3-VL-2B-Instruct':'checkpoints/shared/alpasim_hf_cache/hub',
   }
   for name,parent in targets.items():
    p=root/parent/name/'config.json';p.parent.mkdir(parents=True);p.write_text(name)
   for rel,target in m.VIEWS.items():m.link_view(root,rel,target)
   for name in targets:
    p=root/'checkpoints/shared/hub_views/alpamayo15'/name/'config.json'
    self.assertTrue(p.exists(),str(p))
    self.assertEqual(p.read_text(),name)
    self.assertTrue(p.resolve().is_relative_to(root))
if __name__=='__main__':unittest.main()

class ImportFailureTests(AssetImportTests):
 def test_nonexistent_source_is_rejected(self):
  m=self.module()
  with tempfile.TemporaryDirectory() as tmp:
   with self.assertRaises((FileNotFoundError,ValueError)):
    m.import_tree(pathlib.Path(tmp)/'missing',pathlib.Path(tmp)/'dst')
 def test_interrupted_copy_leaves_no_published_partial(self):
  from unittest.mock import patch
  m=self.module()
  with tempfile.TemporaryDirectory() as tmp:
   src=pathlib.Path(tmp)/'src';dst=pathlib.Path(tmp)/'dst'
   p=src/'Ego/A/model.bin';p.parent.mkdir(parents=True);p.write_bytes(b'complete')
   def fail(source,target):
    pathlib.Path(target).write_bytes(b'partial')
    raise OSError('simulated disk full')
   with patch.object(m.shutil,'copy2',side_effect=fail):
    with self.assertRaises(OSError):m.import_tree(src,dst,mode='copy')
   self.assertFalse((dst/'checkpoints/ego/A/model.bin').exists())
   m.import_tree(src,dst,mode='copy')
   self.assertEqual((dst/'checkpoints/ego/A/model.bin').read_bytes(),b'complete')
