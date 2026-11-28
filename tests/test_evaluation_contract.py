"""Whole-scene coverage and identity checks, independent of ML dependencies."""
import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import evaluate
class EvaluationContractTests(unittest.TestCase):
    def test_missing_prediction_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'pred';g=Path(tmp)/'gt';p.mkdir();g.mkdir()
            (g/'a.pkl').touch();(g/'b.pkl').touch();(p/'a.npz').touch()
            with self.assertRaisesRegex(ValueError,'coverage'):
                evaluate.validate_coverage(p,g)
    def test_extra_prediction_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'pred';g=Path(tmp)/'gt';p.mkdir();g.mkdir()
            (g/'a.pkl').touch();(p/'a.npz').touch();(p/'b.npz').touch()
            with self.assertRaisesRegex(ValueError,'coverage'):
                evaluate.validate_coverage(p,g)
    def test_filename_and_embedded_ids_must_match(self):
        for filename,pred,gt in [('a.npz','b','b'),('a.npz','a','b')]:
            with self.assertRaisesRegex(ValueError,'identity'):
                evaluate.validate_identity(Path(filename),pred,gt)
        self.assertEqual(evaluate.validate_identity(Path('a.npz'),'a','a'),'a')
if __name__=='__main__':unittest.main()
