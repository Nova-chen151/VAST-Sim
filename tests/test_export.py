"""EMA completeness checks; execute in the model environment."""
import importlib.util,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
@unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch unavailable')
class EMAExportTests(unittest.TestCase):
    def test_incomplete_ema_is_not_labelled_materialized(self):
        import torch
        from export_checkpoint import validate_ema
        params={'a':torch.zeros(2),'b':torch.zeros(3)}
        with self.assertRaisesRegex(ValueError,'parameter set'):
            validate_ema(params,{'shadow':{'a':torch.zeros(2)}})
    def test_malformed_and_nonfinite_ema_is_rejected(self):
        import torch
        from export_checkpoint import validate_ema
        for bad in (torch.zeros(3),torch.full((2,),float('nan'))):
            with self.assertRaisesRegex(ValueError,'Invalid EMA'):
                validate_ema({'a':torch.zeros(2)},{'shadow':{'a':bad}})
    def test_complete_valid_ema_is_accepted(self):
        import torch
        from export_checkpoint import validate_ema
        validate_ema({'a':torch.zeros(2)},{'shadow':{'a':torch.ones(2)}})
if __name__=='__main__':unittest.main()
