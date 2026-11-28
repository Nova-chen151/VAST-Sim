"""Verify the source-bundled TransFuser is discoverable via Alpasim's real API."""
from pathlib import Path
from importlib.metadata import distributions
import unittest
ROOT=Path(__file__).resolve().parents[1]
class TransfuserRegistrationTests(unittest.TestCase):
    def test_transfuser_entrypoint_is_discoverable(self):
        paths=[str(ROOT/'integrations/alpasim/vendor/plugin_metadata')]
        entries=[ep for d in distributions(path=paths) for ep in d.entry_points
                 if ep.group=='alpasim.models' and ep.name=='transfuser']
        self.assertEqual(len(entries),1)
        self.assertEqual(entries[0].value,'alpasim_transfuser:TransfuserModel')
if __name__=='__main__':unittest.main()
