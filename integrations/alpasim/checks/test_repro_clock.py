import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"../../third_party/alpasim/experiments/drift_a_traffic"))
from execution_contract import make_contract, require_query, validate_contract

class TestClock(unittest.TestCase):
    def test_nurec_keeps_old_transaction(self):
        c=make_contract(1_000_000,1_399_999)
        self.assertEqual(c["certified_steps"],3)
        self.assertNotIn("execution_dt_us",c)
        self.assertEqual(c["valid_until_us"],1_300_000)

    def test_native_clock_last_query_is_not_rounded_down(self):
        c=make_contract(2_000_000,2_266_664,266664)
        self.assertEqual(c["certified_steps"],3)
        self.assertEqual(c["valid_until_us"],2_266_664)
        validate_contract(c,2_000_000)
        require_query(c,2_266_664)
        with self.assertRaises(ValueError): require_query(c,2_266_665)

    def test_unsupported_clock_fails_before_publish(self):
        with self.assertRaises(ValueError): make_contract(0,1000000,99999)

if __name__=="__main__":unittest.main()
