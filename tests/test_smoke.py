import json, pathlib, unittest
ROOT = pathlib.Path(__file__).resolve().parents[1]
class TestOutputs(unittest.TestCase):
    def test_summary(self):
        s = json.loads((ROOT/"outputs/summary.json").read_text())
        self.assertEqual(s["n"], 731)
        self.assertGreater(s["poisson"]["pearson_dispersion"], 50)
        self.assertTrue(24 < s["negative_binomial"]["temp_peak_c"] < 29)
        self.assertTrue((ROOT/"outputs/time_series_cv.csv").exists())
if __name__ == "__main__":
    unittest.main()
