import unittest
from kernel_forge.measurements import summary, read
import tempfile
from pathlib import Path


class Measurements(unittest.TestCase):
    def test_median_and_units(self):
        self.assertEqual(summary([3.0, 1.0, 1.0], 2e6, "GB/s")["rate"], 2.0)
        self.assertEqual(summary([1.,3.],2e6,"GB/s")["median_ms"],3.)
        for samples in [[], [0.0], [-1.0], [float("nan")]]:
            with self.assertRaises(ValueError):
                summary(samples, 10, "GB/s")

    def test_reject_duplicate_or_partial(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bandwidth.csv"
            header = "elements,threads,read_stride,sample,ms,logical_GB_s\n"
            for count in [0, 1, 2]:
                path.write_text(header + "1000000,128,1,1,1,8\n" * count)
                with self.assertRaises(ValueError):
                    read(path)
