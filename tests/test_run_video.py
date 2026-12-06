import subprocess
import sys
import unittest


class RunVideoTestCase(unittest.TestCase):
    def test_simulation_counts_in_and_out(self):
        out = subprocess.run(
            [sys.executable, "run_video.py", "--simulate", "20"],
            capture_output=True, text=True, check=True,
        ).stdout
        self.assertIn("unique objects: 2", out)
        self.assertIn("line in: 1  out: 1", out)


if __name__ == "__main__":
    unittest.main()
