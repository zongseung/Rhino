import runpy
import unittest
from pathlib import Path

profile = runpy.run_path(str(Path(__file__).with_name("verify-profile.py")))["profile"]
VERIFY = "rihno: verify pos=3 rows=3 keep=2 replay=1 ms=40.00 rc=0"
FINISH = ["gen=1 decoding chunk=2 t/s avg=2 t/s 0.5s",
          "gen=2 decoding chunk=1.0 t/s avg=1.0 t/s 2.000s",
          "chat ctx=0..3:3 gen=2 finish=stop"]


class VerificationLog(unittest.TestCase):
    def test_prefix_and_ordinary_decode(self):
        overall = profile([VERIFY] + FINISH + FINISH)["overall"]
        self.assertEqual(overall, dict(tokens=4, decode_s=4., tokens_s=1., rounds=1,
                                       proposed=2, accepted=1, replays=1,
                                       replay_rows=2, verify_s=.04))

    def test_reject_invalid_rounds(self):
        for group in [[VERIFY], [VERIFY, VERIFY] + FINISH,
                      [VERIFY.replace("rc=0", "rc=1")] + FINISH,
                      [VERIFY.replace("replay=1", "replay=0")] + FINISH,
                      [VERIFY.replace("pos=3", "pos=4")] + FINISH]:
            with self.subTest(group=group), self.assertRaises(ValueError):
                profile(group)


if __name__ == "__main__":
    unittest.main()
