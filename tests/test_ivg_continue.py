"""CPU checks for the paired denominators and rejection of truncated push trials."""

import json
import tempfile
import unittest
from pathlib import Path

from tools.z01_compare import ivg_continue_report as report


def sample(reached, alive1, end, complete):
    return dict(
        reached=int(reached),
        survived_1s=int(alive1),
        reached_end=int(end),
        complete=int(complete),
        support="left",
        left_knee_pitch_sat=0,
        left_ankle_pitch_sat=0,
        substeps=20,
    )


class ContinuationTests(unittest.TestCase):
    def test_denominators(self):
        ok = sample(1, 1, 1, 1)
        guard = sample(1, 1, 1, 0)
        late = sample(1, 1, 0, 0)
        early = sample(0, 0, 0, 0)
        baseline = dict(kept=ok, lost=ok, gain=late, miss=early, static=guard)
        pushed = dict(kept=ok, lost=late, gain=ok, miss=early, static=guard)
        groups = [baseline] + [pushed] * 6 + [baseline]
        s = report.describe("B", 23001, groups)[1]
        self.assertEqual(
            (
                s["scheduled"],
                s["reached"],
                s["survived_1s"],
                s["reached_end"],
                s["complete"],
            ),
            (5, 4, 4, 3, 2),
        )
        self.assertEqual((s["lost"], s["gained"], s["retained"]), (1, 1, 1))
        self.assertEqual(
            (s["all_start_pct"], s["continuation_pct"], s["retention_pct"]),
            (40.0, 50.0, 50.0),
        )

    def test_common_exposure(self):
        ok = sample(1, 1, 1, 1)
        late = sample(1, 1, 0, 0)
        early = sample(0, 0, 0, 0)
        b = [dict(m=ok, n=ok, o=ok, p=early)] * 8
        a = [dict(m=ok, n=late, o=early, p=ok)] + [
            dict(m=late, n=ok, o=early, p=ok)
        ] * 7
        d = report.paired(b, a, 23001)[1]
        self.assertEqual(d["common_reached"], 2)
        self.assertEqual(d["both_zero_complete"], 1)
        self.assertEqual(d["retention_gap_pp"], 100.0)
        self.assertEqual(d["change_vs_control_pp"], 0.0)

    def test_real_columns_and_invalid_endpoints(self):
        # Use a real seed as a fixture when the local evaluation is present.
        source = Path("logs/z01_robustness/continue01/B/continue_23001.csv")
        if not source.is_file():
            self.skipTest("No local seed available")
        rows = report.table(source)
        meta = json.loads(source.with_suffix(".json").read_text())
        ref = next(
            i for i, r in enumerate(rows) if r["complete"] == "1" and r["branch"] == "1"
        )
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dest = base / "B" / source.name
            dest.parent.mkdir()

            def verify(data):
                report.write(dest, data)
                meta["csv"] = report.digest(dest)
                dest.with_suffix(".json").write_text(json.dumps(meta))
                return report.verify(base, "B", 23001)

            self.assertEqual(len(verify(rows)), 8)
            for changes in (
                {"steps": int(rows[ref]["onset"]) + 55},
                {"hold_sse": 0, "hold_rmse_rad": 0},
                {"pulse_frames": 4},
                {"force_N": 0},
                {"reached": 0},
                {"motion": rows[ref + 1]["motion"]},
                {"cause": "tilt"},
            ):
                broken = rows.copy()
                broken[ref] = {**rows[ref], **changes}
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    verify(broken)


if __name__ == "__main__":
    unittest.main()
