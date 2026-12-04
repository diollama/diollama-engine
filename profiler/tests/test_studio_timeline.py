"""What the overview keeps of the lanes it joins for drawing."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio_timeline import write_timeline


def overview_of(lanes: dict) -> dict:
    timeline = {
        "end": 20_000, "steps": [[0, 20_000, "prefill 0"]], "layers": [], "nodes": [], "stages": {},
        "dma": [], "dma_bin_us": 1, "lanes": lanes,
    }
    with TemporaryDirectory() as temp:
        home = Path(temp)
        write_timeline(home, timeline)
        return json.loads((home / "timeline.json").read_text())


class LaneProfileTest(unittest.TestCase):
    def test_joined_lane_keeps_its_busy_time_per_overview_cell(self) -> None:
        overview = overview_of({
            # Three bursts closer than the overview's 5 us, then an interval across a cell's edge at 10000.
            "EXECUTE": [[100, 101], [103, 104], [107, 112], [9_996, 10_004]],
            "LOAD": [[100, 112], [9_996, 10_004]],
        })
        self.assertEqual(overview["lanes"]["EXECUTE"], [[100, 112], [9_996, 10_004]])
        self.assertEqual(overview["lanes"]["LOAD"], overview["lanes"]["EXECUTE"])
        # Per joined interval, the busy time in each cell it overlaps: 100..105, 105..110 and 110..115,
        # then 9995..10000 and 10000..10005. LOAD is drawn as it is, so it needs none.
        self.assertEqual(overview["lane_profile"], {"cell_us": 5, "lanes": {"EXECUTE": [[2, 3, 2], [4, 4]]}})
        self.assertEqual(sum(map(sum, overview["lane_profile"]["lanes"]["EXECUTE"])),
                         overview["lane_busy_us"]["EXECUTE"])

    def test_lanes_drawn_as_they_are_have_no_profile(self) -> None:
        overview = overview_of({"EXECUTE": [[100, 101], [200, 204]], "STORE": []})
        self.assertEqual(overview["lanes"]["EXECUTE"], [[100, 101], [200, 204]])
        self.assertNotIn("lane_profile", overview)


if __name__ == "__main__":
    unittest.main()
