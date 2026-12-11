"""Primary-frame mapping from VLM review to original upload order."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import api.bird_frames_service as api  # noqa: E402


class PrimaryFrameTests(unittest.TestCase):
    def build(self, review, frame_order=(2, 0, 1), best_index=2):
        output = {
            "report": {"name": "Palm Warbler", "confidence": 0.8},
            "meta": {"doubao": {"review": review}, "local": {}},
        }
        return api._final_result(
            output, request_id="rid", frame_order=list(frame_order),
            best_index=best_index,
        )

    def test_vlm_frame_maps_back_to_original_order(self):
        result = self.build({"decision": "candidate", "primaryFrameIndex": 2})
        self.assertEqual(result["report"]["bestImageIndex"], 0)
        self.assertEqual(result["meta"]["review"]["primaryFrameIndex"], 2)

    def test_missing_primary_frame_falls_back_to_local_best(self):
        result = self.build({"decision": "candidate"})
        self.assertEqual(result["report"]["bestImageIndex"], 2)

    def test_out_of_range_primary_frame_falls_back(self):
        result = self.build({"decision": "candidate", "primaryFrameIndex": 9})
        self.assertEqual(result["report"]["bestImageIndex"], 2)


if __name__ == "__main__":
    unittest.main()
