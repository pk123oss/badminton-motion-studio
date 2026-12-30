import tempfile
import unittest
from pathlib import Path

from match_analyzer import (
    FAMILY_NAMES,
    find_event_weights,
    format_events,
    summarize_events,
)


class MatchAnalyzerTests(unittest.TestCase):
    def test_find_event_weights_prefers_override(self):
        root = Path(__file__).resolve().parents[1]
        override = str(root / "custom_events.pt")
        self.assertEqual(find_event_weights(root, root / "models", override), Path(override))

    def test_find_event_weights_discovers_bundled_demo_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "models"
            local = models / "events.pt"
            demo = root / "github/badminton-match-analyzer/demo_run/events.pt"
            self.assertEqual(find_event_weights(root, models), local)
            demo.parent.mkdir(parents=True)
            demo.touch()
            self.assertEqual(find_event_weights(root, models), demo)
            models.mkdir()
            local.touch()
            self.assertEqual(find_event_weights(root, models), local)

    def test_format_and_summarize_events(self):
        raw = [
            {
                "frame": 30,
                "time_s": 1.0,
                "score": 0.92,
                "court_end": "far",
                "court_end_score": 0.95,
                "kind": "serve",
                "family": "serve",
                "family_score": 0.88,
                "family_scores": {"serve": 0.88, "clear": 0.07, "lift": 0.03, "drop": 0.02},
                "side": "forehand",
                "side_score": 0.91,
                "serve_type": "short",
                "serve_type_score": 0.84,
            },
            {
                "frame": 75,
                "time_s": 2.5,
                "score": 0.85,
                "court_end": "near",
                "court_end_score": 0.89,
                "kind": "shot",
                "family": "smash",
                "family_score": 0.79,
                "family_scores": {"smash": 0.79, "clear": 0.12, "drop": 0.06, "drive": 0.03},
                "side": "forehand",
                "side_score": 0.93,
                "serve_type": None,
                "serve_type_score": None,
            },
        ]
        formatted = format_events(raw, fps=30.0)
        self.assertEqual(len(formatted), 2)
        self.assertEqual(formatted[0]["familyName"], FAMILY_NAMES["serve"])
        self.assertEqual(formatted[0]["serveTypeName"], "发小球")
        self.assertEqual(formatted[0]["courtEndName"], "远端")
        self.assertEqual(formatted[1]["familyName"], "杀球")
        self.assertEqual(len(formatted[1]["topFamilies"]), 4)

        summary = summarize_events(formatted)
        self.assertEqual(summary["totalHits"], 2)
        self.assertEqual(summary["byCourtEnd"], {"far": 1, "near": 1})
        self.assertEqual({x["label"] for x in summary["byFamily"]}, {"serve", "smash"})


if __name__ == "__main__":
    unittest.main()
