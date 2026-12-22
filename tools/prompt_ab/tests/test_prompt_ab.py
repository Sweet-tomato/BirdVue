# -*- coding: utf-8 -*-
"""prompt_ab tests: no API, no model weights, no credentials."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("prompt_ab", HERE.parent / "prompt_ab.py")
prompt_ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prompt_ab)

VARIANTS = HERE.parent / "variants.example.json"
LABELS = HERE.parent / "labels.example.csv"


def local_result():
    return {
        "image": "frame0.jpg", "qualityScore": 90,
        "birdFocus": {"box": [1, 1, 10, 10], "score": 0.9,
                      "originalTop1": {"stableId": "s1"}, "focusTop1": {"stableId": "s1"}},
        "globalBioCLIP": {"regionAdjustedTop5": [
            {"stableId": "s1", "scientificName": "Alpha beta", "commonName": "Alpha", "family": "Fam",
             "familyEnglishName": "Family", "genus": "Alpha", "adjustedSimilarity": 0.6},
            {"stableId": "s2", "scientificName": "Gamma delta", "commonName": "Gamma", "family": "Fam",
             "familyEnglishName": "Family", "genus": "Gamma", "adjustedSimilarity": 0.5},
        ]},
        "pipelineConfig": {"reviewMinimumSupportingFeatures": 3, "reviewForceCandidate": True,
                           "reviewForceAllowsUnknown": True, "reviewMaxCandidates": 3},
        "risk": {"needsReview": True, "blockingReasons": []},
        "sceneRouter": {"route": "bird"},
        "frameGate": {"enabled": True, "indexes": [0, 1], "sentIndexes": [0, 1], "scores": [0.9, 0.8]},
        # Boxes large enough for _tight_crop (longest side >= 120 after padding), so the
        # fixture exercises the real crop path: one crop per event frame.
        "frameFocus": [{"score": 0.9, "box": [120, 100, 400, 360]},
                       {"score": 0.8, "box": [130, 110, 410, 370]}],
        "candidateTraits": [
            {"stableId": "s1", "traitText": "red bill as in Alpha beta; dark cheek"},
            {"stableId": "s2", "traitText": "green body as in Gamma delta"},
        ],
    }


def make_event(tmp, event_id="evt_0001"):
    Path(tmp).mkdir(parents=True, exist_ok=True)
    original = Path(tmp) / "frame0.jpg"
    Image.new("RGB", (640, 480), (80, 100, 60)).save(original)
    second = Path(tmp) / "frame1.jpg"
    Image.new("RGB", (640, 480), (90, 110, 70)).save(second)
    return {"id": event_id, "local": local_result(), "qualityScore": 90, "reviewTrigger": "risk",
            "images": {"original": str(original), "event": [str(original), str(second)]}}


def slots_of(local):
    """Program-provided slots in their real (hash) order: what the model actually sees."""
    doubao_report, _bird_cli = prompt_ab.load_pipeline()
    return doubao_report.candidate_context(local)["candidateSlots"]


def model_answer(local, wanted="Alpha beta", decision="candidate"):
    """A self-consistent model answer: production resolves the name from candidateRank,
    so the rank must point at the slot that holds ``wanted``."""
    rank = next(s["rank"] for s in slots_of(local) if s["scientificName"] == wanted)
    name = next(s["commonName"] for s in slots_of(local) if s["scientificName"] == wanted)
    # Evidence must distinguish the chosen slot from a DIFFERENT slot (production rule).
    other_ranks = [s["rank"] for s in slots_of(local) if s["scientificName"] != wanted]
    features = [
        {"feature": f, "status": "supports", "diagnosticity": "species_specific",
         "distinguishesFromCandidateRanks": other_ranks, "detail": ""}
        for f in ("bill", "eye_ring", "crest", "face_head_pattern", "wing_marks", "tail_shape", "body_color", "eye_skin")
    ]
    report = {key: 0 for key in ()}
    report.update({"qualityScore": 90, "canIdentify": True, "name": name, "categories": wanted, "alias": "",
                   "confidence": 0.9, "bird": True, "animal": False, "person": False, "squirrel": False,
                   "snake": False, "raccoon": False, "rattus": False, "opossum": False, "flock": False})
    # A non-candidate decision must not carry a rank (production clears it and notes it).
    rank = None if decision != "candidate" else rank
    name = "Unknown Bird" if decision == "reject_all" else name
    return {"report": report, "review": {"decision": decision, "candidateRank": rank, "notes": "x",
                                         "observedFeatures": features}}


class FakeClient:
    """Answers from a scripted table keyed by (variant name -> answer); counts calls."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = 0

    def post(self, payload):
        self.calls += 1
        static = payload["input"][0]["content"][0]["text"]
        variant = "B_structure" if static.startswith("你是一名鸟类图像审核代理。请按") else "A"
        if payload.get("reasoning", {}).get("effort") == "low":
            variant = "G_reasoning_low"
        if any("补充门槛" in item.get("text", "") for _m, _c, item in prompt_ab.text_parts(payload)):
            variant = "E_abstain_strict"
        return {"text": json.dumps(self.answers[variant], ensure_ascii=False), "usage": {"input_tokens": 10, "output_tokens": 5}}


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.doubao_report, self.bird_cli = prompt_ab.load_pipeline()

    def test_capture_is_the_production_request_without_http(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = prompt_ab.capture_payload(make_event(tmp), self.doubao_report)
        self.assertEqual(payload["model"], self.doubao_report.DEFAULT_MODEL)
        # Two event frames, and one crop per frame because both boxes are large enough.
        self.assertEqual(len(prompt_ab.image_digests(payload)[1]), 4, "two event frames + two crops")
        static = payload["input"][0]["content"][0]["text"]
        self.assertIn("鸟类图像审核代理", static)
        self.assertIn("Tag codes", static)
        self.assertIn("Alpha beta", payload["input"][0]["content"][1]["text"])
        # The credential lookup was restored and never used.
        self.assertNotIn("capture-only", json.dumps(payload, ensure_ascii=False))

    def test_capture_error_is_reported_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            event = make_event(tmp)
            event["images"]["original"] = str(Path(tmp) / "missing.jpg")
            with self.assertRaises(prompt_ab.CaptureError):
                prompt_ab.capture_payload(event, self.doubao_report)


class VariantTests(unittest.TestCase):
    def setUp(self):
        self.doubao_report, self.bird_cli = prompt_ab.load_pipeline()
        self.tmp = tempfile.TemporaryDirectory()
        self.payload = prompt_ab.capture_payload(make_event(self.tmp.name), self.doubao_report)
        self.base_dir = VARIANTS.parent

    def tearDown(self):
        self.tmp.cleanup()

    def test_baseline_copy_is_byte_identical(self):
        variant = {"name": "X", "ops": []}
        self.assertEqual(prompt_ab.apply_variant(self.payload, variant, self.base_dir), self.payload)

    def test_every_example_variant_applies(self):
        for variant in prompt_ab.load_variants(VARIANTS):
            with self.subTest(variant=variant["name"]):
                out = prompt_ab.apply_variant(self.payload, variant, self.base_dir)
                self.assertNotEqual(prompt_ab.cache_key(prompt_ab.image_digests(out)[0]),
                                    prompt_ab.cache_key(prompt_ab.image_digests(self.payload)[0]))

    def test_structure_variant_keeps_tag_guide_and_changes_only_static(self):
        variant = {"name": "X", "ops": [{"op": "replace_system_static", "file": "system_structured_zh.txt"}]}
        out = prompt_ab.apply_variant(self.payload, variant, self.base_dir)
        static = out["input"][0]["content"][0]["text"]
        self.assertIn("Tag codes", static)
        self.assertNotEqual(static, self.payload["input"][0]["content"][0]["text"])
        self.assertEqual(out["input"][0]["content"][1]["text"], self.payload["input"][0]["content"][1]["text"])

    def test_strip_traits_removes_hints_but_keeps_names(self):
        out = prompt_ab.apply_variant(self.payload, {"name": "X", "ops": [{"op": "strip_traits"}]}, self.base_dir)
        dynamic = out["input"][0]["content"][1]["text"]
        self.assertIn("Alpha beta", dynamic)
        self.assertNotIn("red bill as in Alpha beta", dynamic)
        self.assertIn("red bill as in Alpha beta", self.payload["input"][0]["content"][1]["text"])

    def test_rotate_slots_moves_first_slot_last(self):
        def names(payload):
            for _m, _c, item in prompt_ab.text_parts(payload):
                line, data = prompt_ab._find_candidate_json(str(item.get("text") or ""))
                if data:
                    return [s["scientificName"] for s in data["candidateSlots"]]
        out = prompt_ab.apply_variant(self.payload, {"name": "X", "ops": [{"op": "rotate_slots"}]}, self.base_dir)
        self.assertEqual(names(out), names(self.payload)[1:] + names(self.payload)[:1])

    def test_image_ops(self):
        cheap = prompt_ab.apply_variant(self.payload, {"name": "X", "ops": [
            {"op": "image_detail", "apply_to": "first", "detail": "low"}, {"op": "max_images", "count": 2}]}, self.base_dir)
        images = [item for item in cheap["input"][1]["content"] if item.get("type") == "input_image"]
        self.assertEqual(len(images), 2)
        self.assertEqual(images[0]["detail"], "low")
        # Labels of dropped images are dropped too; the leading instruction stays.
        texts = [item["text"] for item in cheap["input"][1]["content"] if item.get("type") == "input_text"]
        self.assertTrue(texts[0].startswith("这是同一相机事件"))
        self.assertFalse(any("鸟体特写 2" in text for text in texts))

    def test_replace_text_must_match(self):
        with self.assertRaises(ValueError):
            prompt_ab.apply_variant(self.payload, {"name": "X", "ops": [{"op": "replace_text", "find": "no such text", "replace": "y"}]}, self.base_dir)

    def test_variant_names_are_validated(self):
        bad = HERE / "bad_variants.json"
        bad.write_text(json.dumps([{"name": "A", "ops": []}]), encoding="utf-8")
        try:
            with self.assertRaises(ValueError):
                prompt_ab.load_variants(bad)
        finally:
            bad.unlink()


class RunAndScoreTests(unittest.TestCase):
    def test_run_and_score_with_fake_client(self):
        doubao_report, bird_cli = prompt_ab.load_pipeline()
        with tempfile.TemporaryDirectory() as tmp:
            events_file = Path(tmp) / "events.jsonl"
            with events_file.open("w", encoding="utf-8") as handle:
                handle.write(json.dumps(make_event(tmp, "evt_0001"), ensure_ascii=False) + "\n")
            variants = prompt_ab.load_variants(VARIANTS)
            only = {"B_structure", "G_reasoning_low", "E_abstain_strict"}
            events = prompt_ab.load_events(events_file)
            tasks = prompt_ab.build_tasks(events, variants, VARIANTS.parent, doubao_report, bird_cli, 1, only)
            names = {task["variant"] for task in tasks if "payload" in task}
            self.assertEqual(names, {"A"} | only)
            self.assertFalse(any("error" in task for task in tasks), tasks)
            # Dry run never calls the client.
            store = prompt_ab.ResponseStore(Path(tmp) / "run" / "responses.jsonl")
            summary = prompt_ab.run(tasks, store, None, 2, None)
            self.assertEqual(summary["ok"], 0)
            self.assertEqual(summary["skipped"], len(tasks))
            # Live run with a scripted client: A and G pick the right species, B picks the wrong one, E abstains.
            answers = {
                "A": model_answer(events[0]["local"]),
                "G_reasoning_low": model_answer(events[0]["local"]),
                "B_structure": model_answer(events[0]["local"], wanted="Gamma delta"),
                "E_abstain_strict": model_answer(events[0]["local"], decision="reject_all"),
            }
            client = FakeClient(answers)
            # The dry run stores nothing, so all four arms are billed now; the cap of 4 allows them all.
            summary = prompt_ab.run(tasks, store, client, 1, max_calls=4)
            self.assertEqual((summary["ok"], summary["cached"]), (4, 0))
            self.assertEqual(client.calls, 4)
            # Re-running the same matrix is served entirely from the cache.
            summary = prompt_ab.run(tasks, store, client, 1, max_calls=4)
            self.assertEqual((summary["ok"], summary["cached"]), (0, 4))
            self.assertEqual(client.calls, 4, "a cached matrix is not billed again")
            # Scoring against labels.
            labels_file = Path(tmp) / "labels.csv"
            labels_file.write_text("id,truth_name,truth_decision,band\nevt_0001,Alpha beta,species,high\n", encoding="utf-8")
            metrics = prompt_ab.score(store, prompt_ab.load_labels(labels_file), variants, doubao_report,
                                      {e["id"]: e for e in events}, seed=1)
            per = metrics["per_variant"]
            self.assertEqual(per["A"]["accuracy"], 1.0)
            self.assertEqual(per["B_structure"]["accuracy"], 0.0)
            self.assertEqual(per["E_abstain_strict"]["abstain_rate"], 1.0)
            self.assertEqual(per["B_structure"]["flip_rate"], 1.0)
            self.assertEqual(per["A"]["input_tokens"], 10)
            self.assertEqual(metrics["slices"]["band"]["A"]["high"]["accuracy"], 1.0)
            report = prompt_ab.render_report(metrics, "t", {v["name"]: v["axis"] for v in variants}, True)
            self.assertIn("| A |", report)
            self.assertIn("B_structure", report)

    def test_labels_without_truth_name_are_ignored(self):
        self.assertTrue(prompt_ab.is_correct({"name": "Alpha", "categories": "Alpha beta"}, {"truth_name": "alpha beta"}))
        self.assertFalse(prompt_ab.is_correct({"name": "Alpha", "categories": "Alpha beta"}, {"truth_name": "gamma delta"}))
        self.assertTrue(prompt_ab.is_correct({"name": "Unknown Bird"}, {"truth_decision": "unknown"}))
        self.assertFalse(prompt_ab.is_correct({"name": "Alpha", "categories": "Alpha beta"}, {"truth_decision": "unknown"}))

    def test_mcnemar_and_bootstrap(self):
        self.assertEqual(prompt_ab._mcnemar_p(0, 0), 1.0)
        self.assertEqual(prompt_ab._mcnemar_p(8, 0), 0.0078)
        ci = prompt_ab._bootstrap_delta([(True, False)] * 10 + [(True, True)] * 10)
        self.assertLess(ci[1], 0)
        self.assertIsNone(prompt_ab._bootstrap_delta([(True, False)]))


class ScenarioTests(unittest.TestCase):
    """Conditional (scenario) variants: only matching events run, and are compared
    against the baseline on exactly those events."""

    def edge_event(self, tmp, event_id, clipped=2, occupancy=0.35):
        event = make_event(Path(tmp) / event_id, event_id)
        event["local"]["frameFocus"][0].update({"clippedEdges": clipped, "birdOccupancy": occupancy})
        return event

    def test_edge_partial_needs_a_large_edge_touching_box(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(prompt_ab.scenario_edge_partial(self.edge_event(tmp, "a"))[0])
            self.assertFalse(prompt_ab.scenario_edge_partial(self.edge_event(tmp, "b", clipped=1, occupancy=0.10))[0],
                             "small bird at the edge: body is not cut off")
            self.assertFalse(prompt_ab.scenario_edge_partial(self.edge_event(tmp, "c", clipped=0))[0],
                             "large bird away from the edge")
            untouched = make_event(tmp, "d")
            untouched["local"]["frameFocus"][0].update({"clippedEdges": 3, "birdOccupancy": 0.9, "score": 0.01})
            self.assertFalse(prompt_ab.scenario_edge_partial(untouched)[0], "below the detection threshold: ignored")

    def test_backlit_is_measured_from_the_image(self):
        from PIL import Image, ImageDraw
        with tempfile.TemporaryDirectory() as tmp:
            event = make_event(tmp, "a")
            box = event["local"]["frameFocus"][0]["box"]
            bright = Image.new("RGB", (640, 480), (210, 210, 205))
            ImageDraw.Draw(bright).rectangle(box, fill=(15, 15, 15))
            stats = prompt_ab.luminance_stats(bright, box)
            self.assertLess(stats["box_mean"], 30)
            self.assertGreater(stats["ring_mean"], 190)
            self.assertLessEqual(stats["box_mean"] / stats["ring_mean"], 0.6)
            flat = Image.new("RGB", (640, 480), (120, 120, 120))
            flat_stats = prompt_ab.luminance_stats(flat, box)
            self.assertAlmostEqual(flat_stats["box_mean"] / flat_stats["ring_mean"], 1.0, places=2)
            # Through the event interface: a flat image is not backlit.
            event["images"]["original"] = str(Path(tmp) / "flat.jpg")
            flat.save(event["images"]["original"])
            applies, reason = prompt_ab.scenario_backlit(event)
            self.assertFalse(applies, reason)

    def test_conditional_variant_only_runs_on_matching_events(self):
        doubao_report, bird_cli = prompt_ab.load_pipeline()
        with tempfile.TemporaryDirectory() as tmp:
            matching = self.edge_event(tmp, "evt_match")
            other = make_event(Path(tmp) / "evt_other", "evt_other")
            variants = [{"name": "K", "when": "edge_partial", "ops": [{"op": "append_system", "text": "x"}]}]
            tasks = prompt_ab.build_tasks([matching, other], variants, tmp, doubao_report, bird_cli, 1, None)
            runnable = {(t["variant"], t["event"]) for t in tasks if "payload" in t}
            self.assertEqual(runnable, {("A", "evt_match"), ("A", "evt_other"), ("K", "evt_match")})
            skipped = [t for t in tasks if t.get("not_applicable")]
            self.assertEqual([(t["variant"], t["event"]) for t in skipped], [("K", "evt_other")])
            counts = prompt_ab.scenario_counts(tasks, variants)["K"]
            self.assertEqual((counts["applies"], counts["events"]), (1, 2))
            with self.assertRaises(ValueError):
                prompt_ab.scenario_applies("no_such_scenario", matching)

    def test_conditional_variant_is_compared_with_baseline_on_the_same_events(self):
        doubao_report, bird_cli = prompt_ab.load_pipeline()
        with tempfile.TemporaryDirectory() as tmp:
            events = [self.edge_event(tmp, "evt_match"), make_event(Path(tmp) / "evt_other", "evt_other")]
            # Different pixels, otherwise both baseline requests are identical and the
            # cache (correctly) answers the second one without a call.
            for index, path in enumerate(events[1]["images"]["event"]):
                Image.new("RGB", (640, 480), (40 + index, 60, 150)).save(path)
            events_file = Path(tmp) / "events.jsonl"
            with events_file.open("w", encoding="utf-8") as handle:
                for event in events:
                    handle.write(json.dumps(event, ensure_ascii=False) + "\n")
            variants = [{"name": "K", "when": "edge_partial", "ops": [{"op": "append_system", "text": "x"}]}]
            tasks = prompt_ab.build_tasks(events, variants, tmp, doubao_report, bird_cli, 1, None)
            store = prompt_ab.ResponseStore(Path(tmp) / "run" / "responses.jsonl")

            class Client:
                calls = 0

                def post(self, payload):
                    Client.calls += 1
                    variant = "K" if any("x" == item.get("text") for _m, _c, item in prompt_ab.text_parts(payload)) else "A"
                    # Baseline is right on both events; the variant is wrong on the one it runs on.
                    wanted = "Gamma delta" if variant == "K" else "Alpha beta"
                    return {"text": json.dumps(model_answer(local_result(), wanted=wanted), ensure_ascii=False), "usage": {}}

            summary = prompt_ab.run(tasks, store, Client(), 1, None)
            self.assertEqual(summary["ok"], 3)
            labels_file = Path(tmp) / "labels.csv"
            labels_file.write_text("id,truth_name\nevt_match,Alpha beta\nevt_other,Alpha beta\n", encoding="utf-8")
            metrics = prompt_ab.score(store, prompt_ab.load_labels(labels_file), variants, doubao_report,
                                      {e["id"]: e for e in events}, seed=1)
            per = metrics["per_variant"]
            self.assertEqual(per["A"]["accuracy"], 1.0)
            self.assertEqual(per["A"]["labelled_n"], 2)
            self.assertEqual(per["K"]["accuracy"], 0.0)
            self.assertEqual(per["K"]["labelled_n"], 1, "the variant is only scored on the event it ran on")
            self.assertEqual(per["K"]["same_events_baseline_accuracy"], 1.0)
            self.assertEqual(per["K"]["delta_accuracy"], -1.0)
            report = prompt_ab.render_report(metrics, "t", {"K": "场景"}, True)
            self.assertIn("| K | 场景 | edge_partial |", report)
            self.assertIn("同一批事件上的基线", report)


class CliTests(unittest.TestCase):
    def test_show_plan_and_report_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            events_file = Path(tmp) / "events.jsonl"
            with events_file.open("w", encoding="utf-8") as handle:
                handle.write(json.dumps(make_event(tmp), ensure_ascii=False) + "\n")
            run_dir = Path(tmp) / "run"
            self.assertEqual(prompt_ab.main(["--events", str(events_file), "--run-dir", str(run_dir), "plan",
                                             "--only", "C_no_traits"]), 0)
            self.assertEqual(prompt_ab.main(["--events", str(events_file), "--run-dir", str(run_dir), "show",
                                             "--event", "evt_0001", "--variant", "C_no_traits"]), 0)
            self.assertEqual(prompt_ab.main(["--events", str(events_file), "--run-dir", str(run_dir), "run",
                                             "--live"]), 3, "no credentials -> refuse without calling")
            self.assertFalse((run_dir / "responses.jsonl").exists())
            self.assertEqual(prompt_ab.main(["--events", str(events_file), "--run-dir", str(run_dir), "report"]), 0)


if __name__ == "__main__":
    unittest.main()
