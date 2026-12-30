"""Tests for listing named objects. The finder is only used when its files are installed."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import adapter  # noqa: E402
import objects  # noqa: E402

FACE = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "image", "face.png")
FILES = adapter._files_dir()
INSTALLED = os.path.isfile(os.path.join(FILES, objects.FINDER_FILES, "model.safetensors"))


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.photo = os.path.join(self.tmp, "in.png")
        Image.new("RGB", (200, 100), (10, 200, 30)).save(self.photo)

    def run_detect(self, path=None, **settings):
        given = {"confidence": 0.35, "limit": 50, **settings}
        out = adapter.invoke({
            "capability": "image.analyze.detect-objects@1",
            "inputs": {"image": {"path": path or self.photo}},
            "settings": given,
            "output_dir": self.tmp,
        })
        item = out["outputs"]["objects"]
        with open(item["path"], encoding="utf-8") as handle:
            return json.load(handle), item

    def stops(self, code, **settings):
        with self.assertRaises(objects.Stop) as caught:
            self.run_detect(**settings)
        self.assertEqual(caught.exception.code, "transformers." + code)
        self.assertTrue(caught.exception.fix)


class TestDetectWithoutModels(Case):
    def test_boxes_are_pixels_and_the_limit_is_kept(self):
        found = [("person", 0.91, [10.2, 20.8, 60.4, 90.1]),
                 ("car", 0.55, [100, 10, 180, 70]),
                 ("dog", 0.4, [1, 1, 20, 20])]
        with mock.patch.object(objects, "find", return_value=found) as asked:
            data, item = self.run_detect(objects="person, car", limit=2)
        asked.assert_called_once()
        self.assertEqual(asked.call_args[0][1], ["person", "car"])
        self.assertEqual(asked.call_args[0][2], 0.35)
        self.assertEqual((data["width"], data["height"], data["count"]), (200, 100, 2))
        self.assertEqual(data["objects"][0], {
            "label": "person", "score": 0.91,
            "box": {"x": 10, "y": 21, "width": 50, "height": 69}})
        self.assertEqual([entry["label"] for entry in data["objects"]], ["person", "car"])
        self.assertEqual(item["props"]["count"], 2)

    def test_a_list_of_names_is_accepted(self):
        with mock.patch.object(objects, "find", return_value=[]):
            data, _ = self.run_detect(objects=["red car", "dog"])
        self.assertEqual(data["objects"], [])
        self.assertEqual(data["count"], 0)

    def test_nothing_to_look_for_is_refused(self):
        self.stops("no-name")
        self.stops("no-name", objects=" , ")

    def test_missing_object_is_an_empty_list(self):
        with mock.patch.object(objects, "find", return_value=[]):
            data, _ = self.run_detect(objects="elephant")
        self.assertEqual(data, {"width": 200, "height": 100, "count": 0, "objects": []})

    def test_depth_does_not_load_the_finder(self):
        with mock.patch.object(objects, "find") as finder, \
                mock.patch.object(adapter, "_load_estimator", side_effect=RuntimeError("depth")):
            with self.assertRaisesRegex(RuntimeError, "depth"):
                adapter.invoke({
                    "capability": adapter.CAPABILITY,
                    "inputs": {"image": {"path": self.photo}},
                    "settings": {},
                    "output_dir": self.tmp,
                })
        finder.assert_not_called()


@unittest.skipUnless(INSTALLED, "the finder is not installed")
class TestDetectWithModels(Case):
    def test_finds_the_person_and_not_the_missing_objects(self):
        data, _ = self.run_detect(FACE, objects="person, elephant, truck", confidence=0.2)
        labels = [entry["label"] for entry in data["objects"]]
        self.assertEqual(labels, ["person"])
        self.assertNotIn("elephant", labels)
        self.assertNotIn("truck", labels)
        box = data["objects"][0]["box"]
        self.assertGreater(data["objects"][0]["score"], 0.2)
        self.assertGreater(box["width"], 20)
        self.assertGreater(box["height"], 20)
        self.assertGreaterEqual(box["x"], 0)
        self.assertGreaterEqual(box["y"], 0)
        self.assertLessEqual(box["x"] + box["width"], data["width"])
        self.assertLessEqual(box["y"] + box["height"], data["height"])
        self.assertNotIn("selector", objects._MODELS)

    def test_default_confidence_does_not_invent_an_elephant(self):
        data, _ = self.run_detect(FACE, objects="elephant")
        self.assertEqual(data["objects"], [])
        self.assertEqual(data["count"], 0)

    def test_long_name_is_refused(self):
        self.stops("long-name", path=FACE, objects="very " * 30 + "old car")


if __name__ == "__main__":
    unittest.main()
