import hashlib
import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pro.model_integrity import (ModelIntegrityError,
                                 resolve_verified_checkpoint,
                                 validate_bundle_compatibility)


class ModelIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=str(ROOT.parent))
        self.root = pathlib.Path(self.temp.name)
        self.outside_temp = tempfile.TemporaryDirectory(dir=str(ROOT.parent))
        self.outside_root = pathlib.Path(self.outside_temp.name)
        self.checkpoint = self.root / "research" / "pro" / "direct3_rf_v1" / "model.joblib"
        self.checkpoint.parent.mkdir(parents=True)
        self.checkpoint.write_bytes(b"trusted-test-checkpoint")
        self.registry_path = self.root / "research" / "pro" / "model_registry.json"
        self.features = ["feature_a", "feature_b"]
        self.classes = ["Non-DoH", "Benign DoH", "Malicious DoH"]
        self.entry = {
            "model_id": "pro-direct3-rf-v1",
            "checkpoint": "research/pro/direct3_rf_v1/model.joblib",
            "checkpoint_sha256": hashlib.sha256(self.checkpoint.read_bytes()).hexdigest(),
            "feature_schema": "test-schema-v1",
            "compatibility": {
                "input_features": self.features,
                "class_order": self.classes,
                "schema": "test-schema-v1",
            },
        }
        self.write_registry()

    def tearDown(self):
        self.temp.cleanup()
        self.outside_temp.cleanup()

    def write_registry(self):
        self.registry_path.write_text(json.dumps({"candidate_models": [self.entry]}), encoding="utf-8")

    def test_resolves_registered_checkpoint_when_hash_matches(self):
        path, entry = resolve_verified_checkpoint(self.root, "pro-direct3-rf-v1")
        self.assertEqual(path, self.checkpoint.resolve())
        self.assertEqual(entry["model_id"], "pro-direct3-rf-v1")

    def test_rejects_modified_checkpoint_before_load(self):
        self.checkpoint.write_bytes(b"modified")
        with self.assertRaisesRegex(ModelIntegrityError, "SHA-256"):
            resolve_verified_checkpoint(self.root, "pro-direct3-rf-v1")

    def test_rejects_checkpoint_path_escape(self):
        outside = self.outside_root / "outside-model.joblib"
        outside.write_bytes(b"outside")
        try:
            self.entry["checkpoint"] = str(outside)
            self.write_registry()
            with self.assertRaisesRegex(ModelIntegrityError, "escapes"):
                resolve_verified_checkpoint(self.root, "pro-direct3-rf-v1")
        finally:
            outside.unlink()

    def test_rejects_bad_or_ambiguous_registry_entry(self):
        self.entry["checkpoint_sha256"] = "not-a-digest"
        self.write_registry()
        with self.assertRaisesRegex(ModelIntegrityError, "malformed"):
            resolve_verified_checkpoint(self.root, "pro-direct3-rf-v1")
        self.entry["checkpoint_sha256"] = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        duplicate = dict(self.entry)
        self.registry_path.write_text(json.dumps({"candidate_models": [self.entry, duplicate]}), encoding="utf-8")
        with self.assertRaisesRegex(ModelIntegrityError, "exactly one"):
            resolve_verified_checkpoint(self.root, "pro-direct3-rf-v1")

    def test_accepts_matching_loaded_bundle_metadata(self):
        bundle = {"features": self.features, "class_names": self.classes, "schema": "test-schema-v1"}
        self.assertTrue(validate_bundle_compatibility(bundle, self.entry))

    def test_rejects_feature_or_class_order_mismatch(self):
        bundle = {"features": list(reversed(self.features)), "class_names": self.classes, "schema": "test-schema-v1"}
        with self.assertRaisesRegex(ModelIntegrityError, "feature order"):
            validate_bundle_compatibility(bundle, self.entry)
        bundle["features"] = self.features
        bundle["class_names"] = list(reversed(self.classes))
        with self.assertRaisesRegex(ModelIntegrityError, "class order"):
            validate_bundle_compatibility(bundle, self.entry)


if __name__ == "__main__":
    unittest.main()
