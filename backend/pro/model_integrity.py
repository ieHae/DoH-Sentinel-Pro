"""Verify a model-registry checkpoint before deserializing it.

Joblib artifacts use pickle semantics. Their digest and manifest compatibility
must therefore be checked before ``joblib.load`` is called.
"""
from __future__ import print_function

import hashlib
import hmac
import json
import pathlib
import re


class ModelIntegrityError(RuntimeError):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_verified_checkpoint(app_root, model_id, registry_relative="research/pro/model_registry.json"):
    """Return a verified checkpoint path and entry, refusing paths outside app_root."""
    root = pathlib.Path(app_root).resolve()
    registry_path = (root / registry_relative).resolve()
    try:
        registry_path.relative_to(root)
    except ValueError:
        raise ModelIntegrityError("Model registry path escapes the application root")
    if not registry_path.is_file():
        raise ModelIntegrityError("Model registry is missing")
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelIntegrityError("Model registry is invalid JSON") from exc

    matches = [item for item in registry.get("candidate_models", [])
               if item.get("model_id") == model_id]
    if len(matches) != 1:
        raise ModelIntegrityError("Expected exactly one registered model entry")
    entry = matches[0]
    relative = entry.get("checkpoint")
    if not isinstance(relative, str) or not relative.strip():
        raise ModelIntegrityError("Registered checkpoint path is missing")
    checkpoint = (root / relative).resolve()
    try:
        checkpoint.relative_to(root)
    except ValueError:
        raise ModelIntegrityError("Registered checkpoint escapes the application root")
    if not checkpoint.is_file():
        raise ModelIntegrityError("Registered checkpoint file is missing")

    expected = entry.get("checkpoint_sha256")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise ModelIntegrityError("Registered checkpoint SHA-256 is missing or malformed")
    actual = sha256_file(checkpoint)
    if not hmac.compare_digest(actual.lower(), expected.lower()):
        raise ModelIntegrityError("Checkpoint SHA-256 does not match the model registry")
    return checkpoint, entry


def validate_bundle_compatibility(bundle, entry):
    """Validate deserialized feature/class/schema fields against the signed-by-hash registry."""
    if not isinstance(bundle, dict):
        raise ModelIntegrityError("Checkpoint bundle has an unexpected type")
    compatibility = entry.get("compatibility") or {}
    expected_features = compatibility.get("input_features")
    expected_classes = compatibility.get("class_order")
    expected_schema = compatibility.get("schema") or entry.get("feature_schema")
    if not isinstance(expected_features, list) or not expected_features:
        raise ModelIntegrityError("Model registry has no compatible feature list")
    if bundle.get("features") != expected_features:
        raise ModelIntegrityError("Checkpoint feature order does not match the model registry")
    if not isinstance(expected_classes, list) or bundle.get("class_names") != expected_classes:
        raise ModelIntegrityError("Checkpoint class order does not match the model registry")
    if bundle.get("schema") != expected_schema:
        raise ModelIntegrityError("Checkpoint schema does not match the model registry")
    return True
