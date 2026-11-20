"""Deployment serves the pinned SEM v2 checkpoint for every new analysis."""

import io
import json
import unittest
from unittest.mock import Mock, patch

import test_api
from autosem.web import server
from scripts import service


class ModelSelectionTests(unittest.TestCase):
    setUp = test_api.APITests.setUp
    upload = test_api.APITests.upload
    submit = test_api.APITests.submit
    done = test_api.APITests.done

    def test_status_and_export_match_default_and_explicit_model(self):
        manifest = json.loads((service.ROOT / "weights/manifest.json").read_text())
        identity = {"checkpoint_epoch": manifest["epoch"], "checkpoint_sha256": manifest["sha256"]}
        predict = self.engine.predict

        def predict_with_identity(image, params):
            labels, metadata = predict(image, params)
            return labels, {**metadata, **identity}

        with patch.object(self.engine, "status", return_value={**self.engine.status(), **identity}), patch.object(
            self.engine, "predict", side_effect=predict_with_identity
        ):
            status = self.client.get("/api/status").json()
            self.assertEqual(status["default_model_id"], "finetuned_v2")
            self.assertEqual(set(status["models"]), {"finetuned_v2"})
            self.assertIn("epoch 100", status["models"]["finetuned_v2"]["label"])
            image_id = self.upload()["image_id"]
            for params in ({}, {"model_id": "finetuned_v2"}):
                result = self.done(image_id, **params)["result"]
                self.assertEqual(result["parameters"]["model_id"], "finetuned_v2")
                self.assertEqual(result["model"]["model_id"], "finetuned_v2")
                self.assertEqual(result["model"]["checkpoint_sha256"], manifest["sha256"])
                exported = self.client.get(result["downloads"]["result.json"]).json()
                self.assertEqual(exported["model"], result["model"])

    def test_retired_models_and_missing_weights_do_not_start_runs(self):
        endpoint = f"/api/images/{self.upload()['image_id']}/runs"
        for model_id in ("original", "finetuned", "unknown", None):
            self.assertEqual(self.client.post(endpoint, json={"model_id": model_id}).status_code, 422)
        self.engine.available = False
        self.assertEqual(self.client.post(endpoint, json={}).status_code, 503)
        self.assertFalse(server.RUNS)
        self.assertFalse(self.engine.calls)


def test_service_health_checks_single_deployed_checkpoint():
    config = {"host": "127.0.0.1", "port": 8787}
    manifest = json.loads((service.ROOT / "weights/manifest.json").read_text())
    model = {"checkpoint_available": True, "checkpoint_sha256": manifest["sha256"]}
    result = {**model, "default_model_id": "finetuned_v2", "models": {"finetuned_v2": model}}

    def health(payload):
        opener = Mock()
        opener.open.return_value = io.StringIO(json.dumps(payload))
        with patch.object(service.urllib.request, "build_opener", return_value=opener):
            return service.health(config)

    assert health(result) == result
    assert health({**result, "checkpoint_sha256": "invalid"}) is None
    assert health({**result, "checkpoint_available": False}) is None
    assert health({**result, "models": {"original": model}}) is None
