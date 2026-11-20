"""Deterministic API/measurement checks using a fake engine, not a model benchmark."""
import csv
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image
import tifffile
from fastapi.testclient import TestClient

from autosem.web import server


class FakeEngine:
    def __init__(self):
        self.calls = []
        self.available = True
        self.error = None

    def status(self):
        return {"model": "TEST_FAKE_NOT_BENCHMARK", "version": "test", "device": "cpu",
                "checkpoint_available": self.available, "loaded": False}

    def predict(self, image, params):
        self.calls.append((image.shape, dict(params)))
        if self.error:
            raise self.error
        height, width = image.shape[:2]
        labels = np.zeros((height, width), dtype=np.uint32)
        labels[:height // 2, :width // 2] = 7
        labels[:height // 2, width // 2:] = 70000
        return labels, {"model": "TEST_FAKE_NOT_BENCHMARK", "inference_seconds": 0.001}


class APITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.engine = FakeEngine()
        self.patches = patch.multiple(server, RUNTIME=Path(self.temp.name), ENGINE=self.engine,
                                      IMAGES={}, RUNS={}, COMPUTE_SLOTS=threading.BoundedSemaphore(3))
        self.patches.start()
        self.addCleanup(self.patches.stop)
        self.client = TestClient(server.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def upload(self, width=64, height=64):
        buffer = io.BytesIO()
        Image.new("RGB", (width, height), (45, 65, 85)).save(buffer, format="PNG")
        response = self.client.post("/api/images", files={"file": ("example.png", buffer.getvalue(), "image/png")})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def submit(self, image_id, **params):
        response = self.client.post(f"/api/images/{image_id}/runs", json=params)
        self.assertEqual(response.status_code, 202, response.text)
        run_id = response.json()["run_id"]
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            result = self.client.get(f"/api/runs/{run_id}").json()
            if result["status"] in {"done", "error"}:
                return result
            time.sleep(0.01)
        self.fail("Fake-engine job did not terminate")

    def done(self, image_id, **params):
        result = self.submit(image_id, **params)
        self.assertEqual(result["status"], "done", result)
        return result

    def test_upload_evicts_oldest_image_and_runs_in_same_session(self):
        other = self.upload()["image_id"]
        self.client.cookies.clear()
        oldest = self.upload()["image_id"]
        run = self.done(oldest)
        retained = [self.upload()["image_id"] for _ in range(12)]
        self.assertEqual(set(server.IMAGES), {other, *retained})
        self.assertEqual(self.client.get(f"/api/images/{oldest}").status_code, 404)
        self.assertEqual(self.client.get(f"/api/runs/{run['run_id']}").status_code, 404)
        self.assertFalse((server.RUNTIME / oldest).exists())

    def test_original_coordinates_crop_and_scaled_parameters(self):
        image = self.upload(1024, 80)
        run = self.done(image["image_id"], content_height=64, max_side=512, diameter=40, min_size=20)
        result = run["result"]
        self.assertEqual((result["width"], result["height"], result["content_height"]), (1024, 80, 64))
        self.assertEqual(result["count"], 2)
        self.assertEqual(self.engine.calls[0][0], (32, 512, 3))
        self.assertEqual(self.engine.calls[0][1]["diameter"], 20)
        self.assertEqual(self.engine.calls[0][1]["min_size"], 5)
        self.assertEqual([row["area_px2"] for row in result["instances"]], [16384, 16384])
        self.assertAlmostEqual(result["coverage"], 0.5)
        labels = np.load(io.BytesIO(self.client.get(result["downloads"]["labels.npy"]).content), allow_pickle=False)
        expected = np.zeros((80, 1024), dtype=np.uint32)
        expected[:32, :512] = 7
        expected[:32, 512:] = 70000
        np.testing.assert_array_equal(labels, expected)

    def test_thin_image_resize_is_rejected_instead_of_stretched(self):
        image = self.upload(4096, 16)
        response = self.client.post(f'/api/images/{image["image_id"]}/runs', json={"max_side": 512})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.engine.calls, [])
        self.done(image["image_id"], max_side=0)
        self.assertEqual(self.engine.calls[0][0], (16, 4096, 3))

    def test_calibrate_recalculates_without_rerun_and_new_image_is_uncalibrated(self):
        image = self.upload()
        run = self.done(image["image_id"])
        original = run["result"]["instances"][0]
        self.assertEqual(run["result"]["unit"], "px")
        self.assertNotIn("area_nm2", original)
        response = self.client.post(f'/api/images/{image["image_id"]}/calibration', json={"bar_px": 40, "value": 100, "unit": "nm"})
        self.assertEqual(response.status_code, 200)
        calibrated = self.client.get(f'/api/runs/{run["run_id"]}').json()["result"]
        row = calibrated["instances"][0]
        self.assertEqual(calibrated["unit"], "nm")
        self.assertAlmostEqual(row["area_nm2"], original["area_px2"] * 6.25)
        self.assertAlmostEqual(row["equivalent_diameter_nm"], original["equivalent_diameter_px"] * 2.5)
        self.assertEqual(len(self.engine.calls), 1)
        self.assertIsNone(self.upload()["calibration"])
        self.client.post(f'/api/images/{image["image_id"]}/calibration', json={"clear": True})
        self.assertEqual(self.client.get(f'/api/runs/{run["run_id"]}').json()["result"]["unit"], "px")

    def test_scalebar_candidate_does_not_apply_calibration(self):
        image = self.upload()
        candidate = {"found": True, "bar_px": 40, "value": 100, "unit": "nm", "pixel_size_nm": 2.5, "confidence": 0.99}
        with patch.object(server, "detect_scale_bar", return_value=candidate):
            response = self.client.post(f'/api/images/{image["image_id"]}/scalebar')
        self.assertEqual(response.json(), candidate)
        self.assertIsNone(self.client.get(f'/api/images/{image["image_id"]}').json()["calibration"])

    def test_exclude_restore_and_bundle_exports_stay_consistent(self):
        run = self.done(self.upload()["image_id"])
        url = f'/api/runs/{run["run_id"]}'
        response = self.client.post(url + "/exclude", json={"instance_ids": [70000]})
        result = response.json()["result"]
        self.assertEqual((result["count"], result["raw_count"], result["excluded_count"]), (1, 2, 1))
        self.assertEqual(result["border_count"], 1)
        self.assertEqual(sum(result["histogram"]["counts"]), 1)
        self.assertEqual(result["coverage"], 0.25)
        archive = zipfile.ZipFile(io.BytesIO(self.client.get(result["downloads"]["bundle.zip"]).content))
        self.assertEqual(set(archive.namelist()), {"result.json", "measurements.csv", "labels.tiff", "labels.npy", "overlay.png", "original.png"})
        self.assertEqual(json.loads(archive.read("result.json"))["count"], 1)
        labels = np.load(io.BytesIO(archive.read("labels.npy")), allow_pickle=False)
        tiff = tifffile.imread(io.BytesIO(archive.read("labels.tiff")))
        self.assertEqual(tiff.dtype, np.uint32)
        np.testing.assert_array_equal(labels, tiff)
        self.assertEqual(set(np.unique(labels)), {0, 7})
        csv_rows = list(csv.DictReader(io.StringIO(archive.read("measurements.csv").decode("utf-8-sig"))))
        self.assertEqual([row["excluded"] for row in csv_rows], ["False", "True"])
        self.assertEqual(self.client.post(url + "/exclude", json={"instance_ids": [123]}).status_code, 422)
        restored = self.client.post(url + "/exclude", json={"instance_ids": []}).json()["result"]
        self.assertEqual(restored["count"], 2)
        self.assertEqual(restored["coverage"], 0.5)
        tiff = tifffile.imread(io.BytesIO(self.client.get(restored["downloads"]["labels.tiff"]).content))
        self.assertEqual(tiff.dtype, np.uint32)
        self.assertEqual(set(np.unique(tiff)), {0, 7, 70000})
        np.testing.assert_array_equal(server.RUNS[run["run_id"]].labels, tiff)
        self.assertEqual(len(self.engine.calls), 1)

    def test_other_session_cannot_read_mutate_or_download(self):
        image = self.upload()
        run = self.done(image["image_id"])
        with TestClient(server.app) as stranger:
            for path in (f'/api/images/{image["image_id"]}', image["image_url"], f'/api/runs/{run["run_id"]}', *run["result"]["downloads"].values()):
                with self.subTest(path=path):
                    self.assertEqual(stranger.get(path).status_code, 404)
            self.assertEqual(stranger.post(f'/api/images/{image["image_id"]}/scalebar').status_code, 404)
            self.assertEqual(stranger.post(f'/api/images/{image["image_id"]}/calibration', json={"pixel_size_nm": 2}).status_code, 404)
            self.assertEqual(stranger.post(f'/api/runs/{run["run_id"]}/exclude', json={"instance_ids": []}).status_code, 404)
            self.assertEqual(stranger.post(f'/api/images/{image["image_id"]}/runs', json={}).status_code, 404)

    def test_cross_origin_posts_rejected_including_scheme_change(self):
        image = self.upload()
        path = f'/api/images/{image["image_id"]}/calibration'
        for origin in ("https://evil.example", "https://testserver", "http://testserver:444", "null"):
            with self.subTest(origin=origin):
                response = self.client.post(path, json={"pixel_size_nm": 2}, headers={"Origin": origin})
                self.assertEqual(response.status_code, 403)
        self.assertEqual(self.client.post(path, json={"pixel_size_nm": 2}, headers={"Origin": "http://testserver"}).status_code, 200)

    def test_invalid_finite_bounds_and_unknown_parameters_rejected(self):
        image = self.upload()
        for payload in ({"pixel_size_nm": 0}, {"pixel_size_nm": -1}, {"pixel_size_nm": float("nan")},
                        {"pixel_size_nm": float("inf")}, {"bar_px": 0, "value": 100, "unit": "nm"},
                        {"bar_px": 200, "value": 100, "unit": "nm"}, {"bar_px": 20, "value": 100, "unit": "invalid"}):
            with self.subTest(payload=payload):
                response = self.client.post(f'/api/images/{image["image_id"]}/calibration', content=json.dumps(payload), headers={"Content-Type": "application/json"})
                self.assertEqual(response.status_code, 422)
        for payload in ({"diameter": float("nan")}, {"flow_threshold": float("inf")}, {"min_size": 0},
                        {"max_side": 333}, {"content_height": 65}, {"content_height": 0}, {"unknown": True}):
            with self.subTest(payload=payload):
                response = self.client.post(f'/api/images/{image["image_id"]}/runs', content=json.dumps(payload), headers={"Content-Type": "application/json"})
                self.assertEqual(response.status_code, 422)
        self.assertEqual(self.engine.calls, [])

    def test_missing_or_corrupt_model_is_explicit_failure(self):
        image = self.upload()
        self.engine.available = False
        self.assertEqual(self.client.post(f'/api/images/{image["image_id"]}/runs', json={}).status_code, 503)
        self.engine.available = True
        self.engine.error = ValueError("cyto3 checkpoint SHA-256 mismatch; refusing to load")
        run = self.submit(image["image_id"])
        self.assertEqual(run["status"], "error")
        self.assertIn("SHA-256 mismatch", run["error"])
        self.assertNotIn("result", run)
        self.assertEqual(self.client.get(f'/api/runs/{run["run_id"]}/files/labels.npy').status_code, 409)
        self.engine.error = None
        self.done(image["image_id"])

    def test_corrupt_upload_path_and_oversized_declaration_rejected(self):
        self.assertEqual(self.client.post("/api/images", files={"file": ("bad.png", b"not an image", "image/png")}).status_code, 400)
        self.assertEqual(self.client.post("/api/images", content=b"", headers={"Content-Length": str(server.MAX_UPLOAD + 65537)}).status_code, 413)
        run = self.done(self.upload()["image_id"])
        for name in ("raw_labels.npy", "manifest.json", "unknown.png"):
            self.assertEqual(self.client.get(f'/api/runs/{run["run_id"]}/files/{name}').status_code, 404)

    def test_uint16_tiff_first_plane_conversion_is_explicit(self):
        values = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
        buffer = io.BytesIO()
        tifffile.imwrite(buffer, values)
        response = self.client.post("/api/images", files={"file": ("scientific.tiff", buffer.getvalue(), "image/tiff")})
        self.assertEqual(response.status_code, 201, response.text)
        self.assertIn("p1", response.json()["source"]["intensity_conversion"])
        self.assertEqual(response.json()["source"]["frame"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
