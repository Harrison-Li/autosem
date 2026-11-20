"""Authenticated file-origin access preserves API session isolation."""

import io
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import zipfile

from fastapi.testclient import TestClient

import test_api
from autosem.web import server


class StandaloneAPITests(unittest.TestCase):
    upload = test_api.APITests.upload
    submit = test_api.APITests.submit
    done = test_api.APITests.done

    def setUp(self):
        test_api.APITests.setUp(self)
        self.token_file = Path(self.temp.name) / "html-token"
        self.token_file.write_text("a" * 64)
        self.token_file.chmod(0o600)
        token_path = patch.dict(os.environ, {"SEM_HTML_TOKEN_FILE": str(self.token_file)})
        token_path.start()
        self.addCleanup(token_path.stop)
        self.headers = {"Origin": "null", "Authorization": "Bearer " + "a" * 64,
                        "X-SEM-Session": "b" * 64}
        self.client.headers.update(self.headers)

    def test_upload_infer_original_and_export_without_cookies(self):
        status = self.client.get("/api/status")
        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.headers["access-control-allow-origin"], "null")
        self.assertNotIn("set-cookie", status.headers)
        image = self.upload()
        self.assertEqual(self.client.get(image["image_url"]).status_code, 200)
        self.assertEqual(server.IMAGES[image["image_id"]].owner, "b" * 64)
        run = self.done(image["image_id"])
        response = self.client.get(run["result"]["downloads"]["bundle.zip"])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["access-control-allow-origin"], "null")
        self.assertIn("labels.tiff", zipfile.ZipFile(io.BytesIO(response.content)).namelist())
        self.assertEqual(len(self.client.cookies), 0)

    def test_file_sessions_and_browser_cookies_cannot_access_each_other(self):
        image = self.upload()
        run = self.done(image["image_id"])
        with TestClient(server.app) as stranger:
            for headers in ({**self.headers, "X-SEM-Session": "c" * 64}, {}):
                for path in (image["image_url"], f'/api/images/{image["image_id"]}',
                             f'/api/runs/{run["run_id"]}', *run["result"]["downloads"].values()):
                    with self.subTest(path=path, file_client=bool(headers)):
                        self.assertEqual(stranger.get(path, headers=headers).status_code, 404)
                self.assertEqual(stranger.post(f'/api/runs/{run["run_id"]}/exclude',
                                              json={"instance_ids": []}, headers=headers).status_code, 404)
            response = stranger.get(image["image_url"], headers={
                "Authorization": self.headers["Authorization"], "X-SEM-Session": "b" * 64})
            self.assertEqual(response.status_code, 404)

    def test_missing_wrong_and_rotated_token_are_readable_errors(self):
        for token in ("", "Bearer invalid", "Basic " + "a" * 64):
            with self.subTest(token_kind=token[:6]):
                response = self.client.get("/api/status", headers={"Authorization": token})
                self.assertEqual(response.status_code, 403)
                self.assertEqual(response.headers["access-control-allow-origin"], "null")
        self.token_file.write_text("d" * 64)
        self.assertEqual(self.client.get("/api/status").status_code, 403)
        self.assertEqual(self.client.get("/api/status", headers={"Authorization": "Bearer " + "d" * 64}).status_code, 200)
        self.token_file.unlink()
        response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["access-control-allow-origin"], "null")

    def test_session_header_is_required_and_foreign_origins_are_rejected(self):
        for owner in ("", "abc", "G" * 64):
            self.assertEqual(self.client.get("/api/status", headers={"X-SEM-Session": owner}).status_code, 400)
        for origin in ("http://evil.example", "http://testserver:444", "https://testserver"):
            for method in ("get", "post"):
                response = getattr(self.client, method)("/api/status", headers={"Origin": origin})
                self.assertEqual(response.status_code, 403)
                self.assertNotIn("access-control-allow-origin", response.headers)

    def test_preflight_only_allows_file_origin_api_and_expected_headers(self):
        headers = {"Origin": "null", "Access-Control-Request-Method": "POST",
                   "Access-Control-Request-Headers": "Authorization, X-SEM-Session, Content-Type",
                   "Access-Control-Request-Private-Network": "true"}
        with TestClient(server.app) as client:
            response = client.options("/api/images", headers=headers)
            self.assertEqual(response.status_code, 204)
            self.assertEqual(response.headers["access-control-allow-origin"], "null")
            self.assertEqual(response.headers["access-control-allow-private-network"], "true")
            self.assertNotIn("access-control-allow-credentials", response.headers)
            for change in ({"Access-Control-Request-Method": "DELETE"},
                           {"Access-Control-Request-Headers": "X-Unexpected"},
                           {"Origin": "https://evil.example"}):
                self.assertEqual(client.options("/api/images", headers={**headers, **change}).status_code, 403)
            self.assertNotIn("access-control-allow-origin", client.options("/static/app.js", headers=headers).headers)


if __name__ == "__main__":
    unittest.main(verbosity=2)
