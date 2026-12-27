import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import create_app
from docqa.api_security import APISettings, QueryGuard, MAX_BODY_BYTES

# Clearly synthetic test value, not a real credential.
TOKEN = b"test-only-value-0123456789-ABCDEFGHIJK"
EXAMPLE = {"document": "Annual membership costs 300 rupees.", "question": "membership costs"}
HEADERS = {"X-DocQA-Token": TOKEN.decode()}


class CloudAPITest(unittest.TestCase):
    def protected_client(self):
        return TestClient(create_app(APISettings("protected", TOKEN)), client=("192.0.2.10", 44444))

    def test_protected_mode_fails_closed_before_startup(self):
        with self.assertRaisesRegex(ValueError, "DOCQA_API_TOKEN"):
            APISettings("protected")
        with self.assertRaises(ValueError):
            APISettings("protected", b"short")
        with self.assertRaises(ValueError):
            APISettings("unexpected")
        self.assertNotIn(TOKEN.decode(), repr(APISettings("protected", TOKEN)))

    def test_local_mode_rejects_remote_and_forwarded_header_spoof(self):
        app = create_app(APISettings("loopback"))
        remote = TestClient(app, client=("192.0.2.10", 44444))
        result = remote.post("/query", json=EXAMPLE, headers={"X-Forwarded-For": "127.0.0.1"})
        self.assertEqual(result.status_code, 401)
        local = TestClient(app, client=("127.0.0.1", 44444))
        self.assertEqual(local.post("/query", json=EXAMPLE).status_code, 200)

    def test_protected_auth_health_and_openapi(self):
        client = self.protected_client()
        self.assertEqual(client.get("/health").json(), {"status": "ok"})
        self.assertEqual(client.post("/query", json=EXAMPLE).status_code, 401)
        self.assertEqual(client.post("/query", json=EXAMPLE, headers={"X-DocQA-Token": "wrong"}).status_code, 401)
        response = client.post("/query", json=EXAMPLE, headers=HEADERS)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["hits"][0]["citation"], "p1:c1")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(client.get("/docs", headers=HEADERS).status_code, 404)

    def test_content_limit_before_retrieval(self):
        client = self.protected_client()
        with patch("api.RetrievalIndex") as index:
            oversized = client.post("/query", content=b"x" * (MAX_BODY_BYTES + 1),
                                    headers={**HEADERS, "Content-Type": "application/json"})
            self.assertEqual(oversized.status_code, 413)
            index.assert_not_called()

    def test_streaming_body_limit_when_length_unknown(self):
        client = self.protected_client()
        chunks = (b"x" * 100_000 for _ in range(3))
        with patch("api.RetrievalIndex") as index:
            response = client.post("/query", content=chunks, headers={**HEADERS, "Content-Type": "application/json"})
            self.assertEqual(response.status_code, 413)
            index.assert_not_called()

    def test_invalid_input_is_not_echoed(self):
        client = self.protected_client()
        marker = "private-test-document"
        response = client.post("/query", json={"document": marker * 4_000, "question": "test"}, headers=HEADERS)
        self.assertEqual(response.status_code, 422)
        self.assertNotIn(marker, response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")
        response = client.post("/query", content=b"private-test-document",
                               headers={**HEADERS, "Content-Type": "application/json"})
        self.assertEqual(response.status_code, 422)
        self.assertNotIn(marker, response.text)
        self.assertEqual(client.post("/query", content=b"data", headers=HEADERS).status_code, 415)
        self.assertEqual(client.post("/query", content=b"data", headers={
            **HEADERS, "Content-Type": "application/json", "Content-Encoding": "gzip"
        }).status_code, 415)

    def test_tiny_stride_cannot_create_unbounded_index(self):
        client = self.protected_client()
        with patch("api.RetrievalIndex") as index:
            response = client.post("/query", json={
                "document": " ".join(["privateword"] * 500), "question": "test",
                "chunk_size": 4, "overlap": 3
            }, headers=HEADERS)
            self.assertEqual(response.status_code, 422)
            self.assertIn("128-chunk", response.text)
            index.assert_not_called()


class ECSTemplateTest(unittest.TestCase):
    def test_renderer_requires_only_identifiers(self):
        script = Path(__file__).resolve().parents[1] / "deploy/aws/render_task.py"
        identifiers = {
            "EXECUTION_ROLE_ARN": "arn:aws:iam::000000000000:role/test-only",
            "DOCQA_IMAGE": "registry.example.invalid/docqa@sha256:test-only",
            "SECRET_ARN": "arn:aws:secretsmanager:example:000000000000:secret:test-only",
            "AWS_DEFAULT_REGION": "ap-south-1",
        }
        # Remove service token/real credential variables from the renderer process.
        env = {"PATH": os.environ.get("PATH", ""), **identifiers}
        result = subprocess.run([sys.executable, str(script)], env=env, check=True, capture_output=True, text=True)
        definition = json.loads(result.stdout)
        self.assertEqual(definition["networkMode"], "awsvpc")
        self.assertEqual(definition["requiresCompatibilities"], ["FARGATE"])
        container = definition["containerDefinitions"][0]
        self.assertTrue(container["readonlyRootFilesystem"])
        self.assertEqual(container["secrets"], [{"name": "DOCQA_API_TOKEN", "valueFrom": identifiers["SECRET_ARN"]}])
        self.assertEqual(container["healthCheck"]["command"], ["CMD", "python", "healthcheck.py"])
        env.pop("SECRET_ARN")
        failure = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True)
        self.assertNotEqual(failure.returncode, 0)
        self.assertIn("SECRET_ARN", failure.stderr)


class ConcurrencyGuardTest(unittest.IsolatedAsyncioTestCase):
    async def test_busy_query_is_rejected_without_waiting(self):
        entered, release = asyncio.Event(), asyncio.Event()

        async def slow_app(scope, receive, send):
            await receive()
            entered.set()
            await release.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"{}"})

        guard = QueryGuard(slow_app, APISettings("protected", TOKEN))
        scope = {"type": "http", "path": "/query", "method": "POST", "client": ("192.0.2.10", 1),
                 "headers": [(b"content-type", b"application/json"), (b"x-docqa-token", TOKEN)]}

        async def run_request(results):
            payload = {"type": "http.request", "body": json.dumps(EXAMPLE).encode(), "more_body": False}

            async def receive():
                return payload

            async def send(msg):
                results.append(msg)

            await guard(scope, receive, send)

        first, second, third = [], [], []
        active = asyncio.create_task(run_request(first))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            await asyncio.wait_for(run_request(second), 2)
            self.assertEqual(second[0]["status"], 429)
        finally:
            release.set()
            await active
        self.assertEqual(first[0]["status"], 200)
        await run_request(third)
        self.assertEqual(third[0]["status"], 200)


if __name__ == "__main__":
    unittest.main()
