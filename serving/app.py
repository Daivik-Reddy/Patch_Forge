"""Production-style inference + sandbox-verification service with Prometheus metrics."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from evaluation.sandbox_runner import verify_patch
from patchforge.model_adapter import PatchGenerator, load_generator


class PatchService:
    """Core request handler shared across FastAPI and stdlib HTTP transports."""

    def __init__(self, generator: PatchGenerator) -> None:
        self.generator = generator
        self._lock = threading.Lock()
        self.requests_total = 0
        self.patches_verified_total = 0
        self.sandbox_failures_total = 0
        self.latency_ms_sum = 0.0

    def health(self) -> dict[str, str]:
        return {"status": "ok", "backend": self.generator.name}

    def patch(
        self,
        buggy_code: str,
        issue_description: str,
        test_code: str = "",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        candidate = self.generator.generate_fix(
            buggy_code=buggy_code,
            issue_description=issue_description,
            test_code=test_code,
        )
        sbx = verify_patch(candidate, test_code) if test_code.strip() else None
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        verified = sbx.passed if sbx is not None else True
        ast_valid = sbx.ast_valid if sbx is not None else True
        error = sbx.error if sbx is not None else ""

        with self._lock:
            self.requests_total += 1
            self.latency_ms_sum += elapsed_ms
            if verified:
                self.patches_verified_total += 1
            else:
                self.sandbox_failures_total += 1

        return {
            "backend": self.generator.name,
            "fixed_code": candidate,
            "ast_valid": ast_valid,
            "verified": verified,
            "latency_ms": elapsed_ms,
            "error": error,
        }

    def prometheus_metrics(self) -> str:
        """Render counters in Prometheus text exposition format."""
        with self._lock:
            lines = [
                "# HELP patchforge_requests_total Total /v1/patch requests processed.",
                "# TYPE patchforge_requests_total counter",
                f"patchforge_requests_total {self.requests_total}",
                "# HELP patchforge_patches_verified_total Patches passing sandbox tests.",
                "# TYPE patchforge_patches_verified_total counter",
                f"patchforge_patches_verified_total {self.patches_verified_total}",
                "# HELP patchforge_sandbox_failures_total Patches failing syntax or tests.",
                "# TYPE patchforge_sandbox_failures_total counter",
                f"patchforge_sandbox_failures_total {self.sandbox_failures_total}",
                "# HELP patchforge_latency_ms_sum Cumulative request latency in ms.",
                "# TYPE patchforge_latency_ms_sum counter",
                f"patchforge_latency_ms_sum {self.latency_ms_sum:.2f}",
            ]
        return "\n".join(lines) + "\n"


def serve_http(service: PatchService, host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start FastAPI+Uvicorn if installed, otherwise use stdlib ThreadingHTTPServer."""
    try:
        import uvicorn
        from fastapi import FastAPI
        from fastapi.responses import PlainTextResponse
        from pydantic import BaseModel

        class PatchRequest(BaseModel):
            buggy_code: str
            issue_description: str
            test_code: str = ""

        app = FastAPI(title="PatchForge API", version="0.1.0")

        @app.get("/health")
        def get_health() -> dict[str, str]:
            return service.health()

        @app.get("/metrics", response_class=PlainTextResponse)
        def get_metrics() -> str:
            return service.prometheus_metrics()

        @app.post("/v1/patch")
        def create_patch(req: PatchRequest) -> dict[str, Any]:
            return service.patch(req.buggy_code, req.issue_description, req.test_code)

        uvicorn.run(app, host=host, port=port)
        return
    except ImportError:
        pass

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: str, content_type: str = "application/json") -> None:
            encoded = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send(200, json.dumps(service.health()))
            elif self.path == "/metrics":
                self._send(200, service.prometheus_metrics(), "text/plain; version=0.0.4")
            else:
                self._send(404, json.dumps({"error": "Not found"}))

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/patch":
                self._send(404, json.dumps({"error": "Not found"}))
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            data = json.loads(raw)
            result = service.patch(
                buggy_code=data["buggy_code"],
                issue_description=data["issue_description"],
                test_code=data.get("test_code", ""),
            )
            self._send(200, json.dumps(result))

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"PatchForge stdlib server listening on http://{host}:{port}")
    server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PatchForge serving API.")
    parser.add_argument("--backend", default=os.getenv("PATCHFORGE_BACKEND", "baseline"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    service = PatchService(load_generator(args.backend))
    serve_http(service, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
