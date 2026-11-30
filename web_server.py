"""Lightweight HTTP server exposing the KNN Image Classification Studio UI & API."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from pipeline import ImageKNNPipeline
from train import DEFAULT_MODEL_PATH, DEFAULT_REPORT_PATH, train_and_evaluate

STATIC_INDEX_PATH = Path(__file__).parent / "static" / "index.html"


def build_handler(
    pipeline: ImageKNNPipeline,
    report: dict | None,
    index_html: bytes,
) -> type[BaseHTTPRequestHandler]:
    """Create a request handler bound to the loaded KNN pipeline and report."""

    class KNNRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep terminal output concise.
            return

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_bytes: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                self._send_html(index_html)
                return

            if self.path == "/api/health":
                self._send_json({"status": "ok"})
                return

            if self.path == "/api/info":
                self._send_json(
                    {
                        "model_config": {
                            "k": pipeline.k,
                            "metric": pipeline.metric,
                            "weights": pipeline.weights,
                            "feature_mode": pipeline.feature_mode,
                            "standardize": pipeline.standardize,
                            "n_train": pipeline.metadata_.get("n_train", 0),
                        },
                        "samples": pipeline.metadata_.get("sample_gallery", []),
                        "report": report,
                    }
                )
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/predict":
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_length)
                data = json.loads(raw_body.decode("utf-8"))

                pixels = np.asarray(data["pixels"], dtype=np.float64)
                preprocess = bool(data.get("preprocess", True))
                k = data.get("k")
                metric = data.get("metric")
                weights = data.get("weights")

                detail = pipeline.predict_single_raw(
                    pixels,
                    preprocess=preprocess,
                    k=int(k) if k is not None else None,
                    metric=metric,
                    weights=weights,
                )
                self._send_json(
                    {
                        "predicted_label": detail.predicted_label,
                        "confidence": detail.confidence,
                        "probabilities": {str(k_cls): v for k_cls, v in detail.probabilities.items()},
                        "preprocessed_image": detail.preprocessed_image.tolist(),
                        "neighbors": detail.neighbors,
                    }
                )
            except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return KNNRequestHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    model_path: Path = DEFAULT_MODEL_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> ThreadingHTTPServer:
    """Load (or train if missing) the KNN model and construct the HTTP server."""
    if not model_path.exists():
        train_and_evaluate(model_path=model_path, report_path=report_path, verbose=True)

    pipeline = ImageKNNPipeline.load(model_path)
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None
    index_html = STATIC_INDEX_PATH.read_bytes()
    handler = build_handler(pipeline, report, index_html)
    return ThreadingHTTPServer((host, port), handler)


def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    model_path: Path = DEFAULT_MODEL_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> None:
    """Start the blocking HTTP server for the KNN Image Classification Studio."""
    server = create_server(host=host, port=port, model_path=model_path, report_path=report_path)
    actual_port = server.server_address[1]
    print(f"KNN Image Classification Studio running at http://{host}:{actual_port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()

