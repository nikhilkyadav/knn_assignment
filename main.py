"""CLI entry point for the KNN Image Classification project."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from features import load_image_file
from pipeline import ImageKNNPipeline
from train import DEFAULT_MODEL_PATH, DEFAULT_REPORT_PATH, train_and_evaluate
from web_server import serve

_ASCII_RAMP = " .:-=+*#%@"


def _render_ascii_8x8(grid: np.ndarray) -> str:
    """Render an 8x8 [0, 16] image as a compact terminal ASCII preview."""
    lines = []
    for row in grid:
        chars = []
        for val in row:
            idx = int(np.clip(round((float(val) / 16.0) * (len(_ASCII_RAMP) - 1)), 0, len(_ASCII_RAMP) - 1))
            chars.append(_ASCII_RAMP[idx] * 2)
        lines.append("".join(chars))
    return "\n".join(lines)


def _cmd_train(args: argparse.Namespace) -> None:
    train_and_evaluate(
        model_path=Path(args.model),
        report_path=Path(args.report),
        verbose=True,
    )


def _cmd_predict(args: argparse.Namespace) -> None:
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Model not found at {model_path}. Training first...")
        train_and_evaluate(model_path=model_path, verbose=False)

    pipeline = ImageKNNPipeline.load(model_path)
    raw_img = load_image_file(args.image)
    detail = pipeline.predict_single_raw(
        raw_img,
        preprocess=not args.no_preprocess,
        k=args.k,
        metric=args.metric,
        weights=args.weights,
    )

    print(f"Image: {args.image}")
    print(f"Predicted Digit: {detail.predicted_label} (confidence: {detail.confidence:.2%})")
    print("\nPreprocessed 8x8 View:")
    print(_render_ascii_8x8(detail.preprocessed_image))
    print("\nTop Class Scores:")
    top_probs = sorted(detail.probabilities.items(), key=lambda kv: kv[1], reverse=True)[:4]
    for cls, prob in top_probs:
        print(f"  Digit {cls}: {prob:.2%}")
    print("\nNearest Training Neighbors:")
    for n in detail.neighbors:
        print(f"  #{n['rank']} -> Digit {n['label']} (distance={n['distance']:.4f}, train_idx={n['train_index']})")


def _cmd_serve(args: argparse.Namespace) -> None:
    serve(
        host=args.host,
        port=args.port,
        model_path=Path(args.model),
        report_path=Path(args.report),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-life Handwritten Digit Image Classification using from-scratch KNN."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Cross-validate, train, and evaluate the KNN model.")
    p_train.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Output model .npz path")
    p_train.add_argument("--report", default=str(DEFAULT_REPORT_PATH), help="Output JSON report path")
    p_train.set_defaults(func=_cmd_train)

    p_pred = sub.add_parser("predict", help="Classify a digit image file (.pgm, .ppm, .bmp, etc.).")
    p_pred.add_argument("image", help="Path to the input image file")
    p_pred.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Trained model .npz path")
    p_pred.add_argument("--k", type=int, default=None, help="Override number of neighbors K")
    p_pred.add_argument(
        "--metric",
        choices=["euclidean", "manhattan", "cosine"],
        default=None,
        help="Override distance metric",
    )
    p_pred.add_argument(
        "--weights",
        choices=["uniform", "distance"],
        default=None,
        help="Override neighbor voting weights",
    )
    p_pred.add_argument(
        "--no-preprocess",
        action="store_true",
        help="Skip auto-crop/resize if image is already an 8x8 [0, 16] grid",
    )
    p_pred.set_defaults(func=_cmd_predict)

    p_serve = sub.add_parser("serve", help="Start the interactive KNN Image Classification Studio web UI.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p_serve.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Trained model .npz path")
    p_serve.add_argument("--report", default=str(DEFAULT_REPORT_PATH), help="Evaluation JSON report path")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

