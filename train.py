"""Train, tune via cross-validation, and evaluate the KNN image classifier."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold, train_test_split

from features import FeatureMode
from knn_classifier import DistanceMetric, WeightScheme
from pipeline import ImageKNNPipeline, compute_classification_metrics

DEFAULT_MODEL_PATH = Path("models/knn_digits_model.npz")
DEFAULT_REPORT_PATH = Path("models/evaluation_report.json")
DEFAULT_SAMPLES_DIR = Path("samples")


def _export_sample_pgm(image_8x8: np.ndarray, path: Path) -> None:
    """Write an 8x8 [0, 16] image as a standard P2 ASCII PGM file (upscaled 4x for readability)."""
    scaled = np.repeat(np.repeat(image_8x8, 4, axis=0), 4, axis=1)
    pixels = np.clip(np.round((scaled / 16.0) * 255.0), 0, 255).astype(np.int64)
    h, w = pixels.shape
    lines = ["P2", f"{w} {h}", "255"]
    for row in pixels:
        lines.append(" ".join(str(int(v)) for v in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cross_validate_configs(
    images_train: np.ndarray,
    y_train: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[dict]:
    """Run stratified k-fold CV across feature modes, k values, metrics, and weights."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = list(skf.split(images_train, y_train))

    feature_modes: tuple[FeatureMode, ...] = ("pixels", "pixels+hog")
    standardize_opts = (False, True)
    k_values = (1, 3, 5, 7, 9)
    metrics: tuple[DistanceMetric, ...] = ("euclidean", "manhattan", "cosine")
    weight_schemes: tuple[WeightScheme, ...] = ("uniform", "distance")

    results: list[dict] = []
    for mode in feature_modes:
        for std_flag in standardize_opts:
            # Extract per-fold features once so all (k, metric, weight) combos share the work.
            fold_features = []
            for tr_idx, va_idx in folds:
                pipe_ext = ImageKNNPipeline(feature_mode=mode, standardize=std_flag).extractor
                X_tr = pipe_ext.fit_transform(images_train[tr_idx])
                X_va = pipe_ext.transform(images_train[va_idx])
                fold_features.append((X_tr, y_train[tr_idx], X_va, y_train[va_idx]))

            for metric in metrics:
                for weights in weight_schemes:
                    for k in k_values:
                        fold_accs = []
                        for X_tr, y_tr, X_va, y_va in fold_features:
                            clf = ImageKNNPipeline(
                                k=k, metric=metric, weights=weights, feature_mode=mode
                            ).classifier
                            clf.fit(X_tr, y_tr)
                            fold_accs.append(clf.score(X_va, y_va))

                        results.append(
                            {
                                "feature_mode": mode,
                                "standardize": std_flag,
                                "k": k,
                                "metric": metric,
                                "weights": weights,
                                "cv_accuracy": round(float(np.mean(fold_accs)), 4),
                                "cv_std": round(float(np.std(fold_accs)), 4),
                            }
                        )

    results.sort(key=lambda r: (r["cv_accuracy"], -r["cv_std"], -r["k"]), reverse=True)
    return results


def train_and_evaluate(
    model_path: Path = DEFAULT_MODEL_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    verbose: bool = True,
) -> dict:
    """Train, cross-validate, evaluate on test split, and persist artifacts."""
    t0 = time.perf_counter()
    dataset = load_digits()
    images = dataset.images.astype(np.float64)
    labels = dataset.target.astype(np.int64)

    img_train, img_test, y_train, y_test = train_test_split(
        images, labels, test_size=0.20, stratify=labels, random_state=42
    )

    if verbose:
        print(f"Loaded digits dataset: {images.shape[0]} images ({images.shape[1]}x{images.shape[2]})")
        print(f"Train split: {len(img_train)} images | Test split: {len(img_test)} images")
        print("Running 5-fold Stratified Cross-Validation grid search (120 configurations)...")

    cv_results = cross_validate_configs(img_train, y_train, n_splits=5, random_state=42)
    best = cv_results[0]

    if verbose:
        print("\nTop 8 Configurations (5-Fold CV):")
        print(
            f"{'Rank':<5} {'Features':<12} {'Std':<6} {'Metric':<10} {'Weights':<9} {'K':<3} {'CV Acc':<8} {'CV Std'}"
        )
        print("-" * 70)
        for rank, row in enumerate(cv_results[:8], start=1):
            print(
                f"{rank:<5} {row['feature_mode']:<12} {str(row['standardize']):<6} "
                f"{row['metric']:<10} {row['weights']:<9} {row['k']:<3} "
                f"{row['cv_accuracy']:<8.4f} +/-{row['cv_std']:.4f}"
            )

    # Holdout sample bank (3 examples per digit) for the interactive UI gallery
    sample_gallery = []
    for digit in range(10):
        digit_indices = np.where(y_test == digit)[0][:3]
        for idx in digit_indices:
            sample_gallery.append(
                {
                    "id": int(idx),
                    "true_label": int(y_test[idx]),
                    "image": img_test[idx].tolist(),
                }
            )
        if len(digit_indices) > 0:
            _export_sample_pgm(img_test[digit_indices[0]], samples_dir / f"digit_{digit}.pgm")

    pipeline = ImageKNNPipeline(
        k=best["k"],
        metric=best["metric"],
        weights=best["weights"],
        feature_mode=best["feature_mode"],
        standardize=best["standardize"],
    )
    pipeline.fit(
        img_train,
        y_train,
        metadata={
            "dataset": "sklearn_digits_8x8",
            "n_train": int(len(img_train)),
            "n_test": int(len(img_test)),
            "best_cv_accuracy": best["cv_accuracy"],
            "sample_gallery": sample_gallery,
        },
    )

    test_preds = pipeline.predict(img_test)
    metrics = compute_classification_metrics(y_test, test_preds, classes=dataset.target_names)
    elapsed = round(time.perf_counter() - t0, 2)

    misclassified = []
    wrong_indices = np.where(test_preds != y_test)[0]
    for idx in wrong_indices[:10]:
        detail = pipeline.predict_single_raw(img_test[idx], preprocess=False)
        misclassified.append(
            {
                "test_index": int(idx),
                "true_label": int(y_test[idx]),
                "predicted_label": detail.predicted_label,
                "confidence": round(detail.confidence, 4),
                "top_neighbor_labels": [n["label"] for n in detail.neighbors],
            }
        )

    report = {
        "best_config": best,
        "test_metrics": metrics,
        "n_train": int(len(img_train)),
        "n_test": int(len(img_test)),
        "n_misclassified": int(len(wrong_indices)),
        "misclassified_examples": misclassified,
        "top_cv_configs": cv_results[:10],
        "training_seconds": elapsed,
    }

    pipeline.save(model_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if verbose:
        print(f"\nBest model: {best}")
        print(f"Test Accuracy: {metrics['accuracy']:.4f} | Macro F1: {metrics['macro_f1']:.4f}")
        print(f"Misclassified: {len(wrong_indices)} / {len(y_test)} test images")
        print("\nPer-Class Metrics:")
        print(f"{'Digit':<6} {'Precision':<10} {'Recall':<10} {'F1':<10} {'Support'}")
        for row in metrics["per_class"]:
            print(
                f"{row['label']:<6} {row['precision']:<10.4f} {row['recall']:<10.4f} "
                f"{row['f1']:<10.4f} {row['support']}"
            )
        print(f"\nSaved model to {model_path} and report to {report_path} in {elapsed}s.")

    return report


if __name__ == "__main__":
    train_and_evaluate()
