"""End-to-end image classification pipeline combining feature extraction and KNN."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from features import FeatureMode, ImageFeatureExtractor, preprocess_raw_image
from knn_classifier import DistanceMetric, KNNClassifier, WeightScheme


@dataclass
class PredictionDetail:
    """Detailed prediction output including probabilities and nearest training neighbors."""

    predicted_label: int
    confidence: float
    probabilities: dict[int, float]
    preprocessed_image: np.ndarray
    neighbors: list[dict]


class ImageKNNPipeline:
    """High-level image classification pipeline backed by KNNClassifier."""

    def __init__(
        self,
        k: int = 3,
        metric: DistanceMetric = "euclidean",
        weights: WeightScheme = "distance",
        feature_mode: FeatureMode = "pixels+hog",
        standardize: bool = True,
    ) -> None:
        self.k = k
        self.metric: DistanceMetric = metric
        self.weights: WeightScheme = weights
        self.feature_mode: FeatureMode = feature_mode
        self.standardize = standardize

        self.extractor = ImageFeatureExtractor(mode=feature_mode, standardize=standardize)
        self.classifier = KNNClassifier(k=k, metric=metric, weights=weights)
        self.train_images_: np.ndarray | None = None
        self.metadata_: dict = {}

    def fit(self, images: np.ndarray, labels: np.ndarray, metadata: dict | None = None) -> "ImageKNNPipeline":
        """Fit feature extractor and KNN classifier on 2D training images."""
        img_arr = np.asarray(images, dtype=np.float64)
        y_arr = np.asarray(labels, dtype=np.int64)
        if img_arr.ndim != 3:
            raise ValueError(f"Expected 3D (N, H, W) images array, got {img_arr.shape}")

        self.train_images_ = img_arr.copy()
        features = self.extractor.fit_transform(img_arr)
        self.classifier.fit(features, y_arr)
        self.metadata_ = metadata or {}
        return self

    def predict(self, images: np.ndarray) -> np.ndarray:
        """Predict labels for a batch of 2D images."""
        features = self.extractor.transform(images)
        return self.classifier.predict(features)

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        """Return class probability matrix for a batch of 2D images."""
        features = self.extractor.transform(images)
        return self.classifier.predict_proba(features)

    def predict_single_raw(
        self,
        raw_image: np.ndarray,
        preprocess: bool = True,
        k: int | None = None,
        metric: DistanceMetric | None = None,
        weights: WeightScheme | None = None,
    ) -> PredictionDetail:
        """Classify a single raw image (any resolution/RGB) and return neighbor explanations."""
        if self.train_images_ is None or self.classifier.classes_ is None or self.classifier.y_train_ is None:
            raise RuntimeError("Pipeline is not fitted yet.")

        grid = preprocess_raw_image(raw_image) if preprocess else np.asarray(raw_image, dtype=np.float64)
        feats = self.extractor.transform(grid[np.newaxis, :, :])

        # Build a lightweight shallow view when hyperparameters are overridden per request.
        clf = self.classifier
        if k is not None or metric is not None or weights is not None:
            clf = KNNClassifier(
                k=self.classifier.k if k is None else k,
                metric=self.classifier.metric if metric is None else metric,
                weights=self.classifier.weights if weights is None else weights,
                batch_size=self.classifier.batch_size,
                eps=self.classifier.eps,
            )
            clf.X_train_ = self.classifier.X_train_
            clf.y_train_ = self.classifier.y_train_
            clf.classes_ = self.classifier.classes_
            clf._train_norm_sq_ = self.classifier._train_norm_sq_
            clf._X_train_unit_ = self.classifier._X_train_unit_

        proba_vec = clf.predict_proba(feats)[0]
        distances, indices = clf.kneighbors(feats)

        classes = [int(c) for c in clf.classes_]
        prob_map = {cls: float(p) for cls, p in zip(classes, proba_vec)}
        best_idx = int(np.argmax(proba_vec))
        pred_label = classes[best_idx]

        neighbors: list[dict] = []
        for rank, (dist, train_idx) in enumerate(zip(distances[0], indices[0]), start=1):
            t_idx = int(train_idx)
            neighbors.append(
                {
                    "rank": rank,
                    "train_index": t_idx,
                    "label": int(clf.y_train_[t_idx]),
                    "distance": float(dist),
                    "image": self.train_images_[t_idx].tolist(),
                }
            )

        return PredictionDetail(
            predicted_label=pred_label,
            confidence=float(proba_vec[best_idx]),
            probabilities=prob_map,
            preprocessed_image=grid,
            neighbors=neighbors,
        )

    def save(self, path: str | Path) -> Path:
        """Save the full pipeline (features, classifier, and training images) to .npz."""
        if (
            self.train_images_ is None
            or self.classifier.X_train_ is None
            or self.classifier.y_train_ is None
        ):
            raise RuntimeError("Pipeline is not fitted yet.")

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k": self.k,
            "metric": self.metric,
            "weights": self.weights,
            "feature_mode": self.feature_mode,
            "standardize": self.standardize,
            "extractor": self.extractor.to_dict(),
            "metadata": self.metadata_,
        }
        np.savez_compressed(
            out_path,
            X_train=self.classifier.X_train_,
            y_train=self.classifier.y_train_,
            train_images=self.train_images_.astype(np.float32),
            config_json=np.array(json.dumps(payload)),
        )
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "ImageKNNPipeline":
        """Load a saved ImageKNNPipeline from .npz."""
        with np.load(Path(path), allow_pickle=False) as data:
            payload = json.loads(str(data["config_json"].item()))
            pipeline = cls(
                k=payload["k"],
                metric=payload["metric"],
                weights=payload["weights"],
                feature_mode=payload["feature_mode"],
                standardize=payload["standardize"],
            )
            pipeline.extractor = ImageFeatureExtractor.from_dict(payload["extractor"])
            pipeline.train_images_ = data["train_images"].astype(np.float64)
            pipeline.classifier.fit(data["X_train"], data["y_train"])
            pipeline.metadata_ = payload.get("metadata", {})
            return pipeline


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray | None = None
) -> dict:
    """Compute accuracy, macro F1, per-class precision/recall/F1, and confusion matrix."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    if classes is None:
        classes = np.unique(np.concatenate([y_t, y_p]))
    class_list = [int(c) for c in classes]
    n_cls = len(class_list)
    idx_map = {c: i for i, c in enumerate(class_list)}

    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t, p in zip(y_t, y_p):
        cm[idx_map[int(t)], idx_map[int(p)]] += 1

    per_class = []
    f1_scores = []
    for i, cls in enumerate(class_list):
        tp = int(cm[i, i])
        fp = int(np.sum(cm[:, i]) - tp)
        fn = int(np.sum(cm[i, :]) - tp)
        support = int(np.sum(cm[i, :]))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
        per_class.append(
            {
                "label": cls,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "support": support,
            }
        )

    accuracy = float(np.mean(y_t == y_p))
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(float(np.mean(f1_scores)), 4),
        "classes": class_list,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
