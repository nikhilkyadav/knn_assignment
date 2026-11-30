"""From-scratch vectorized K-Nearest Neighbors (KNN) classifier for image data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np

DistanceMetric = Literal["euclidean", "manhattan", "cosine"]
WeightScheme = Literal["uniform", "distance"]

_VALID_METRICS: tuple[str, ...] = ("euclidean", "manhattan", "cosine")
_VALID_WEIGHTS: tuple[str, ...] = ("uniform", "distance")


class KNNClassifier:
    """K-Nearest Neighbors classifier implemented with vectorized NumPy operations.

    Supports Euclidean (L2), Manhattan (L1), and Cosine distance metrics, along with
    uniform and inverse-distance weighted voting. Designed for image feature vectors
    and includes nearest-neighbor inspection for model interpretability.
    """

    def __init__(
        self,
        k: int = 5,
        metric: DistanceMetric = "euclidean",
        weights: WeightScheme = "distance",
        batch_size: int = 256,
        eps: float = 1e-8,
    ) -> None:
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if metric not in _VALID_METRICS:
            raise ValueError(f"Unsupported metric '{metric}'. Choose from {_VALID_METRICS}.")
        if weights not in _VALID_WEIGHTS:
            raise ValueError(f"Unsupported weights '{weights}'. Choose from {_VALID_WEIGHTS}.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        self.k = int(k)
        self.metric: DistanceMetric = metric
        self.weights: WeightScheme = weights
        self.batch_size = int(batch_size)
        self.eps = float(eps)

        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self.classes_: np.ndarray | None = None
        self._train_norm_sq_: np.ndarray | None = None
        self._X_train_unit_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNClassifier":
        """Store training feature vectors and labels for lazy nearest-neighbor lookup."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)

        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array for X, got shape {X_arr.shape}")
        if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError(
                f"X and y length mismatch: {X_arr.shape[0]} samples vs {y_arr.shape} labels"
            )
        if X_arr.shape[0] < self.k:
            raise ValueError(
                f"Number of training samples ({X_arr.shape[0]}) must be >= k ({self.k})"
            )

        self.X_train_ = np.ascontiguousarray(X_arr)
        self.y_train_ = y_arr.copy()
        self.classes_ = np.unique(self.y_train_)

        # Precompute norms so Euclidean and Cosine queries run quickly in batches.
        self._train_norm_sq_ = np.sum(self.X_train_ ** 2, axis=1)
        train_norms = np.sqrt(np.maximum(self._train_norm_sq_, self.eps ** 2))
        self._X_train_unit_ = self.X_train_ / train_norms[:, np.newaxis]
        return self

    def _check_is_fitted(self) -> None:
        if self.X_train_ is None or self.y_train_ is None or self.classes_ is None:
            raise RuntimeError("KNNClassifier is not fitted yet. Call fit(X, y) first.")

    def _compute_distances_batch(self, X_batch: np.ndarray) -> np.ndarray:
        """Compute pairwise distances between X_batch (m, d) and X_train_ (n, d)."""
        assert self.X_train_ is not None
        assert self._train_norm_sq_ is not None
        assert self._X_train_unit_ is not None

        if self.metric == "euclidean":
            # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b (clamped for floating-point safety)
            batch_norm_sq = np.sum(X_batch ** 2, axis=1, keepdims=True)
            sq_dists = batch_norm_sq + self._train_norm_sq_[np.newaxis, :] - 2.0 * (X_batch @ self.X_train_.T)
            return np.sqrt(np.maximum(sq_dists, 0.0))

        if self.metric == "manhattan":
            # Chunk inner broadcast if needed; for typical batch_size x n_train it stays small.
            return np.sum(np.abs(X_batch[:, np.newaxis, :] - self.X_train_[np.newaxis, :, :]), axis=2)

        # Cosine distance = 1 - cosine_similarity
        batch_norms = np.linalg.norm(X_batch, axis=1, keepdims=True)
        batch_norms = np.maximum(batch_norms, self.eps)
        X_batch_unit = X_batch / batch_norms
        cosine_sim = np.clip(X_batch_unit @ self._X_train_unit_.T, -1.0, 1.0)
        return 1.0 - cosine_sim

    def kneighbors(
        self, X: np.ndarray, n_neighbors: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (distances, indices) of the k nearest training samples for each row in X."""
        self._check_is_fitted()
        assert self.X_train_ is not None

        k = self.k if n_neighbors is None else int(n_neighbors)
        if k < 1 or k > self.X_train_.shape[0]:
            raise ValueError(f"n_neighbors must be in [1, {self.X_train_.shape[0]}], got {k}")

        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[np.newaxis, :]
        if X_arr.ndim != 2 or X_arr.shape[1] != self.X_train_.shape[1]:
            raise ValueError(
                f"Expected shape (n_samples, {self.X_train_.shape[1]}), got {X_arr.shape}"
            )

        n_samples = X_arr.shape[0]
        all_distances = np.empty((n_samples, k), dtype=np.float64)
        all_indices = np.empty((n_samples, k), dtype=np.int64)

        for start in range(0, n_samples, self.batch_size):
            end = min(start + self.batch_size, n_samples)
            dist_matrix = self._compute_distances_batch(X_arr[start:end])

            # argpartition selects top-k in O(n) before sorting just those k elements.
            if k < dist_matrix.shape[1]:
                part_idx = np.argpartition(dist_matrix, kth=k - 1, axis=1)[:, :k]
                row_idx = np.arange(end - start)[:, np.newaxis]
                part_dists = dist_matrix[row_idx, part_idx]
                order = np.argsort(part_dists, axis=1, kind="stable")
                sorted_idx = part_idx[row_idx, order]
                sorted_dists = part_dists[row_idx, order]
            else:
                sorted_idx = np.argsort(dist_matrix, axis=1, kind="stable")
                row_idx = np.arange(end - start)[:, np.newaxis]
                sorted_dists = dist_matrix[row_idx, sorted_idx]

            all_distances[start:end] = sorted_dists
            all_indices[start:end] = sorted_idx

        return all_distances, all_indices

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Estimate normalized class vote scores for each sample in X."""
        self._check_is_fitted()
        assert self.y_train_ is not None and self.classes_ is not None

        distances, indices = self.kneighbors(X)
        neighbor_labels = self.y_train_[indices]
        n_samples = distances.shape[0]
        n_classes = len(self.classes_)
        scores = np.zeros((n_samples, n_classes), dtype=np.float64)

        if self.weights == "uniform":
            weights = np.ones_like(distances, dtype=np.float64)
        else:
            # Exact matches (distance == 0) get full weight so they dominate the vote.
            zero_mask = distances <= self.eps
            has_zero = np.any(zero_mask, axis=1, keepdims=True)
            inv_dist = 1.0 / np.maximum(distances, self.eps)
            weights = np.where(has_zero, zero_mask.astype(np.float64), inv_dist)

        for class_idx, cls in enumerate(self.classes_):
            scores[:, class_idx] = np.sum(weights * (neighbor_labels == cls), axis=1)

        totals = np.sum(scores, axis=1, keepdims=True)
        totals = np.where(totals > 0.0, totals, 1.0)
        return scores / totals

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for samples in X."""
        self._check_is_fitted()
        assert self.classes_ is not None

        proba = self.predict_proba(X)
        best_class_indices = np.argmax(proba, axis=1)
        return self.classes_[best_class_indices]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return classification accuracy on (X, y)."""
        y_arr = np.asarray(y)
        preds = self.predict(X)
        return float(np.mean(preds == y_arr))

    def save(self, path: str | Path, extra_metadata: dict | None = None) -> Path:
        """Persist the fitted classifier to a compressed .npz archive."""
        self._check_is_fitted()
        assert self.X_train_ is not None and self.y_train_ is not None

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        config = {
            "k": self.k,
            "metric": self.metric,
            "weights": self.weights,
            "batch_size": self.batch_size,
            "eps": self.eps,
            "extra_metadata": extra_metadata or {},
        }
        np.savez_compressed(
            out_path,
            X_train=self.X_train_,
            y_train=self.y_train_,
            config_json=np.array(json.dumps(config)),
        )
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> tuple["KNNClassifier", dict]:
        """Load a saved classifier and any extra metadata from a .npz archive."""
        with np.load(Path(path), allow_pickle=False) as data:
            config = json.loads(str(data["config_json"].item()))
            model = cls(
                k=config["k"],
                metric=config["metric"],
                weights=config["weights"],
                batch_size=config.get("batch_size", 256),
                eps=config.get("eps", 1e-8),
            )
            model.fit(data["X_train"], data["y_train"])
            return model, config.get("extra_metadata", {})

