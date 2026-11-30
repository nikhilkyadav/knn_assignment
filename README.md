# KNN Image Classification Studio

A complete real-life **Handwritten Digit Image Classification** project built with a **from-scratch, vectorized NumPy K-Nearest Neighbors (KNN)** implementation, image preprocessing pipeline, stratified cross-validation, CLI, and an interactive web studio.

## Project Structure

- [knn_classifier.py](knn_classifier.py) — Vectorized `KNNClassifier` supporting Euclidean (`L2`), Manhattan (`L1`), and Cosine distances, uniform or inverse-distance weighting, batch evaluation, and neighbor inspection (`kneighbors`).
- [features.py](features.py) — Image preprocessing (`preprocess_raw_image` with background inversion, foreground bounding-box cropping, square centering, and bilinear resizing), pure-Python `.pgm`/`.ppm`/`.bmp` readers, and `ImageFeatureExtractor` (`pixels` and `pixels+hog` features).
- [pipeline.py](pipeline.py) — `ImageKNNPipeline` combining feature extraction, KNN inference, neighbor explainability, `.npz` serialization, and classification metrics.
- [train.py](train.py) — 5-fold Stratified Cross-Validation grid search across feature modes, standardization, distance metrics, vote weighting, and `K`, plus held-out test evaluation and sample `.pgm` export.
- [web_server.py](web_server.py) & [static/index.html](static/index.html) — Interactive browser UI to draw digits, upload image files, inspect the 8x8 preprocessed input, experiment live with `K` / metric / weights, and inspect the `K` nearest training images.
- [main.py](main.py) — Unified CLI (`train`, `predict`, `serve`).
- [tests/test_knn.py](tests/test_knn.py) — Unit & integration tests verifying parity with `scikit-learn`, image I/O, end-to-end accuracy, and HTTP endpoints.

## Quick Start

```powershell
# 1. Train, cross-validate, and evaluate on the digits dataset
python main.py train

# 2. Classify an image file via CLI
python main.py predict samples/digit_7.pgm

# 3. Launch the interactive web UI (http://127.0.0.1:8000)
python main.py serve

# 4. Run the test suite
python -m unittest discover -s tests -v
```

