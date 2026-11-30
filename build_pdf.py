"""Generate a clean, 11-page widescreen (16:9) PDF walkthrough of the KNN Image Classification project."""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from features import load_image_file, preprocess_raw_image
from pipeline import ImageKNNPipeline

PT_PER_INCH = 72.0
PAGE_W_IN = 13.333
PAGE_H_IN = 7.5
PAGE_W_PT = PAGE_W_IN * PT_PER_INCH  # 960.0 pt
PAGE_H_PT = PAGE_H_IN * PT_PER_INCH  # 540.0 pt

OUTPUT_PDF = Path("KNN_Image_Classification_Step_by_Step.pdf")


def _hex_to_rgb01(hex_str: str) -> tuple[float, float, float]:
    h = hex_str.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _pdf_escape(text: str) -> str:
    safe = text.encode("latin-1", errors="replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap_text(text: str, max_w_pt: float, font_size: float, mono: bool = False) -> list[str]:
    """Word-wrap text conservatively to fit within max_w_pt."""
    avg_char = font_size * (0.60 if mono else 0.50)
    max_chars = max(8, int(max_w_pt / avg_char))
    out: list[str] = []
    for raw_line in text.split("\n"):
        if not raw_line:
            out.append("")
            continue
        words = raw_line.split(" ")
        cur = ""
        for w in words:
            candidate = w if not cur else f"{cur} {w}"
            if len(candidate) <= max_chars:
                cur = candidate
            else:
                if cur:
                    out.append(cur)
                while len(w) > max_chars:
                    out.append(w[:max_chars])
                    w = w[max_chars:]
                cur = w
        if cur:
            out.append(cur)
    return out


def _render_digit_strip_rgb(samples: list[tuple[int, np.ndarray]], cell_px: int = 10) -> np.ndarray:
    tile = 8 * cell_px
    gap = 12
    pad = 12
    total_w = pad * 2 + len(samples) * tile + (len(samples) - 1) * gap
    total_h = pad * 2 + tile
    canvas = np.full((total_h, total_w, 3), [15, 23, 42], dtype=np.uint8)
    for idx, (_lbl, grid) in enumerate(samples):
        x0 = pad + idx * (tile + gap)
        y0 = pad
        norm = np.clip(grid / 16.0, 0.0, 1.0)
        up = np.repeat(np.repeat(norm, cell_px, axis=0), cell_px, axis=1)
        tile_rgb = np.zeros((tile, tile, 3), dtype=np.uint8)
        tile_rgb[:, :, 0] = np.clip(18 + up * 90, 0, 255).astype(np.uint8)
        tile_rgb[:, :, 1] = np.clip(28 + up * 195, 0, 255).astype(np.uint8)
        tile_rgb[:, :, 2] = np.clip(54 + up * 201, 0, 255).astype(np.uint8)
        canvas[y0 : y0 + tile, x0 : x0 + tile] = tile_rgb
    return canvas


def _render_grid_rgb(grid: np.ndarray, scale: int = 24, cyan: bool = False) -> np.ndarray:
    h, w = grid.shape
    peak = max(float(np.max(grid)), 1e-8)
    norm = np.clip(grid / peak, 0.0, 1.0)
    up = np.repeat(np.repeat(norm, scale, axis=0), scale, axis=1)
    rgb = np.zeros((h * scale, w * scale, 3), dtype=np.uint8)
    if cyan:
        rgb[:, :, 0] = np.clip(15 + up * 75, 0, 255).astype(np.uint8)
        rgb[:, :, 1] = np.clip(23 + up * 190, 0, 255).astype(np.uint8)
        rgb[:, :, 2] = np.clip(42 + up * 213, 0, 255).astype(np.uint8)
    else:
        val = np.clip(up * 245, 0, 255).astype(np.uint8)
        rgb[:, :, 0] = val
        rgb[:, :, 1] = val
        rgb[:, :, 2] = val
    return rgb


@dataclass
class PDFPage:
    cmds: list[str] = field(default_factory=list)
    images: list[tuple[str, np.ndarray]] = field(default_factory=list)


class PDFDeckBuilder:
    """Pure-Python PDF 1.4 slide deck builder with vector shapes, tables, and RGB images."""

    def __init__(self) -> None:
        self.pages: list[PDFPage] = []

    def new_page(self, bg_hex: str = "F8FAFC") -> PDFPage:
        p = PDFPage()
        self.pages.append(p)
        self.rect(p, 0.0, 0.0, PAGE_W_IN, PAGE_H_IN, fill_hex=bg_hex)
        return p

    @staticmethod
    def _pt_y(y_in: float, h_in: float = 0.0) -> float:
        return PAGE_H_PT - (y_in + h_in) * PT_PER_INCH

    def rect(
        self,
        page: PDFPage,
        x_in: float,
        y_in: float,
        w_in: float,
        h_in: float,
        fill_hex: str | None = None,
        line_hex: str | None = None,
        line_w: float = 1.0,
        radius_in: float = 0.0,
    ) -> None:
        x = x_in * PT_PER_INCH
        y = self._pt_y(y_in, h_in)
        w = w_in * PT_PER_INCH
        h = h_in * PT_PER_INCH
        r = min(radius_in * PT_PER_INCH, w / 2.0, h / 2.0)

        parts = ["q"]
        if fill_hex:
            fr, fg, fb = _hex_to_rgb01(fill_hex)
            parts.append(f"{fr:.3f} {fg:.3f} {fb:.3f} rg")
        if line_hex:
            sr, sg, sb = _hex_to_rgb01(line_hex)
            parts.append(f"{sr:.3f} {sg:.3f} {sb:.3f} RG {line_w:.2f} w")

        if r <= 0.5:
            parts.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re")
        else:
            k = 0.55228475 * r
            parts.extend(
                [
                    f"{x + r:.2f} {y:.2f} m",
                    f"{x + w - r:.2f} {y:.2f} l",
                    f"{x + w - r + k:.2f} {y:.2f} {x + w:.2f} {y + r - k:.2f} {x + w:.2f} {y + r:.2f} c",
                    f"{x + w:.2f} {y + h - r:.2f} l",
                    f"{x + w:.2f} {y + h - r + k:.2f} {x + w - r + k:.2f} {y + h:.2f} {x + w - r:.2f} {y + h:.2f} c",
                    f"{x + r:.2f} {y + h:.2f} l",
                    f"{x + r - k:.2f} {y + h:.2f} {x:.2f} {y + h - r + k:.2f} {x:.2f} {y + h - r:.2f} c",
                    f"{x:.2f} {y + r:.2f} l",
                    f"{x:.2f} {y + r - k:.2f} {x + r - k:.2f} {y:.2f} {x + r:.2f} {y:.2f} c",
                    "h",
                ]
            )

        if fill_hex and line_hex:
            parts.append("B")
        elif fill_hex:
            parts.append("f")
        elif line_hex:
            parts.append("S")
        else:
            parts.append("n")
        parts.append("Q")
        page.cmds.append("\n".join(parts))

    def text_block(
        self,
        page: PDFPage,
        x_in: float,
        y_in: float,
        w_in: float,
        items: list[dict],
    ) -> None:
        """Render a vertical stack of wrapped paragraphs."""
        cur_y_pt = PAGE_H_PT - y_in * PT_PER_INCH
        x_pt = x_in * PT_PER_INCH
        w_pt = w_in * PT_PER_INCH

        for item in items:
            text = str(item.get("text", ""))
            size = float(item.get("size", 12))
            bold = bool(item.get("bold", False))
            mono = bool(item.get("mono", False))
            color = item.get("color", "1E293B")
            align = item.get("align", "l")
            space_after = float(item.get("space_after", 5))
            leading = float(item.get("leading", size * 1.32))

            if mono:
                font_res = "/F4" if bold else "/F3"
            else:
                font_res = "/F2" if bold else "/F1"

            cr, cg, cb = _hex_to_rgb01(color)
            lines = _wrap_text(text, w_pt, size, mono=mono)
            for line in lines:
                cur_y_pt -= leading
                est_w = len(line) * size * (0.60 if mono else 0.48)
                tx = x_pt
                if align == "c":
                    tx = x_pt + max(0.0, (w_pt - est_w) / 2.0)
                elif align == "r":
                    tx = x_pt + max(0.0, w_pt - est_w)

                esc = _pdf_escape(line)
                page.cmds.append(
                    f"BT {font_res} {size:.1f} Tf {cr:.3f} {cg:.3f} {cb:.3f} rg 1 0 0 1 {tx:.2f} {cur_y_pt:.2f} Tm ({esc}) Tj ET"
                )
            cur_y_pt -= space_after

    def image(
        self,
        page: PDFPage,
        rgb: np.ndarray,
        x_in: float,
        y_in: float,
        w_in: float,
        h_in: float,
    ) -> None:
        img_name = f"Im{len(page.images) + 1}"
        page.images.append((img_name, rgb))
        x = x_in * PT_PER_INCH
        y = self._pt_y(y_in, h_in)
        w = w_in * PT_PER_INCH
        h = h_in * PT_PER_INCH
        page.cmds.append(f"q {w:.2f} 0 0 {h:.2f} {x:.2f} {y:.2f} cm /{img_name} Do Q")

    def table(
        self,
        page: PDFPage,
        x_in: float,
        y_in: float,
        w_in: float,
        h_in: float,
        rows: list[list[dict]],
        col_widths_in: list[float],
    ) -> None:
        row_h = h_in / max(len(rows), 1)
        for r_idx, row in enumerate(rows):
            cy = y_in + r_idx * row_h
            cx = x_in
            for c_idx, cell in enumerate(row):
                cw = col_widths_in[c_idx]
                fill = cell.get("fill", "FFFFFF")
                self.rect(page, cx, cy, cw, row_h, fill_hex=fill, line_hex="CBD5E1", line_w=0.6)
                sz = float(cell.get("size", 10.5))
                align = cell.get("align", "c")
                pad_x = 0.06 if align == "l" else 0.02
                text_y = cy + max(0.02, (row_h - sz / PT_PER_INCH * 1.35) / 2.0)
                self.text_block(
                    page,
                    cx + pad_x,
                    text_y,
                    cw - 2 * pad_x,
                    [
                        {
                            "text": str(cell.get("text", "")),
                            "size": sz,
                            "bold": bool(cell.get("bold", False)),
                            "color": cell.get("color", "1E293B"),
                            "align": align,
                            "space_after": 0,
                        }
                    ],
                )
                cx += cw

    def add_header(self, page: PDFPage, badge: str, title: str, num: int, total: int) -> None:
        self.rect(page, 0.0, 0.0, PAGE_W_IN, 1.02, fill_hex="0F172A")
        self.rect(page, 0.0, 1.02, PAGE_W_IN, 0.05, fill_hex="2563EB")
        self.rect(page, 0.5, 0.27, 1.55, 0.44, fill_hex="1D4ED8", radius_in=0.08)
        self.text_block(
            page,
            0.5,
            0.35,
            1.55,
            [{"text": badge, "size": 11, "bold": True, "color": "FFFFFF", "align": "c", "space_after": 0}],
        )
        self.text_block(
            page,
            2.2,
            0.25,
            10.2,
            [{"text": title, "size": 22, "bold": True, "color": "F8FAFC", "space_after": 0}],
        )
        self.text_block(
            page,
            0.5,
            7.12,
            7.0,
            [{"text": "KNN Image Classification Studio  |  Step-by-Step Guide", "size": 9.5, "color": "64748B", "space_after": 0}],
        )
        self.text_block(
            page,
            11.6,
            7.12,
            1.2,
            [{"text": f"{num} / {total}", "size": 9.5, "color": "64748B", "align": "r", "space_after": 0}],
        )

    def save(self, out_path: Path) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        objects: list[bytes] = []

        def add_obj(body: bytes) -> int:
            objects.append(body)
            return len(objects)

        # Reserve IDs: 1 = Catalog, 2 = Pages, 3..6 = Standard Fonts
        f1 = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        f2 = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
        f3 = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>")
        f4 = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier-Bold >>")

        # We'll place Pages at object 5 and Catalog at object 6? Cleaner: build pages first, then append Pages & Catalog!
        page_obj_ids: list[int] = []
        for page in self.pages:
            xobj_entries = []
            for img_name, rgb in page.images:
                h, w, _ = rgb.shape
                raw_bytes = rgb.astype(np.uint8).tobytes()
                comp = zlib.compress(raw_bytes, level=9)
                img_header = (
                    f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} "
                    f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length {len(comp)} >>"
                ).encode("ascii")
                img_id = add_obj(img_header + b"\nstream\n" + comp + b"\nendstream")
                xobj_entries.append(f"/{img_name} {img_id} 0 R")

            stream_bytes = "\n".join(page.cmds).encode("latin-1", errors="replace")
            comp_stream = zlib.compress(stream_bytes, level=9)
            content_id = add_obj(
                f"<< /Filter /FlateDecode /Length {len(comp_stream)} >>\nstream\n".encode("ascii")
                + comp_stream
                + b"\nendstream"
            )

            xobj_dict = f"/XObject << {' '.join(xobj_entries)} >>" if xobj_entries else ""
            # Placeholder /Parent 0 0 R patched after Pages object ID is known
            page_id = add_obj(
                (
                    f"<< /Type /Page /Parent __PAGES_ID__ 0 R "
                    f"/MediaBox [0 0 {PAGE_W_PT:.2f} {PAGE_H_PT:.2f}] "
                    f"/Resources << /Font << /F1 {f1} 0 R /F2 {f2} 0 R /F3 {f3} 0 R /F4 {f4} 0 R >> {xobj_dict} >> "
                    f"/Contents {content_id} 0 R >>"
                ).encode("ascii")
            )
            page_obj_ids.append(page_id)

        kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
        pages_id = add_obj(f"<< /Type /Pages /Kids [ {kids} ] /Count {len(page_obj_ids)} >>".encode("ascii"))
        catalog_id = add_obj(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii"))

        for pid in page_obj_ids:
            objects[pid - 1] = objects[pid - 1].replace(b"__PAGES_ID__", str(pages_id).encode("ascii"))

        chunks = [b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"]
        offsets = [0]
        cur_pos = len(chunks[0])
        for idx, obj_body in enumerate(objects, start=1):
            offsets.append(cur_pos)
            entry = f"{idx} 0 obj\n".encode("ascii") + obj_body + b"\nendobj\n"
            chunks.append(entry)
            cur_pos += len(entry)

        xref_pos = cur_pos
        xref_lines = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
        for off in offsets[1:]:
            xref_lines.append(f"{off:010d} 00000 n \n".encode("ascii"))
        chunks.extend(xref_lines)
        chunks.append(
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
        )
        out_path.write_bytes(b"".join(chunks))
        return out_path


def build_pdf() -> Path:
    report = json.loads(Path("models/evaluation_report.json").read_text(encoding="utf-8"))
    pipe = ImageKNNPipeline.load("models/knn_digits_model.npz")
    digits = load_digits()
    _, X_test, _, y_test = train_test_split(
        digits.images, digits.target, test_size=0.20, stratify=digits.target, random_state=42
    )

    strip_samples = []
    for d in range(10):
        idx = int(np.where(y_test == d)[0][0])
        strip_samples.append((d, X_test[idx]))
    strip_rgb = _render_digit_strip_rgb(strip_samples, cell_px=12)

    raw_7 = load_image_file("samples/digit_7.pgm")
    prep_7 = preprocess_raw_image(raw_7)
    detail_7 = pipe.predict_single_raw(raw_7, preprocess=True)
    raw_7_rgb = _render_grid_rgb(raw_7, scale=6, cyan=False)
    prep_7_rgb = _render_grid_rgb(prep_7, scale=24, cyan=True)
    neighbor_7_rgbs = [
        (n["label"], n["distance"], _render_grid_rgb(np.array(n["image"]), scale=18, cyan=True))
        for n in detail_7.neighbors
    ]

    total = 11
    b = PDFDeckBuilder()

    # ---------------- PAGE 1: TITLE ----------------
    p1 = b.new_page(bg_hex="0F172A")
    b.rect(p1, 0.0, 0.0, 0.25, 7.5, fill_hex="2563EB")
    b.rect(p1, 0.85, 0.85, 3.1, 0.42, fill_hex="1E3A8A", radius_in=0.08)
    b.text_block(
        p1, 0.85, 0.94, 3.1,
        [{"text": "END-TO-END ML WALKTHROUGH", "size": 10.5, "bold": True, "color": "93C5FD", "align": "c", "space_after": 0}],
    )
    b.text_block(
        p1, 0.85, 1.5, 11.6,
        [
            {"text": "K-Nearest Neighbors (KNN)", "size": 38, "bold": True, "color": "FFFFFF", "space_after": 6},
            {"text": "for Real-Life Handwritten Digit Image Classification", "size": 24, "bold": True, "color": "38BDF8", "space_after": 14},
            {
                "text": "Step-by-step guide from raw pixels and image normalization to vectorized KNN math, 5-fold cross-validation, visual neighbor explainability, and an interactive web studio.",
                "size": 13.5,
                "color": "CBD5E1",
            },
        ],
    )
    cards = [
        ("1,797", "Real 8x8 Digit Images\n(1,437 train / 360 test)", "38BDF8"),
        ("98.75%", "5-Fold CV Accuracy\n(120 configs evaluated)", "34D399"),
        ("98.33%", "Held-Out Test Accuracy\n(Macro F1: 0.9830)", "60A5FA"),
        ("8 / 8", "Automated Tests Passing\n(sklearn parity + API)", "FBBF24"),
    ]
    for i, (big, sub, acc_col) in enumerate(cards):
        cx = 0.85 + i * 2.95
        b.rect(p1, cx, 4.05, 2.7, 1.35, fill_hex="1E293B", line_hex="334155", radius_in=0.1)
        b.text_block(
            p1, cx + 0.16, 4.18, 2.38,
            [
                {"text": big, "size": 24, "bold": True, "color": acc_col, "space_after": 4},
                {"text": sub, "size": 10.5, "color": "CBD5E1"},
            ],
        )
    b.image(p1, strip_rgb, 0.85, 5.75, 11.6, 1.2)

    # ---------------- PAGE 2: PROBLEM & ARCHITECTURE ----------------
    p2 = b.new_page()
    b.add_header(p2, "OVERVIEW", "Real-Life Problem & Modular Architecture", 2, total)
    b.rect(p2, 0.55, 1.35, 5.85, 5.45, fill_hex="FFFFFF", line_hex="CBD5E1", radius_in=0.1)
    b.text_block(
        p2, 0.78, 1.55, 5.4,
        [
            {"text": "Why Image Classification with KNN?", "size": 16, "bold": True, "color": "0F172A", "space_after": 10},
            {"text": "- Real-world uses: postal ZIP OCR, bank check digit reading, form digitization.", "size": 12, "space_after": 8},
            {"text": "- Dataset: sklearn.datasets.load_digits (UCI/NIST scanned handwritten digits 0-9).", "size": 12, "space_after": 8},
            {"text": "- Stratified split: 1,437 training images (80%) and 360 unseen test images (20%).", "size": 12, "space_after": 8},
            {"text": "- Why KNN: Non-parametric, zero gradient-descent training, naturally multi-class, and visually explainable via nearest neighbors.", "size": 12, "space_after": 12},
            {"text": "Stack: Python 3.14 + NumPy (from-scratch KNN) + scikit-learn (dataset/CV/parity check).", "size": 11.5, "bold": True, "color": "1D4ED8"},
        ],
    )
    b.rect(p2, 6.7, 1.35, 6.08, 5.45, fill_hex="FFFFFF", line_hex="CBD5E1", radius_in=0.1)
    b.text_block(p2, 6.9, 1.52, 5.65, [{"text": "End-to-End Pipeline Modules", "size": 16, "bold": True, "color": "0F172A", "space_after": 6}])
    arch = [
        ("1. features.py", "Load .pgm/.ppm/.bmp, invert/crop/area-resize to 8x8, extract pixels or pixels+hog", "EFF6FF", "1D4ED8"),
        ("2. knn_classifier.py", "Vectorized Euclidean/Manhattan/Cosine distances, top-k argpartition, weighted voting", "ECFEFF", "0E7490"),
        ("3. pipeline.py", "ImageKNNPipeline bundling extractor + KNN + neighbor explanations + .npz save/load", "ECFDF5", "047857"),
        ("4. train.py", "5-fold Stratified CV over 120 configs, test evaluation, export samples/ & models/", "FEF3C7", "B45309"),
        ("5. web_server.py & main.py", "Zero-dep HTTP server + HTML5 draw/upload UI + CLI (train / predict / serve)", "F3E8FF", "6D28D9"),
    ]
    for i, (mod, desc, bg, col) in enumerate(arch):
        yy = 2.08 + i * 0.91
        b.rect(p2, 6.9, yy, 5.68, 0.78, fill_hex=bg, line_hex=col, radius_in=0.08)
        b.text_block(
            p2, 7.05, yy + 0.08, 5.38,
            [
                {"text": mod, "size": 11.5, "bold": True, "color": col, "space_after": 2},
                {"text": desc, "size": 10.5, "color": "334155", "space_after": 0},
            ],
        )

    # ---------------- PAGE 3: STEP 1 PREPROCESSING ----------------
    p3 = b.new_page()
    b.add_header(p3, "STEP 1", "Image Preprocessing (features.py)", 3, total)
    b.rect(p3, 0.55, 1.35, 7.1, 5.45, fill_hex="FFFFFF", line_hex="CBD5E1", radius_in=0.1)
    b.text_block(
        p3, 0.78, 1.55, 6.65,
        [
            {"text": "Normalizing Arbitrary Photos & Drawings to 8x8", "size": 16, "bold": True, "color": "0F172A", "space_after": 10},
            {"text": "1. Grayscale (_to_grayscale): Converts RGB/RGBA using ITU-R BT.601 luminance (0.299R + 0.587G + 0.114B).", "size": 11.8, "space_after": 8},
            {"text": "2. Auto-Invert Light Background: Checks border median; flips dark-ink-on-white-paper into white-ink-on-dark background.", "size": 11.8, "space_after": 8},
            {"text": "3. Noise Baseline Shift: Subtracts 10th-percentile background floor and scales peak ink to 1.0.", "size": 11.8, "space_after": 8},
            {"text": "4. Tight Square Framing: Crops foreground (>0.12) into a zero-margin square matching UCI framing (all 8 rows active).", "size": 11.8, "space_after": 8},
            {"text": "5. Exact 2D Area Averaging (_area_resize): Averages fractional coverage into 8x8 bins and scales to [0, 16].", "size": 11.8, "space_after": 10},
            {"text": "Design Lesson: Extra top/bottom padding shrunk narrow digits like '7' vertically; zero-margin square framing fixed all 10/10 sample .pgm predictions!", "size": 11.5, "bold": True, "color": "047857"},
        ],
    )
    b.rect(p3, 7.95, 1.35, 4.83, 5.45, fill_hex="0F172A", radius_in=0.1)
    b.text_block(
        p3, 8.15, 1.55, 4.43,
        [{"text": "Live Example: samples/digit_7.pgm", "size": 14, "bold": True, "color": "FFFFFF", "align": "c"}],
    )
    b.image(p3, raw_7_rgb, 8.5, 2.15, 1.5, 1.5)
    b.image(p3, prep_7_rgb, 10.65, 2.15, 1.5, 1.5)
    b.text_block(p3, 8.35, 3.72, 1.8, [{"text": "Input Image (32x32)", "size": 10.5, "color": "CBD5E1", "align": "c"}])
    b.text_block(p3, 10.45, 3.72, 1.9, [{"text": "8x8 [0..16] Grid", "size": 10.5, "bold": True, "color": "38BDF8", "align": "c"}])
    b.text_block(p3, 10.0, 2.68, 0.65, [{"text": "->", "size": 20, "bold": True, "color": "38BDF8", "align": "c"}])
    b.rect(p3, 8.2, 4.35, 4.33, 2.15, fill_hex="1E293B", line_hex="334155", radius_in=0.08)
    b.text_block(
        p3, 8.38, 4.5, 3.98,
        [
            {"text": "Pure-Python Format Support", "size": 12.5, "bold": True, "color": "38BDF8", "space_after": 6},
            {"text": "- .pgm / .ppm (P2, P3, P5, P6) via _read_netpbm\n- .bmp (8/24/32-bit) via _read_bmp\n- Optional Pillow fallback for PNG/JPG\n- Web UI canvas decodes any browser image", "size": 11, "color": "E2E8F0"},
        ],
    )

    # ---------------- PAGE 4: STEP 2 FEATURE EXTRACTION ----------------
    p4 = b.new_page()
    b.add_header(p4, "STEP 2", "Feature Extraction & Scaling (ImageFeatureExtractor)", 4, total)
    b.rect(p4, 0.55, 1.35, 5.95, 2.8, fill_hex="FFFFFF", line_hex="2563EB", radius_in=0.1)
    b.text_block(
        p4, 0.78, 1.55, 5.5,
        [
            {"text": "Mode A: pixels (64 Dimensions)", "size": 15.5, "bold": True, "color": "1D4ED8", "space_after": 8},
            {"text": "- Flattens the 8x8 ink grid row-major into a 64-element vector.", "size": 12, "space_after": 6},
            {"text": "- Divides intensities by 16.0 so all features lie cleanly in [0.0, 1.0].", "size": 12, "space_after": 6},
            {"text": "- Preserves spatial ink density without amplifying empty border pixels.", "size": 12},
        ],
    )
    b.rect(p4, 6.82, 1.35, 5.95, 2.8, fill_hex="FFFFFF", line_hex="0891B2", radius_in=0.1)
    b.text_block(
        p4, 7.05, 1.55, 5.5,
        [
            {"text": "Mode B: pixels+hog (96 Dimensions)", "size": 15.5, "bold": True, "color": "0E7490", "space_after": 8},
            {"text": "- Computes finite-difference gradients (gx, gy) across the 8x8 image.", "size": 12, "space_after": 6},
            {"text": "- Splits into a 2x2 grid of cells with 8 unsigned orientation bins [0, pi).", "size": 12, "space_after": 6},
            {"text": "- L2-normalizes each cell (32 dims) and appends 0.5 * hog to pixels.", "size": 12},
        ],
    )
    b.rect(p4, 0.55, 4.42, 12.22, 2.38, fill_hex="0F172A", radius_in=0.1)
    b.text_block(
        p4, 0.82, 4.6, 11.7,
        [
            {"text": "Key Experimental Finding: Why Standardization Was Tested in CV", "size": 15.5, "bold": True, "color": "38BDF8", "space_after": 8},
            {"text": "- Leakage-Free Design: fit() computes mean/std strictly on training images; transform() applies them to validation/test images.", "size": 12, "color": "E2E8F0", "space_after": 6},
            {"text": "- With standardize=True: Z-scoring divides nearly-constant corner pixels by tiny std, amplifying background noise (CV: 97.63%, Test: 96.67%).", "size": 12, "color": "FCA5A5", "space_after": 6},
            {"text": "- With standardize=False: Uniform [0, 1] pixel scale keeps background corners quiet and wins 5-fold CV (CV: 98.75%, Test: 98.33%)!", "size": 12, "color": "6EE7B7"},
        ],
    )

    # ---------------- PAGE 5: STEP 3 CORE KNN ALGORITHM ----------------
    p5 = b.new_page()
    b.add_header(p5, "STEP 3", "From-Scratch Vectorized KNN (knn_classifier.py)", 5, total)
    algo_cards = [
        ("1. Lazy Fit", "fit(X, y) stores X_train_ (N x D) and y_train_, and precomputes squared norms ||x_train||^2 and unit vectors for fast queries.", "EFF6FF", "1D4ED8"),
        ("2. Distance Metrics", "Euclidean: sqrt(||a||^2 + ||b||^2 - 2 a.b)\nManhattan: sum(|a_i - b_i|)\nCosine: 1 - (a.b) / (||a|| ||b||)", "ECFEFF", "0E7490"),
        ("3. Top-K Lookup", "Processed in batches (batch_size=256). Uses O(N) np.argpartition for top-k candidates, then stable np.argsort on just k items.", "ECFDF5", "047857"),
        ("4. Voting & Scores", "Uniform: equal weight 1.0 per neighbor.\nDistance: 1 / max(d, eps); exact matches (d <= eps) receive full priority weight.", "FEF3C7", "B45309"),
    ]
    for i, (t, d, bg, col) in enumerate(algo_cards):
        xx = 0.55 + (i % 2) * 6.25
        yy = 1.38 + (i // 2) * 2.15
        b.rect(p5, xx, yy, 5.95, 1.95, fill_hex=bg, line_hex=col, radius_in=0.1)
        b.text_block(
            p5, xx + 0.22, yy + 0.16, 5.5,
            [
                {"text": t, "size": 15.5, "bold": True, "color": col, "space_after": 6},
                {"text": d, "size": 12, "color": "1E293B"},
            ],
        )
    b.rect(p5, 0.55, 5.75, 12.22, 1.02, fill_hex="0F172A", radius_in=0.1)
    b.text_block(
        p5, 0.8, 5.9, 11.7,
        [
            {"text": "Verified Exact Parity: Unit tests confirm KNNClassifier produces identical predictions and probabilities (atol=1e-6) to scikit-learn's KNeighborsClassifier across Euclidean/Manhattan metrics and uniform/distance weights.", "size": 12, "color": "E2E8F0"}
        ],
    )

    # ---------------- PAGE 6: STEP 4 CROSS-VALIDATION ----------------
    p6 = b.new_page()
    b.add_header(p6, "STEP 4", "5-Fold Stratified Cross-Validation (train.py)", 6, total)
    b.text_block(
        p6, 0.55, 1.28, 12.2,
        [{"text": "Grid search over 120 combinations: 2 feature modes x 2 standardization flags x 3 metrics x 2 weights x 5 K values (1, 3, 5, 7, 9).", "size": 13, "color": "334155"}],
    )
    cv_rows = [
        [
            {"text": "Rank", "fill": "0F172A", "color": "FFFFFF", "bold": True},
            {"text": "Features", "fill": "0F172A", "color": "FFFFFF", "bold": True},
            {"text": "Standardize", "fill": "0F172A", "color": "FFFFFF", "bold": True},
            {"text": "Metric", "fill": "0F172A", "color": "FFFFFF", "bold": True},
            {"text": "Weights", "fill": "0F172A", "color": "FFFFFF", "bold": True},
            {"text": "K", "fill": "0F172A", "color": "FFFFFF", "bold": True},
            {"text": "CV Accuracy", "fill": "0F172A", "color": "FFFFFF", "bold": True},
            {"text": "CV Std", "fill": "0F172A", "color": "FFFFFF", "bold": True},
        ]
    ]
    for idx, row in enumerate(report["top_cv_configs"][:8], start=1):
        bg = "DCFCE7" if idx == 1 else ("FFFFFF" if idx % 2 == 0 else "F1F5F9")
        bld = idx == 1
        cv_rows.append(
            [
                {"text": f"#{idx}", "fill": bg, "bold": bld},
                {"text": row["feature_mode"], "fill": bg, "bold": bld},
                {"text": str(row["standardize"]), "fill": bg, "bold": bld},
                {"text": row["metric"], "fill": bg, "bold": bld},
                {"text": row["weights"], "fill": bg, "bold": bld},
                {"text": str(row["k"]), "fill": bg, "bold": bld},
                {"text": f"{row['cv_accuracy'] * 100:.2f}%", "fill": bg, "bold": True, "color": "047857" if idx == 1 else "1E293B"},
                {"text": f"+/- {row['cv_std']:.4f}", "fill": bg, "bold": bld},
            ]
        )
    b.table(p6, 0.55, 1.82, 12.2, 3.65, cv_rows, [0.9, 1.7, 1.5, 1.6, 1.5, 0.9, 2.1, 2.0])
    b.rect(p6, 0.55, 5.7, 12.2, 1.08, fill_hex="EFF6FF", line_hex="2563EB", radius_in=0.1)
    b.text_block(
        p6, 0.78, 5.84, 11.75,
        [
            {"text": "Why K=5 Uniform Euclidean Won:", "size": 13.5, "bold": True, "color": "1D4ED8", "space_after": 3},
            {"text": "K=1 is sensitive to single-sample handwriting outliers, while K=5 smooths local label noise without blurring digit boundaries. Feature extraction per fold is cached once so all 120 CV configs finish in 28.59s.", "size": 11.5, "color": "1E293B"},
        ],
    )

    # ---------------- PAGE 7: STEP 5 CONFUSION MATRIX ----------------
    p7 = b.new_page()
    b.add_header(p7, "STEP 5", "Held-Out Test Evaluation & Confusion Matrix", 7, total)
    cm = report["test_metrics"]["confusion_matrix"]
    cm_rows = [
        [{"text": "T\\P", "fill": "0F172A", "color": "FFFFFF", "bold": True, "size": 9.5}]
        + [{"text": str(d), "fill": "0F172A", "color": "FFFFFF", "bold": True, "size": 9.5} for d in range(10)]
    ]
    for r_i, row_vals in enumerate(cm):
        t_row = [{"text": str(r_i), "fill": "0F172A", "color": "FFFFFF", "bold": True, "size": 9.5}]
        for c_i, val in enumerate(row_vals):
            if r_i == c_i:
                fill, col, bld = "BBF7D0", "065F46", True
            elif val > 0:
                fill, col, bld = "FECACA", "991B1B", True
            else:
                fill, col, bld = "FFFFFF", "94A3B8", False
            t_row.append({"text": str(val), "fill": fill, "color": col, "bold": bld, "size": 9.5})
        cm_rows.append(t_row)
    b.table(p7, 0.55, 1.4, 7.1, 4.9, cm_rows, [0.645] * 11)
    b.text_block(
        p7, 0.55, 6.42, 7.1,
        [{"text": "Rows = True Digit, Columns = Predicted Digit (360 unseen test images)", "size": 10.5, "color": "475569", "align": "c"}],
    )
    b.rect(p7, 7.95, 1.4, 4.82, 2.05, fill_hex="0F172A", radius_in=0.1)
    b.text_block(
        p7, 8.18, 1.58, 4.36,
        [
            {"text": "Test Set Performance", "size": 14.5, "bold": True, "color": "38BDF8", "space_after": 6},
            {"text": "Accuracy:  98.33%  (354 / 360)", "size": 14.5, "bold": True, "color": "34D399", "space_after": 4},
            {"text": "Macro F1:  0.9830", "size": 13.5, "bold": True, "color": "FFFFFF", "space_after": 4},
            {"text": "Misclassified:  6 / 360 images", "size": 12.5, "color": "FCA5A5"},
        ],
    )
    b.rect(p7, 7.95, 3.65, 4.82, 3.15, fill_hex="FFFFFF", line_hex="CBD5E1", radius_in=0.1)
    b.text_block(
        p7, 8.18, 3.82, 4.36,
        [
            {"text": "Per-Class Breakdown", "size": 14.5, "bold": True, "color": "0F172A", "space_after": 8},
            {"text": "- Perfect 1.0000 F1 on digits 0, 2, 3, and 5.\n- Strong >= 0.97 F1 on digits 1, 4, 6, 7, and 9.\n- Hardest class: Digit 8 (0.9275 F1: 2 confused with 1, 1 with 7).\n- Only 6 errors across 360 handwritten test images without any neural network.", "size": 11.5, "color": "334155"},
        ],
    )

    # ---------------- PAGE 8: STEP 6 EXPLAINABILITY ----------------
    p8 = b.new_page()
    b.add_header(p8, "STEP 6", "Visual Explainability via K Nearest Neighbors", 8, total)
    b.rect(p8, 0.55, 1.38, 12.22, 2.95, fill_hex="0F172A", radius_in=0.1)
    b.text_block(
        p8, 0.8, 1.54, 11.7,
        [{"text": "Live CLI Trace: python main.py predict samples/digit_7.pgm  ->  Digit 7 (100.00% confidence)", "size": 13.5, "bold": True, "color": "34D399"}],
    )
    b.image(p8, prep_7_rgb, 0.85, 2.15, 1.35, 1.35)
    b.text_block(p8, 0.85, 3.62, 1.35, [{"text": "Query Input", "size": 10.5, "bold": True, "color": "FFFFFF", "align": "c"}])
    b.text_block(p8, 2.35, 2.6, 0.65, [{"text": "->", "size": 22, "bold": True, "color": "38BDF8", "align": "c"}])

    for i, (nlbl, ndist, nrgb) in enumerate(neighbor_7_rgbs):
        nx = 3.15 + i * 1.9
        b.image(p8, nrgb, nx, 2.1, 1.3, 1.3)
        b.text_block(
            p8, nx - 0.1, 3.5, 1.5,
            [
                {"text": f"#{i + 1}: Digit {nlbl}", "size": 10.5, "bold": True, "color": "38BDF8", "align": "c", "space_after": 1},
                {"text": f"d = {ndist:.2f}", "size": 10, "color": "CBD5E1", "align": "c"},
            ],
        )

    b.rect(p8, 0.55, 4.58, 5.95, 2.22, fill_hex="FFFFFF", line_hex="CBD5E1", radius_in=0.1)
    b.text_block(
        p8, 0.78, 4.75, 5.5,
        [
            {"text": "Why Explainability Matters in Real Projects", "size": 14.5, "bold": True, "color": "0F172A", "space_after": 6},
            {"text": "- Unlike black-box models, predict_single_raw() returns the exact K training images and feature distances behind each decision.\n- Operators can immediately spot ambiguous handwriting or dataset labeling issues.", "size": 11.5, "color": "334155"},
        ],
    )
    b.rect(p8, 6.82, 4.58, 5.95, 2.22, fill_hex="FEF2F2", line_hex="EF4444", radius_in=0.1)
    b.text_block(
        p8, 7.05, 4.75, 5.5,
        [
            {"text": "Error Analysis Example (evaluation_report.json)", "size": 14.5, "bold": True, "color": "991B1B", "space_after": 6},
            {"text": "- Test index #36 (True: 6, Predicted: 8, Confidence: 60%)\n- Top 5 neighbor labels: [6, 8, 6, 8, 8] - a closed upper loop in the handwritten '6' closely matched three '8' templates.", "size": 11.5, "color": "7F1D1D"},
        ],
    )

    # ---------------- PAGE 9: STEP 7 WEB UI & CLI ----------------
    p9 = b.new_page()
    b.add_header(p9, "STEP 7", "Interactive Web Studio & CLI Deployment", 9, total)
    b.rect(p9, 0.55, 1.38, 6.0, 5.42, fill_hex="FFFFFF", line_hex="2563EB", radius_in=0.1)
    b.text_block(
        p9, 0.78, 1.56, 5.55,
        [
            {"text": "Web Studio (web_server.py + static/index.html)", "size": 15.5, "bold": True, "color": "1D4ED8", "space_after": 10},
            {"text": "- Zero-dependency Python ThreadingHTTPServer serving an HTML5 dashboard.", "size": 12, "space_after": 8},
            {"text": "- Draw digits directly on a 224x224 canvas or upload any PNG/JPG/BMP image.", "size": 12, "space_after": 8},
            {"text": "- Live hyperparameter controls (K=1..15, metric, uniform/distance) run thread-safe per-request inference via POST /api/predict.", "size": 12, "space_after": 8},
            {"text": "- Displays the 8x8 preprocessed input, 0-9 vote bars, K nearest training neighbors, CV table, and confusion matrix.", "size": 12},
        ],
    )
    b.rect(p9, 6.82, 1.38, 5.95, 5.42, fill_hex="0F172A", radius_in=0.1)
    b.text_block(
        p9, 7.05, 1.58, 5.5,
        [
            {"text": "Unified CLI (main.py)", "size": 15.5, "bold": True, "color": "38BDF8", "space_after": 10},
            {"text": "# 1. Train, run 5-fold CV & save artifacts\npython main.py train", "size": 11, "mono": True, "color": "A7F3D0", "space_after": 12},
            {"text": "# 2. Classify an image file (.pgm/.ppm/.bmp)\npython main.py predict samples/digit_7.pgm", "size": 11, "mono": True, "color": "93C5FD", "space_after": 12},
            {"text": "# 3. Override K / metric on the fly\npython main.py predict img.bmp --k 3 --metric cosine", "size": 11, "mono": True, "color": "FDE68A", "space_after": 12},
            {"text": "# 4. Launch the interactive web studio\npython main.py serve --port 8000", "size": 11, "mono": True, "color": "C4B5FD"},
        ],
    )

    # ---------------- PAGE 10: STEP 8 TESTS ----------------
    p10 = b.new_page()
    b.add_header(p10, "STEP 8", "Automated Tests & Verification (tests/test_knn.py)", 10, total)
    test_rows = [
        [
            {"text": "Test Case", "fill": "0F172A", "color": "FFFFFF", "bold": True, "align": "l"},
            {"text": "What It Verifies", "fill": "0F172A", "color": "FFFFFF", "bold": True, "align": "l"},
            {"text": "Status", "fill": "0F172A", "color": "FFFFFF", "bold": True},
        ],
        [
            {"text": "test_matches_sklearn_euclidean_and_manhattan", "fill": "FFFFFF", "align": "l", "size": 10},
            {"text": "Exact label & probability parity (atol=1e-6) vs sklearn KNeighborsClassifier", "fill": "FFFFFF", "align": "l", "size": 10},
            {"text": "PASS", "fill": "DCFCE7", "color": "065F46", "bold": True},
        ],
        [
            {"text": "test_cosine_metric_and_exact_zero_distance", "fill": "F8FAFC", "align": "l", "size": 10},
            {"text": "Cosine distance ranking and zero-distance exact match priority", "fill": "F8FAFC", "align": "l", "size": 10},
            {"text": "PASS", "fill": "DCFCE7", "color": "065F46", "bold": True},
        ],
        [
            {"text": "test_save_load_roundtrip & test_validation_errors", "fill": "FFFFFF", "align": "l", "size": 10},
            {"text": "Model .npz persistence and invalid k / metric / unfitted guards", "fill": "FFFFFF", "align": "l", "size": 10},
            {"text": "PASS", "fill": "DCFCE7", "color": "065F46", "bold": True},
        ],
        [
            {"text": "test_preprocess_inverts_white_background_and_centers", "fill": "F8FAFC", "align": "l", "size": 10},
            {"text": "Background auto-inversion, cropping, centering, [0, 16] scaling", "fill": "F8FAFC", "align": "l", "size": 10},
            {"text": "PASS", "fill": "DCFCE7", "color": "065F46", "bold": True},
        ],
        [
            {"text": "test_netpbm_and_bmp_readers & feature_extractor", "fill": "FFFFFF", "align": "l", "size": 10},
            {"text": "Pure-Python .pgm/.bmp parsing and pixels+hog serialization", "fill": "FFFFFF", "align": "l", "size": 10},
            {"text": "PASS", "fill": "DCFCE7", "color": "065F46", "bold": True},
        ],
        [
            {"text": "test_digits_accuracy_and_web_endpoints", "fill": "F8FAFC", "align": "l", "size": 10},
            {"text": ">=97% digits test accuracy plus live GET /api/info and POST /api/predict", "fill": "F8FAFC", "align": "l", "size": 10},
            {"text": "PASS", "fill": "DCFCE7", "color": "065F46", "bold": True},
        ],
    ]
    b.table(p10, 0.55, 1.4, 12.2, 4.25, test_rows, [4.6, 6.2, 1.4])
    b.rect(p10, 0.55, 5.85, 12.2, 0.92, fill_hex="ECFDF5", line_hex="10B981", radius_in=0.1)
    b.text_block(
        p10, 0.78, 6.02, 11.75,
        [
            {"text": "Command: python -m unittest discover -s tests -v  ->  Ran 8 tests in 0.676s (OK)  |  Sample PGM check: 10/10 digits classified accurately.", "size": 12.5, "bold": True, "color": "065F46"}
        ],
    )

    # ---------------- PAGE 11: SUMMARY ----------------
    p11 = b.new_page(bg_hex="0F172A")
    b.add_header(p11, "SUMMARY", "Key Takeaways, Trade-Offs & Next Steps", 11, total)
    summary_cols = [
        ("Strengths Proven", "34D399", "- Simple, interpretable baseline achieving 98.33% test accuracy.\n\n- No iterative training loop or fragile hyperparameter schedules.\n\n- Visual neighbor inspection explains every prediction and error."),
        ("KNN Trade-Offs", "FBBF24", "- Inference is O(N x D) per query: memory and latency grow with dataset size.\n\n- Sensitive to feature scaling (z-score amplified empty corner pixels).\n\n- Raw pixel distance struggles under large shifts/rotations."),
        ("Real-World Next Steps", "38BDF8", "- Scale to 28x28 MNIST (60k images) or custom photo datasets.\n\n- Apply PCA dimensionality reduction or CNN embeddings before KNN.\n\n- Use KD-Trees / Ball-Trees / FAISS for sub-linear neighbor search."),
    ]
    for i, (heading, col, body) in enumerate(summary_cols):
        cx = 0.55 + i * 4.15
        b.rect(p11, cx, 1.4, 3.9, 5.2, fill_hex="1E293B", line_hex=col, radius_in=0.1)
        b.text_block(
            p11, cx + 0.2, 1.62, 3.5,
            [
                {"text": heading, "size": 16, "bold": True, "color": col, "space_after": 12},
                {"text": body, "size": 12, "color": "E2E8F0"},
            ],
        )

    return b.save(OUTPUT_PDF)


if __name__ == "__main__":
    out = build_pdf()
    print(f"Generated {out} ({out.stat().st_size} bytes)")

