"""AMT - Computer Vision App (Gaming Edition).

PyQt5 desktop app for image classification with a gaming HUD look:
neon accents, a control-deck sidebar, a targeting-style image viewport
with grid and corner brackets, and a prediction readout with a
confidence bar.

Features (per the course task spec):
  * Upload Image: pick an image, shown in the viewport.
  * Canny: toggles between the edge map and the original image.
  * Predict: predicted class + confidence + top-3 guesses.
  * Model combo box: VGG-19, InceptionV3, AlexNet, Custom CNN.
  * Image_info: shape and dimension readouts, bottom path bar.
  * Advanced challenge: "Ensemble (all models)" averages every
    available model's probabilities.

Run:  python app.py
"""

import os
import sys

import cv2
from PyQt5.QtCore import Qt, QRectF
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QMainWindow, QProgressBar, QPushButton, QSizePolicy, QVBoxLayout,
    QWidget,
)

from predictor import ModelRegistry, ModelNotReady, TensorFlowNotInstalled

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ENSEMBLE_LABEL = "Ensemble (all models)"

# ------------------------------------------------------------- palette
BG_DEEP = "#05080F"        # viewport void
BG_APP = "#0A0E17"         # window background
BG_PANEL = "#101828"       # sidebar / readout panels
BG_WIDGET = "#16203A"      # buttons, inputs
BORDER = "#22335A"
TEXT = "#C9D6E8"
TEXT_DIM = "#6E86AD"
ACCENT_CYAN = "#00E5FF"
ACCENT_MAGENTA = "#FF2E88"
ACCENT_GREEN = "#39FF88"
ACCENT_PURPLE = "#B26BFF"
ACCENT_AMBER = "#FFB020"
ERROR = "#FF4D6D"

FONT_STACK = "'Segoe UI', 'Roboto', 'DejaVu Sans', sans-serif"
MONO_STACK = "'Consolas', 'Menlo', 'DejaVu Sans Mono', monospace"

APP_STYLE = f"""
QMainWindow, QWidget {{
    background-color: {BG_APP};
    color: {TEXT};
    font-family: {FONT_STACK};
    font-size: 13px;
}}
QFrame#panel {{
    background-color: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}
QLabel {{ background: transparent; }}
QLabel#section {{
    color: {ACCENT_CYAN};
    font-size: 11px;
    font-weight: bold;
    letter-spacing: 3px;
}}
QLabel#caption {{
    color: {TEXT_DIM};
    font-size: 10px;
    font-weight: bold;
    letter-spacing: 2px;
}}
QLabel#value {{
    background-color: {BG_DEEP};
    color: {ACCENT_CYAN};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 5px 8px;
    font-family: {MONO_STACK};
    font-size: 12px;
}}
QComboBox {{
    background-color: {BG_WIDGET};
    color: {TEXT};
    border: 1px solid {ACCENT_CYAN};
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 12px;
    font-weight: bold;
}}
QComboBox:hover {{ background-color: #1B2745; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox QAbstractItemView {{
    background-color: {BG_PANEL};
    color: {TEXT};
    border: 1px solid {ACCENT_CYAN};
    selection-background-color: {ACCENT_CYAN};
    selection-color: #06121F;
    outline: none;
}}
QProgressBar {{
    background-color: {BG_DEEP};
    border: 1px solid {BORDER};
    border-radius: 5px;
    height: 14px;
    text-align: center;
    color: #06121F;
    font-size: 10px;
    font-weight: bold;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {ACCENT_CYAN}, stop:1 {ACCENT_GREEN});
    border-radius: 4px;
}}
QToolTip {{
    background-color: {BG_PANEL};
    color: {TEXT};
    border: 1px solid {ACCENT_CYAN};
}}
"""


def nav_button_style(accent):
    """Sidebar button: dark fill, neon left rail that lights up on hover."""
    return f"""
QPushButton {{
    background-color: {BG_WIDGET};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-left: 4px solid {accent};
    border-radius: 6px;
    padding: 11px 14px;
    font-size: 13px;
    font-weight: bold;
    letter-spacing: 1px;
    text-align: left;
}}
QPushButton:hover {{
    background-color: #1C2A4E;
    color: #FFFFFF;
    border: 1px solid {accent};
    border-left: 4px solid {accent};
}}
QPushButton:pressed {{
    background-color: {accent};
    color: #06121F;
}}
QPushButton:disabled {{
    background-color: #121A2C;
    color: #46587A;
    border-left: 4px solid #2A3A5E;
}}
"""


class ImageView(QWidget):
    """Targeting-HUD viewport: grid, corner brackets, aspect-kept image."""

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(480, 360)
        self._pixmap = None
        self.mode = "STANDBY"

    def set_image(self, qimage, mode="RGB"):
        self._pixmap = QPixmap.fromImage(qimage)
        self.mode = mode
        self.update()

    def clear_image(self):
        self._pixmap = None
        self.mode = "STANDBY"
        self.update()

    def paintEvent(self, event):  # noqa: N802 (Qt naming)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        rect = self.rect()
        accent = QColor(ACCENT_MAGENTA if self.mode == "CANNY" else ACCENT_CYAN)

        # void + grid
        p.fillRect(rect, QColor(BG_DEEP))
        pen = QPen(QColor(14, 22, 38))
        pen.setWidth(1)
        p.setPen(pen)
        step = 36
        for x in range(0, rect.width(), step):
            p.drawLine(x, 0, x, rect.height())
        for y in range(0, rect.height(), step):
            p.drawLine(0, y, rect.width(), y)

        if self._pixmap is not None:
            scaled = self._pixmap.scaled(
                rect.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            x = (rect.width() - scaled.width()) // 2
            y = (rect.height() - scaled.height()) // 2
            p.drawPixmap(x, y, scaled)
            # frame around the image itself
            pen = QPen(QColor(BORDER))
            pen.setWidth(1)
            p.setPen(pen)
            p.drawRect(x, y, scaled.width() - 1, scaled.height() - 1)
        else:
            p.setPen(QColor(TEXT_DIM))
            font = QFont()
            font.setPointSize(13)
            font.setBold(True)
            font.setLetterSpacing(QFont.AbsoluteSpacing, 4)
            p.setFont(font)
            p.drawText(rect, Qt.AlignCenter, "AWAITING IMAGE INPUT")
            sub = QRectF(rect).adjusted(0, 34, 0, 0)
            font.setPointSize(9)
            font.setBold(False)
            p.setFont(font)
            p.setPen(QColor("#3E5170"))
            p.drawText(sub, Qt.AlignHCenter | Qt.AlignVCenter,
                       "press UPLOAD IMAGE to load a target")

        # mode readout, top-left
        font = QFont(MONO_STACK.replace("'", "").split(",")[0])
        font.setPointSize(9)
        font.setBold(True)
        p.setFont(font)
        p.setPen(accent)
        p.drawText(14, 22, f"MODE: {self.mode}")

        # corner brackets
        pen = QPen(accent)
        pen.setWidth(3)
        p.setPen(pen)
        i, L = 8, 22
        w, h = rect.width(), rect.height()
        p.drawLine(i, i + L, i, i)            # top-left
        p.drawLine(i, i, i + L, i)
        p.drawLine(w - i - L, i, w - i, i)    # top-right
        p.drawLine(w - i, i, w - i, i + L)
        p.drawLine(i, h - i - L, i, h - i)    # bottom-left
        p.drawLine(i, h - i, i + L, h - i)
        p.drawLine(w - i - L, h - i, w - i, h - i)  # bottom-right
        p.drawLine(w - i, h - i - L, w - i, h - i)

        # outer frame
        pen = QPen(QColor(BORDER))
        pen.setWidth(1)
        p.setPen(pen)
        p.drawRect(rect.adjusted(0, 0, -1, -1))
        p.end()


def bgr_to_qimage(img_bgr):
    if len(img_bgr.shape) == 2:  # grayscale (e.g. Canny edges)
        h, w = img_bgr.shape
        return QImage(img_bgr.data, w, h, w, QImage.Format_Grayscale8).copy()
    h, w, _ = img_bgr.shape
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AMT-Computer vision-App")
        self.resize(1240, 780)

        self.registry = ModelRegistry(BASE_DIR)
        self.image_bgr = None       # original uploaded image
        self.image_path = None
        self.showing_canny = False

        self._build_ui()

    # ------------------------------------------------------------------- UI

    def _build_ui(self):
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        root.addLayout(self._build_header())

        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self._build_sidebar())
        body.addLayout(self._build_center(), stretch=1)
        root.addLayout(body, stretch=1)

        root.addWidget(self._build_bottom_bar())
        self.setCentralWidget(central)

    def _build_header(self):
        lay = QVBoxLayout()
        lay.setSpacing(2)

        title = QLabel("AMT // COMPUTER VISION")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-size: 24px; font-weight: bold;"
            "letter-spacing: 6px;")
        lay.addWidget(title)

        sub = QLabel("NEURAL IMAGE CLASSIFICATION  //  CONTROL DECK v2.0")
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet(
            f"color: {TEXT_DIM}; font-size: 10px; letter-spacing: 4px;")
        lay.addWidget(sub)

        divider = QFrame()
        divider.setFixedHeight(2)
        divider.setStyleSheet(
            "background: qlineargradient(x1:0, y1:0, x2:1, y2:0,"
            f" stop:0 transparent, stop:0.25 {ACCENT_CYAN},"
            f" stop:0.75 {ACCENT_MAGENTA}, stop:1 transparent);"
            "border: none;")
        lay.addWidget(divider)
        return lay

    def _build_sidebar(self):
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(230)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        deck = QLabel("CONTROL DECK")
        deck.setObjectName("section")
        lay.addWidget(deck)

        self.upload_btn = QPushButton("▲  UPLOAD IMAGE")
        self.upload_btn.setStyleSheet(nav_button_style(ACCENT_CYAN))
        self.upload_btn.setCursor(Qt.PointingHandCursor)
        self.upload_btn.clicked.connect(self.on_upload)
        lay.addWidget(self.upload_btn)

        self.canny_btn = QPushButton("◈  CANNY")
        self.canny_btn.setStyleSheet(nav_button_style(ACCENT_PURPLE))
        self.canny_btn.setCursor(Qt.PointingHandCursor)
        self.canny_btn.clicked.connect(self.on_canny)
        lay.addWidget(self.canny_btn)

        self.predict_btn = QPushButton("◉  PREDICT")
        self.predict_btn.setStyleSheet(nav_button_style(ACCENT_GREEN))
        self.predict_btn.setCursor(Qt.PointingHandCursor)
        self.predict_btn.clicked.connect(self.on_predict)
        lay.addWidget(self.predict_btn)

        model_cap = QLabel("MODEL SELECT")
        model_cap.setObjectName("caption")
        lay.addWidget(model_cap)

        self.model_combo = QComboBox()
        for name in self.registry.model_names():
            suffix = "" if self.registry.is_available(name) else "  (no weights)"
            self.model_combo.addItem(name + suffix, userData=name)
        self.model_combo.addItem(ENSEMBLE_LABEL, userData="__ensemble__")
        lay.addWidget(self.model_combo)

        intel = QLabel("IMAGE INTEL")
        intel.setObjectName("section")
        lay.addWidget(intel)

        self.info_btn = QPushButton("▦  IMAGE INFO")
        self.info_btn.setStyleSheet(nav_button_style(ACCENT_AMBER))
        self.info_btn.setCursor(Qt.PointingHandCursor)
        self.info_btn.clicked.connect(self.on_image_info)
        lay.addWidget(self.info_btn)

        lay.addWidget(self._labeled_value("IMAGE-SHAPE", "shape_value"))
        lay.addWidget(self._labeled_value("DIMENSION", "dim_value"))
        lay.addStretch(1)

        status = QLabel("\u25cf  SYSTEM ONLINE")
        status.setStyleSheet(
            f"color: {ACCENT_GREEN}; font-size: 10px; font-weight: bold;"
            "letter-spacing: 2px;")
        lay.addWidget(status)
        return panel

    def _labeled_value(self, caption, attr):
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        cap = QLabel(caption)
        cap.setObjectName("caption")
        val = QLabel("--")
        val.setObjectName("value")
        setattr(self, attr, val)
        lay.addWidget(cap)
        lay.addWidget(val)
        return box

    def _build_center(self):
        lay = QVBoxLayout()
        lay.setSpacing(8)
        self.view = ImageView()
        lay.addWidget(self.view, stretch=1)
        lay.addWidget(self._build_result_panel())
        return lay

    def _build_result_panel(self):
        panel = QFrame()
        panel.setObjectName("panel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(14, 10, 14, 12)
        lay.setSpacing(4)

        cap = QLabel("PREDICTION READOUT")
        cap.setObjectName("caption")
        lay.addWidget(cap)

        row = QHBoxLayout()
        row.setSpacing(14)
        self.result_title = QLabel("NO PREDICTION YET")
        self.result_title.setStyleSheet(
            f"color: {TEXT_DIM}; font-size: 17px; font-weight: bold;"
            "letter-spacing: 1px;")
        self.conf_bar = QProgressBar()
        self.conf_bar.setRange(0, 100)
        self.conf_bar.setValue(0)
        self.conf_bar.setFixedWidth(220)
        self.conf_bar.setFormat("%p%")
        row.addWidget(self.result_title, stretch=1)
        row.addWidget(self.conf_bar)
        lay.addLayout(row)

        self.result_detail = QLabel("upload an image, pick a model, hit PREDICT")
        self.result_detail.setStyleSheet(
            f"color: {TEXT_DIM}; font-size: 11px; font-family: {MONO_STACK};")
        lay.addWidget(self.result_detail)
        return panel

    def _build_bottom_bar(self):
        bar = QFrame()
        bar.setObjectName("panel")
        bar.setFixedHeight(38)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(12, 0, 12, 0)
        cap = QLabel("FILEPATH //")
        cap.setStyleSheet(
            f"color: {ACCENT_CYAN}; font-weight: bold; font-size: 11px;"
            "letter-spacing: 2px;")
        self.path_value = QLabel("--")
        self.path_value.setStyleSheet(
            f"color: {TEXT_DIM}; font-family: {MONO_STACK}; font-size: 11px;")
        lay.addWidget(cap)
        lay.addWidget(self.path_value, stretch=1)
        return bar

    # --------------------------------------------------------------- helpers

    def _status(self, text, error=False):
        self.result_title.setText(text.upper())
        color = ERROR if error else TEXT_DIM
        self.result_title.setStyleSheet(
            f"color: {color}; font-size: 15px; font-weight: bold;"
            "letter-spacing: 1px;")
        if error:
            self.result_detail.setText("")
            self.conf_bar.setValue(0)

    def _refresh_view(self):
        if self.image_bgr is None:
            self.view.clear_image()
            return
        if self.showing_canny:
            gray = cv2.cvtColor(self.image_bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 100, 200)
            self.view.set_image(bgr_to_qimage(edges), mode="CANNY")
        else:
            self.view.set_image(bgr_to_qimage(self.image_bgr), mode="RGB")

    def _require_image(self):
        if self.image_bgr is None:
            self._status("Upload an image first.", error=True)
            return False
        return True

    # ---------------------------------------------------------------- slots

    def on_upload(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image File", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp);;All Files (*)")
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            self._status("Could not read that file as an image.", error=True)
            return
        self.image_bgr = img
        self.image_path = path
        self.showing_canny = False
        self.path_value.setText(path)
        self._refresh_view()
        self.on_image_info()
        self._status("Image loaded. Choose a model and press Predict.")

    def on_canny(self):
        if not self._require_image():
            return
        self.showing_canny = not self.showing_canny
        self._refresh_view()
        self._status("Canny edges" if self.showing_canny else "Original image")

    def on_image_info(self):
        if not self._require_image():
            return
        h, w = self.image_bgr.shape[:2]
        channels = self.image_bgr.shape[2] if len(self.image_bgr.shape) == 3 else 1
        self.shape_value.setText(f"{h} x {w} x {channels}")
        self.dim_value.setText(str(self.image_bgr.ndim))

    def on_predict(self):
        if not self._require_image():
            return
        self._status("Running prediction ...")
        QApplication.processEvents()

        choice = self.model_combo.currentData()
        try:
            if choice == "__ensemble__":
                probs, per_model = self.registry.predict_ensemble(self.image_bgr)
                used = ", ".join(per_model.keys())
                skipped = len(self.registry.model_names()) - len(per_model)
                note = f"Ensemble of {len(per_model)} models ({used})"
                if skipped:
                    note += f" - {skipped} skipped (no weights)"
                self._show_result(probs, note)
            else:
                probs = self.registry.predict(choice, self.image_bgr)
                self._show_result(probs, f"Model: {choice}")
        except TensorFlowNotInstalled as exc:
            self._status(str(exc), error=True)
        except ModelNotReady as exc:
            self._status(str(exc).splitlines()[0], error=True)
            self.result_detail.setText("\n".join(str(exc).splitlines()[1:]))
        except Exception as exc:  # keep the GUI alive on any model error
            self._status(f"Prediction error: {exc}", error=True)

    def _show_result(self, probs, source_line):
        top = self.registry.top_k(probs, k=3)
        name, conf = top[0]
        self.result_title.setStyleSheet(
            f"color: {ACCENT_GREEN}; font-size: 17px; font-weight: bold;"
            "letter-spacing: 1px;")
        self.result_title.setText(f"◉ {name.upper()}")
        self.conf_bar.setValue(int(round(conf * 100)))
        top3 = "   |   ".join(f"{n} {c * 100:.1f}%" for n, c in top)
        self.result_detail.setText(f"{source_line}    TOP-3:  {top3}")


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(APP_STYLE)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
