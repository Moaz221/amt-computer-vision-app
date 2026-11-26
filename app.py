"""AMT - Computer Vision App.

PyQt5 desktop app for image classification, replicating the course design
mock: a sidebar with Upload Image / Canny / Predict buttons, a model combo
box (VGG-19, InceptionV3, AlexNet, ...), an Image_info panel, a large image
view and a bottom bar showing the image path.

Extra touches on top of the mock:
  * Ensemble option in the combo box (averages every available model).
  * Result strip with the predicted class, confidence and top-3 guesses.
  * Canny toggles between the edge map and the original image.

Run:  python app.py
"""

import os
import sys

import cv2
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QMainWindow, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from predictor import ModelRegistry, ModelNotReady, TensorFlowNotInstalled

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ENSEMBLE_LABEL = "Ensemble (all models)"

STYLE_RED_BUTTON = """
QPushButton { background-color: #C0504D; color: white; border: none;
              border-radius: 4px; font-size: 14px; padding: 8px; }
QPushButton:hover { background-color: #D05E5B; }
QPushButton:pressed { background-color: #9E453F; }
QPushButton:disabled { background-color: #B98E8D; }
"""

STYLE_COMBO = """
QComboBox { background-color: #C0504D; color: white; border: none;
            border-radius: 4px; font-size: 13px; padding: 8px; }
QComboBox QAbstractItemView { background: white; color: #333; }
"""

STYLE_GREEN_BUTTON = """
QPushButton { background-color: #6FA84F; color: white; border: none;
              border-radius: 4px; font-size: 14px; padding: 8px; }
QPushButton:hover { background-color: #7FBB5D; }
QPushButton:pressed { background-color: #5C8F41; }
"""

STYLE_VALUE = "background-color: #E9D2D2; color: #333; padding: 2px 6px;"


class ImageView(QLabel):
    """A QLabel that keeps the pixmap aspect ratio while resizing."""

    def __init__(self):
        super().__init__("Upload an image to begin")
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #CDF5F5; color: #557; font-size: 14px;")
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(400, 300)
        self._pixmap = None

    def set_image(self, qimage):
        self._pixmap = QPixmap.fromImage(qimage)
        self._rescale()

    def clear_image(self):
        self._pixmap = None
        self.setText("Upload an image to begin")

    def resizeEvent(self, event):  # noqa: N802 (Qt naming)
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self):
        if self._pixmap is not None:
            self.setPixmap(self._pixmap.scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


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
        self.resize(1024, 640)

        self.registry = ModelRegistry(BASE_DIR)
        self.image_bgr = None       # original uploaded image
        self.image_path = None
        self.showing_canny = False

        self._build_ui()

    # ------------------------------------------------------------------- UI

    def _build_ui(self):
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        title = QLabel("AMT-Computer vision-App")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 20px; font-weight: bold;")
        root.addWidget(title)

        body = QHBoxLayout()
        body.setSpacing(8)
        body.addWidget(self._build_sidebar())
        body.addLayout(self._build_center(), stretch=1)
        root.addLayout(body, stretch=1)

        root.addWidget(self._build_bottom_bar())
        self.setCentralWidget(central)

    def _build_sidebar(self):
        panel = QFrame()
        panel.setFixedWidth(200)
        panel.setStyleSheet("QFrame { background-color: #DADADA; border-radius: 6px; }")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        self.upload_btn = QPushButton("Upload Image")
        self.upload_btn.setStyleSheet(STYLE_RED_BUTTON)
        self.upload_btn.clicked.connect(self.on_upload)
        lay.addWidget(self.upload_btn)

        self.canny_btn = QPushButton("Canny")
        self.canny_btn.setStyleSheet(STYLE_RED_BUTTON)
        self.canny_btn.clicked.connect(self.on_canny)
        lay.addWidget(self.canny_btn)

        self.predict_btn = QPushButton("Predict")
        self.predict_btn.setStyleSheet(STYLE_RED_BUTTON)
        self.predict_btn.clicked.connect(self.on_predict)
        lay.addWidget(self.predict_btn)

        self.model_combo = QComboBox()
        self.model_combo.setStyleSheet(STYLE_COMBO)
        for name in self.registry.model_names():
            suffix = "" if self.registry.is_available(name) else "  (no weights)"
            self.model_combo.addItem(name + suffix, userData=name)
        self.model_combo.addItem(ENSEMBLE_LABEL, userData="__ensemble__")
        lay.addWidget(self.model_combo)

        self.info_btn = QPushButton("Image_info")
        self.info_btn.setStyleSheet(STYLE_GREEN_BUTTON)
        self.info_btn.clicked.connect(self.on_image_info)
        lay.addWidget(self.info_btn)

        lay.addWidget(self._labeled_value("Image-Shape", "shape_value"))
        lay.addWidget(self._labeled_value("Dimension", "dim_value"))
        lay.addStretch(1)
        return panel

    def _labeled_value(self, caption, attr):
        box = QFrame()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        cap = QLabel(caption)
        cap.setStyleSheet("font-size: 13px; font-weight: bold;")
        val = QLabel("-")
        val.setStyleSheet(STYLE_VALUE)
        setattr(self, attr, val)
        lay.addWidget(cap)
        lay.addWidget(val)
        return box

    def _build_center(self):
        lay = QVBoxLayout()
        lay.setSpacing(4)
        self.view = ImageView()
        lay.addWidget(self.view, stretch=1)

        self.result_title = QLabel("")
        self.result_title.setStyleSheet("font-size: 15px; font-weight: bold;")
        self.result_detail = QLabel("")
        self.result_detail.setStyleSheet("font-size: 12px; color: #444;")
        lay.addWidget(self.result_title)
        lay.addWidget(self.result_detail)
        return lay

    def _build_bottom_bar(self):
        bar = QFrame()
        bar.setStyleSheet("QFrame { background-color: #DADADA; border-radius: 4px; }")
        bar.setFixedHeight(36)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(10, 0, 10, 0)
        cap = QLabel("path")
        cap.setStyleSheet("font-weight: bold; font-size: 14px;")
        self.path_value = QLabel("-")
        self.path_value.setStyleSheet("color: #333;")
        lay.addWidget(cap)
        lay.addWidget(self.path_value, stretch=1)
        return bar

    # --------------------------------------------------------------- helpers

    def _status(self, text, error=False):
        self.result_title.setText(text)
        self.result_title.setStyleSheet(
            "font-size: 15px; font-weight: bold; color: %s;" % ("#B00020" if error else "#222"))
        if error:
            self.result_detail.setText("")

    def _refresh_view(self):
        if self.image_bgr is None:
            self.view.clear_image()
            return
        if self.showing_canny:
            gray = cv2.cvtColor(self.image_bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 100, 200)
            self.view.set_image(bgr_to_qimage(edges))
        else:
            self.view.set_image(bgr_to_qimage(self.image_bgr))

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
        self.result_title.setStyleSheet("font-size: 15px; font-weight: bold; color: #1B5E20;")
        self.result_title.setText(f"Prediction: {name}   ({conf * 100:.2f}%)")
        top3 = "   |   ".join(f"{n} {c * 100:.1f}%" for n, c in top)
        self.result_detail.setText(f"{source_line}    Top-3:  {top3}")


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
