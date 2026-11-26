"""Model loading, preprocessing and prediction (single model and ensemble).

TensorFlow is imported lazily inside this module so the GUI still launches
(and Canny / image info still work) on machines without TensorFlow installed.
"""

import json
import os

import cv2
import numpy as np


class TensorFlowNotInstalled(Exception):
    """Raised when a prediction is requested but TensorFlow is missing."""


class ModelNotReady(Exception):
    """Raised when the weights file for a model is missing or fails to load."""


class ModelRegistry:
    """Reads models_config.json, loads Keras models on demand, runs predictions."""

    def __init__(self, base_dir):
        self.base_dir = base_dir
        config_path = os.path.join(base_dir, "models_config.json")
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        self.models_cfg = config["models"]

        classes_path = os.path.join(base_dir, config.get("classes_file", "classes.txt"))
        with open(classes_path, "r", encoding="utf-8") as f:
            self.classes = [line.strip() for line in f if line.strip()]

        self._tf = None
        self._loaded = {}  # model name -> keras model

    # ------------------------------------------------------------------ util

    def model_names(self):
        return [m["name"] for m in self.models_cfg]

    def _cfg(self, name):
        for m in self.models_cfg:
            if m["name"] == name:
                return m
        raise KeyError(f"Unknown model: {name}")

    def weights_path(self, name):
        return os.path.join(self.base_dir, "models", self._cfg(name)["file"])

    def is_available(self, name):
        """True when the weights file exists on disk."""
        return os.path.isfile(self.weights_path(name))

    def _import_tf(self):
        if self._tf is None:
            try:
                import tensorflow as tf  # noqa: N813
            except ImportError as exc:
                raise TensorFlowNotInstalled(
                    "TensorFlow is not installed. Run: pip install tensorflow"
                ) from exc
            self._tf = tf
        return self._tf

    def _get_model(self, name):
        if name not in self._loaded:
            path = self.weights_path(name)
            if not os.path.isfile(path):
                raise ModelNotReady(
                    f"Weights file not found: models/{self._cfg(name)['file']}\n"
                    "Put your trained .h5 file in the models/ folder."
                )
            tf = self._import_tf()
            try:
                self._loaded[name] = tf.keras.models.load_model(path)
            except Exception as exc:  # corrupt / incompatible file
                raise ModelNotReady(f"Failed to load {path}: {exc}") from exc
        return self._loaded[name]

    # ---------------------------------------------------------- preprocessing

    @staticmethod
    def preprocess(img_bgr, cfg):
        """Resize + normalize one BGR image for the given model config."""
        w, h = cfg["input_size"]
        img = cv2.resize(img_bgr, (w, h))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype("float32")

        mode = cfg.get("preprocess", "rescale")
        if mode == "rescale":          # plain [0, 1]
            img = img / 255.0
        elif mode == "caffe":          # VGG / AlexNet style: BGR - ImageNet mean
            img = img[:, :, ::-1]      # RGB -> BGR
            img -= np.array([103.939, 116.779, 123.68], dtype="float32")
        elif mode == "tf":             # Inception style: [-1, 1]
            img = img / 127.5 - 1.0
        else:
            raise ValueError(f"Unknown preprocess mode: {mode}")

        return np.expand_dims(img, axis=0)

    # ------------------------------------------------------------- prediction

    def predict(self, name, img_bgr):
        """Return the probability vector of one model for one BGR image."""
        cfg = self._cfg(name)
        model = self._get_model(name)
        preds = model.predict(self.preprocess(img_bgr, cfg), verbose=0)
        return np.asarray(preds[0], dtype="float64")

    def predict_ensemble(self, img_bgr, names=None):
        """Average the probability vectors of every available model.

        Returns (averaged_probs, per_model_probs) where per_model_probs maps
        model name -> probability vector (only models that loaded).
        """
        names = names or self.model_names()
        per_model = {}
        errors = {}
        for name in names:
            try:
                per_model[name] = self.predict(name, img_bgr)
            except (ModelNotReady, TensorFlowNotInstalled) as exc:
                errors[name] = str(exc)
        if not per_model:
            first = next(iter(errors.values()), "no models configured")
            raise ModelNotReady("No model could run.\n" + first)
        averaged = np.mean(np.stack(list(per_model.values())), axis=0)
        return averaged, per_model

    # ------------------------------------------------------------------ misc

    def class_name(self, index):
        if 0 <= index < len(self.classes):
            return self.classes[index]
        return str(index)

    def top_k(self, probs, k=3):
        order = np.argsort(probs)[::-1][:k]
        return [(self.class_name(int(i)), float(probs[i])) for i in order]
