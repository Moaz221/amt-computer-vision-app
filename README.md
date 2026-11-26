# AMT - Computer Vision App

A PyQt5 desktop application for image classification, built for the computer
vision module project, with a **gaming HUD interface**: a neon control-deck
sidebar, a targeting-style viewport with grid and corner brackets (they turn
magenta in Canny mode), and a prediction readout with a confidence bar.
It keeps every required feature (sidebar buttons, model combo box, image
info panel, image view, path bar) and adds an **ensemble mode** that
combines every stored model into one stronger prediction (the advanced
challenge).

![app screenshot](screenshots/app.png)

## Features

| Requirement | Where |
|---|---|
| Image upload | **Upload Image** button (JPG/PNG/BMP/WEBP) |
| Category prediction | **Predict** button, shows the predicted class |
| Prediction score | Confidence % next to the prediction + top-3 guesses |
| Model selection | Combo box: VGG-19, InceptionV3, AlexNet, Custom CNN |
| Advanced: ensemble | **Ensemble (all models)** entry in the same combo box |
| Creative touch | **Canny** edge-detection toggle, image shape/dimension panel |

## Setup

```bash
git clone https://github.com/Moaz221/amt-computer-vision-app.git
cd amt-computer-vision-app
pip install -r requirements.txt
python app.py
```

## Adding your trained models

Put your `.h5` weights in `models/` and register them in
`models_config.json` (file name, input size, preprocessing mode). Models
whose weights are missing show `(no weights)` in the combo box and are
skipped by the ensemble. Class labels live in `classes.txt`, one per line,
in the same order the models output them. See `models/README.md` for the
preprocessing modes.

Default classes (Intel Image Classification): buildings, forest, glacier,
mountain, sea, street.

## Training the default models (optional)

```bash
python training/train_models.py --data-dir /path/to/seg_train --epochs 10
```

Trains the Custom CNN, AlexNet, VGG-19 and InceptionV3 on the Intel Image
Classification dataset, saves the weights to `models/` and rewrites
`models_config.json` + `classes.txt` so the app picks them up directly.

## How the ensemble works

Each available model predicts a probability vector for the same image (with
its own input size and normalization). The app averages the vectors and
takes the argmax, which smooths out single-model mistakes and gives more
robust results than any individual model.

## Project structure

```
app.py                  PyQt5 GUI (entry point)
predictor.py            model loading, preprocessing, single + ensemble prediction
models_config.json      which models exist and how to feed them
classes.txt             class labels, one per line
models/                 your trained .h5 weights go here
training/train_models.py  optional training script for the default models
screenshots/            app screenshot
```
