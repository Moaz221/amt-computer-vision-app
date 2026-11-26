# Models folder

Put your trained Keras weights (`.h5` or `.keras`) here.

The app reads `models_config.json` in the project root. For each model it
needs the file name, the input size it was trained on, and how to normalize
the pixels:

| `preprocess` | Meaning                                   | Typical models        |
|--------------|-------------------------------------------|-----------------------|
| `rescale`    | pixels / 255 -> [0, 1]                    | custom CNNs           |
| `caffe`      | BGR order, ImageNet mean subtracted       | VGG-16/19, AlexNet    |
| `tf`         | pixels / 127.5 - 1 -> [-1, 1]             | Inception, MobileNet  |

Every model must output one probability per class, in the same order as
`classes.txt`. You can also train all four default models on the Intel Image
Classification dataset with `training/train_models.py`.
