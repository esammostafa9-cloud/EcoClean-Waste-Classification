<div align="center">

# EcoClean: Waste Classification with VGG16

Classifies photos of waste as **organic** or **recyclable** using transfer learning.

[![CI](https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification/actions/workflows/ci.yml/badge.svg)](https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification/actions/workflows/ci.yml) [![Security](https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification/actions/workflows/security.yml/badge.svg)](https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification/actions/workflows/security.yml) ![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![TensorFlow 2.22](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?logo=tensorflow&logoColor=white) [![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/esammostafa9-cloud/EcoClean-Waste-Classification/blob/main/notebooks/waste_classification_vgg16.ipynb)

[How it works](#how-it-works) · [Results](#results) · [Getting started](#getting-started) · [Project layout](#project-layout)

<img src="docs/media/demo.gif" width="760" alt="EcoClean web app classifying a photo of a crushed plastic bottle and then a photo of a banana, with a confidence score for each class">

<sub>Demo of the first version of the app (v1).</sub>

</div>

EcoClean covers the full path from raw images to a small web app: it checks the data, removes duplicates, trains in two phases, evaluates with confidence intervals and exports a model the app can load.

## How it works

```mermaid
flowchart LR
    A[Download and<br>verify checksum] --> B[Remove duplicates<br>and leaked test images]
    B --> C[Train / validation /<br>test split]
    C --> D[Phase 1<br>train the head]
    D --> E[Phase 2<br>fine-tune block5]
    E --> F[Score the test set once<br>with 95% intervals]
    F --> G[Export model<br>for the app]
```

- **Leakage check.** Perceptual hashing found five duplicate images in the dataset. Two were test images that also appeared in the training folder, which can inflate the score. All five are listed in [`results/removed_duplicates.csv`](results/removed_duplicates.csv).
- **Preprocessing inside the model.** VGG16 preprocessing and augmentation are layers of the saved model, so training and the app can't drift apart.
- **Honest evaluation.** The model is chosen on validation loss. The test set is used once, and accuracy and macro F1 come with 95% bootstrap confidence intervals.
- **Safe by default.** The dataset is checksum-verified, zip paths are checked, and models load in Keras `safe_mode`.

<p align="center">
  <img src="results/figures/class_distribution.png" width="560" alt="Bar chart of images per class after duplicate removal: about 400 per class for training, 100 for validation and 99 for testing">
</p>

## Results

> [!NOTE]
> These are the results of the first model (**v1**). The current notebook (**v2**) has not had a full training run yet, so it has no published results.

| v1 on 198 test images, duplicates removed | Result |
|---|:---:|
| Accuracy | **85.4%** (95% CI 80.3–90.4%) |
| Macro F1 | 0.853 |
| ROC-AUC | 0.928 |

| | v1 | v2 (current notebook) |
|---|---|---|
| Input | 150 × 150, pixels / 255 | 224 × 224, VGG16 preprocessing in the model |
| Head | Flatten, dense, dropout | Global average pooling, dropout, batch norm |
| Duplicate check | No | Yes |

<details>
<summary><b>v1 training history</b></summary>

<br>

<img src="results/figures/v1_training_history.png" width="760" alt="v1 accuracy and loss curves for the frozen and fine-tuning phases">

</details>

## Getting started

### Train in Google Colab

Open the [notebook in Colab](https://colab.research.google.com/github/esammostafa9-cloud/EcoClean-Waste-Classification/blob/main/notebooks/waste_classification_vgg16.ipynb), choose **Runtime → Change runtime type → T4 GPU**, then **Run all**. It needs no API keys, and the results download as `ecoclean_results.zip`.

### Run the app

Requires Python 3.12, ideally in a [virtual environment](https://docs.python.org/3/library/venv.html).

```bash
git clone https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification.git && cd EcoClean-Waste-Classification && pip install -r requirements.txt
```

Trained weights are not included. Copy `model.keras` from your Colab results next to `app.py`, then start the app at <http://127.0.0.1:7860>:

```bash
python app.py
```

### Use the model from Python

With `model.keras` in place, run this from the project folder:

```python
from PIL import Image
from ecoclean.classifier import classify

print(classify(Image.open("photo.jpg")))  # probability of "organic" and "recyclable"
```

## Project layout

```text
├── app.py                     Gradio web app
├── ecoclean/
│   ├── classifier.py          Loads the model and classifies an image
│   └── class_names.json       Class order used by the model
├── notebooks/
│   └── waste_classification_vgg16.ipynb   Data checks, training, evaluation, export
├── results/                   v1 metrics, removed duplicates and charts
├── tests/                     App, classifier and notebook tests
├── docs/media/                Demo recording and social preview
├── requirements.txt           Packages for the app
├── requirements-dev.txt       Adds packages for the notebook, tests and linting
└── .github/                   CI, security scans, issue templates
```

## Limitations

- **Two classes only.** Hazardous, electronic and mixed waste are out of scope.
- **Small, clean dataset.** It has about 1,000 images, mostly product photos on plain backgrounds. Expect lower accuracy on cluttered real-world photos.
- **Noisy labels.** Some images are labelled incorrectly in the source dataset.

This is an educational project, not a guide to local recycling rules.

## Contributing

Bug reports and small pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and the [good first issues](https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification/labels/good%20first%20issue). Please report security problems [privately](.github/SECURITY.md).

## License and credits

- **Code:** [MIT](LICENSE)
- **Dataset:** [*Waste Classification data*](https://www.kaggle.com/datasets/techsash/waste-classification-data) by Sashaank Sekar, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). No dataset images are stored here.
- **VGG16 weights:** Visual Geometry Group, University of Oxford, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Details and conditions are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
