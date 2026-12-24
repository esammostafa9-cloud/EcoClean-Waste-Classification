<div align="center">

# EcoClean: Waste Classification with VGG16

Classifies photos of waste as **organic** or **recyclable** using transfer learning.

[![CI](https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification/actions/workflows/ci.yml/badge.svg)](https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification/actions/workflows/ci.yml) [![Security](https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification/actions/workflows/security.yml/badge.svg)](https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification/actions/workflows/security.yml) ![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![TensorFlow 2.22](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?logo=tensorflow&logoColor=white) [![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[![Try the demo on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Try%20the%20demo-FFD21E?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/esamali99/EcoClean-Demo) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/esammostafa9-cloud/EcoClean-Waste-Classification/blob/main/notebooks/waste_classification_vgg16.ipynb)

[Try the model](#try-the-model) · [How it works](#how-it-works) · [Results](#results) · [Getting started](#getting-started) · [Project layout](#project-layout) · [Limitations](#limitations)

<img src="docs/media/demo.gif" width="800" alt="EcoClean web demo: a photo of a crushed plastic bottle is classified as recyclable, then a photo of a banana peel as organic, with a score for each class">

The model runs in your browser, so your photos are not uploaded. **[Try the web demo](https://huggingface.co/spaces/esamali99/EcoClean-Demo)**

</div>

EcoClean is a demo and learning project that covers the full path from raw images to a small web app. It checks the data, removes duplicates, trains in two phases, evaluates with confidence intervals and exports a model the app can load.

## Try the model

**[Open the demo on Hugging Face](https://huggingface.co/spaces/esamali99/EcoClean-Demo)**, press **Try the demo** and choose a photo.

- One item on a plain background works best.
- You get a score for each class. Below 70% confidence, the demo says it is not sure.
- The first visit downloads the model (30 MB). There is nothing to install.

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

Both models were scored on the same 198 test images, after duplicates were removed.

<div align="center">

| | v1 | v2 (current) |
|:---:|:---:|:---:|
| **Accuracy** | 85.4% (95% CI 80.3–90.4%) | **93.9%** (95% CI 90.4–97.0%) |
| **Macro F1** | 0.853 | **0.939** |
| **ROC-AUC** | 0.928 | **0.986** |
| **Input** | 150 × 150, pixels / 255 | 224 × 224, VGG16 preprocessing in the model |
| **Head** | Flatten, dense, dropout | Global average pooling, dropout, batch norm |
| **Duplicate check** | No | Yes |

</div>

v2 classified 94 of the 99 organic and 92 of the 99 recyclable test images correctly. Fine-tuning `block5` did not lower the validation loss, so the notebook kept the model from phase 1. The full scores are in [`results/test_metrics.json`](results/test_metrics.json) and the charts in [`results/figures/`](results/figures).

<details>
<summary><b>Training curves</b></summary>

<br>

**v2**

<img src="results/figures/training_curves.png" width="760" alt="v2 accuracy and loss curves. Validation loss is lowest at epoch 7, before fine-tuning starts.">

**v1**

<img src="results/figures/v1_training_history.png" width="760" alt="v1 accuracy and loss curves for the frozen and fine-tuning phases">

</details>

## Getting started

### Run the app

Requires Python 3.12, ideally in a [virtual environment](https://docs.python.org/3/library/venv.html).

```bash
git clone https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification.git && cd EcoClean-Waste-Classification && pip install -r requirements.txt
```

Download the trained model (60 MB) and start the app at <http://127.0.0.1:7860>:

```bash
curl -L -o model.keras https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification/releases/latest/download/model.keras
python app.py
```

### Run the web demo locally

The demo in [`site/`](site) uses TensorFlow.js. With `model.keras` in place, convert it and open <http://127.0.0.1:8000>:

```bash
python tools/export_web_model.py model.keras --metrics results/test_metrics.json
python -m http.server --bind 127.0.0.1 --directory site
```

To host your own copy, run `python tools/build_hf_space.py` and upload everything in `outputs/huggingface-space/` to a new **Static** Space on Hugging Face.

### Use the model from Python

With `model.keras` in place, run this from the project folder:

```python
from PIL import Image
from ecoclean.classifier import classify

print(classify(Image.open("photo.jpg")))  # probability of "organic" and "recyclable"
```

### Train it yourself in Google Colab

Open the [notebook in Colab](https://colab.research.google.com/github/esammostafa9-cloud/EcoClean-Waste-Classification/blob/main/notebooks/waste_classification_vgg16.ipynb), choose **Runtime → Change runtime type → T4 GPU**, then **Run all**. It needs no API keys, and the results download as `ecoclean_results.zip`.

## Project layout

```text
├── app.py                     Gradio web app
├── ecoclean/
│   ├── classifier.py          Loads the model and classifies an image
│   └── class_names.json       Class order used by the model
├── notebooks/
│   └── waste_classification_vgg16.ipynb   Data checks, training, evaluation, export
├── site/                      Web demo that runs the model in the browser
├── tools/                     Convert the model for the web, and build the Hugging Face demo
├── results/                   Metrics, removed duplicates and charts
├── tests/                     App, notebook and web demo tests
├── docs/media/                Demo recording and screenshots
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

Bug reports and small pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md). Please report security problems [privately](.github/SECURITY.md).

## License and credits

- **Code:** [MIT](LICENSE)
- **Dataset:** [*Waste Classification data*](https://www.kaggle.com/datasets/techsash/waste-classification-data) by Sashaank Sekar, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). No dataset images are stored here.
- **Web demo:** TensorFlow.js ([Apache 2.0](site/vendor/tfjs-LICENSE.txt)) and the Geist font ([OFL 1.1](site/vendor/geist-LICENSE.txt))
- **VGG16 weights:** Visual Geometry Group, University of Oxford, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Details and conditions are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
