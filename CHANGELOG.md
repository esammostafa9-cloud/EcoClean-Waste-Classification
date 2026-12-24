# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions: [Semantic Versioning](https://semver.org/).

## [2.2.0] - 2026-12-25

### Added
- Trained v2 model, attached to the release as `model.keras`. It gets 93.9% of the 198 test images right (95% CI 90.4–97.0%), up from 85.4% for v1.
- Web demo in `site/`: a home page and a page that runs the model in the browser. Photos are not uploaded.
- `tools/export_web_model.py`, which converts the model for the web demo, and `tools/build_hf_space.py`, which prepares it for Hugging Face.
- v2 metrics, confusion matrix and training curves.

### Changed
- New demo recording of the web demo, with public domain photos.

## [2.1.0] - 2026-12-24

### Added
- `ecoclean` package, so the model can be used from Python without the web app.
- Tests that the notebook's exported model works in the app and that the published results match the notebook.
- Code of conduct.

### Changed
- Python 3.12 is now required, with TensorFlow 2.22, Keras 3.16, NumPy 2.5, pandas 3.1 and scikit-learn 1.10.
- `requirements.txt` holds only what the app needs. The notebook, test and lint packages are in `requirements-dev.txt`.
- Charts moved from `reports/figures/` to `results/figures/`.
- The app deletes uploaded photos after about an hour, keeps no run history and no longer sends Gradio usage analytics.
- The scanners used in the security workflow are pinned to exact versions.

### Fixed
- The app kept showing the old prediction after the photo changed. It is now cleared.
- The training chart drew the start of fine-tuning at the wrong epoch.
- The notebook understated how many weights a `Flatten` head would need: about 6.4M, not 4.5M.

## [2.0.1] - 2026-12-23

### Added
- Demo recording of the v1 app in the README.

### Changed
- New social preview image.

## [2.0.0] - 2026-12-23

First release of the v2 pipeline. It does not include trained weights: run the notebook to create them.

### Added
- New training notebook: verified download, duplicate and leakage removal, two-phase VGG16 training, test metrics with 95% confidence intervals, and model export.
- Gradio app for the exported model.
- Tests, continuous integration and security scans.
- License notices for the dataset and the VGG16 weights.

### Changed
- v1 results are now reported on the full test set with duplicates removed: 85.4% accuracy on 198 images.

### Removed
- The v1 notebook.

[2.1.0]: https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification/releases/tag/v2.1.0
[2.0.1]: https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification/releases/tag/v2.0.1
[2.0.0]: https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification/releases/tag/v2.0.0
