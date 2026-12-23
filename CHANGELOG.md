# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions: [Semantic Versioning](https://semver.org/).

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

[2.0.1]: https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification/releases/tag/v2.0.1
[2.0.0]: https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification/releases/tag/v2.0.0
