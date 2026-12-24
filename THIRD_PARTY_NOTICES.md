# Third-party notices

The MIT license in [`LICENSE`](LICENSE) covers this repository's own code and text. It does not cover the third-party material below.

## Dataset: Waste Classification data

- **Author:** Sashaank Sekar
- **Source:** [*Waste Classification data*, Kaggle](https://www.kaggle.com/datasets/techsash/waste-classification-data)
- **License:** [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- **What you must do:** credit the author, link to the license, say if you changed anything, and share adapted versions of the images under the same license.
- **Changes made here:** the notebook removes duplicate images and resizes the rest in memory. No dataset images are stored in this repository.

The notebook downloads a 1,200-image archive. Judging by its content and file names, it is a subset of the dataset above.

The photos were collected from the web, so individual images may still belong to their original owners. Use them for education and research, not commercially.

## Pretrained weights: VGG16

- **Authors:** Karen Simonyan and Andrew Zisserman, Visual Geometry Group, University of Oxford
- **Source:** [Oxford VGG project](https://www.robots.ox.ac.uk/~vgg/research/very_deep/), ported to Keras
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- The weights were trained on ImageNet, which has its own [terms of access](https://image-net.org/download).

The trained EcoClean model is an adapted version: it contains VGG16's convolution weights, unchanged, and new final layers trained on the dataset above. The web demo stores the convolution weights at lower precision.

## Web demo

- **TensorFlow.js 4.22.0**, Google LLC, [Apache License 2.0](site/vendor/tfjs-LICENSE.txt). The only change is that the link to its source map was removed.
- **Geist** font, The Geist Project Authors, [SIL Open Font License 1.1](site/vendor/geist-LICENSE.txt).

## Demo recording

The sample photos shown in [`docs/media/demo.gif`](docs/media/demo.gif) belong to their respective owners. They are not covered by the MIT license.
