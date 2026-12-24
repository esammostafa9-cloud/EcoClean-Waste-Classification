# Third-party notices

The MIT license in [`LICENSE`](LICENSE) covers this repository's own code and text. It does not cover the third-party material below.

## Dataset: Waste Classification data

- **Author:** Sashaank Sekar
- **Source:** [*Waste Classification data*, Kaggle](https://www.kaggle.com/datasets/techsash/waste-classification-data)
- **License:** [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- **What you must do:** credit the author, link to the license, say if you changed anything, and share adapted versions of the images under the same license.
- **Changes made here:** the notebook removes duplicate images and resizes the rest in memory. No dataset images are stored in this repository.

The notebook downloads a 1,200-image subset from a public course server. Every photo in it is identical to a file in the Kaggle dataset above (compared by checksum in December 2026).

The photos were collected from the web, so individual images may still belong to their original owners. Use them for education and research, not commercially.

## Pretrained weights: VGG16

- **Authors:** Karen Simonyan and Andrew Zisserman, Visual Geometry Group, University of Oxford
- **Source:** [Oxford VGG project](https://www.robots.ox.ac.uk/~vgg/research/very_deep/), ported to Keras
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- The weights were trained on ImageNet, which is offered for [non-commercial research and education](https://huggingface.co/datasets/ILSVRC/imagenet-1k). This project does not use or include ImageNet images.

The trained EcoClean model is an adapted version: it contains VGG16's convolution weights, unchanged, and new final layers trained on the dataset above. The web demo stores the convolution weights at lower precision.

## Web demo

- **TensorFlow.js 4.22.0**, Google LLC, [Apache License 2.0](site/vendor/tfjs-LICENSE.txt). The only change is that the link to its source map was removed.
- **Geist** font, The Geist Project Authors, [SIL Open Font License 1.1](site/vendor/geist-LICENSE.txt).

## Demo recording

The photos in [`docs/media/demo.gif`](docs/media/demo.gif) are in the public domain ([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)) and are not part of the dataset:

- [*Empty Plastic Bottle*](https://commons.wikimedia.org/wiki/File:Empty_Plastic_Bottle.jpg) by Echendu Tracy
- [*Banana Peel*](https://www.flickr.com/photos/35034347371@N01/119570504) by roland
