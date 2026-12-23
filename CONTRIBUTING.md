# Contributing to EcoClean

Thanks for helping. Small, focused pull requests are the easiest to review.

## Set up

Requires Python 3.12.

```bash
git clone https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification.git
cd EcoClean-Waste-Classification
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Before you open a pull request

```bash
ruff check . && ruff format --check .
pytest -m "not slow"
```

If you changed the notebook, also run `pytest -m slow`. It downloads the dataset and runs every cell with a single training step per phase.

1. Open an issue first for anything bigger than a small fix.
2. Make one change per pull request, and say what changed and how you tested it.
3. Clear the notebook's outputs before committing. The tests check this.
4. Do not commit dataset images, model files, or any key or token.

## Where to start

Please follow the [code of conduct](.github/CODE_OF_CONDUCT.md).

Issues labelled [`good first issue`](https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification/labels/good%20first%20issue) are small and scoped. Questions go to [Discussions](https://github.com/esammostafa9-cloud/EcoClean-Waste-Classification/discussions).
