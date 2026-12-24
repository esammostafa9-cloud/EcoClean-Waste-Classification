# Security policy

## Reporting a vulnerability

Please do not open a public issue for a security problem. Open the repository's **Security** tab, choose **Report a vulnerability**, and describe what you found, how to reproduce it and what it affects.

## Scope

In scope: the notebook, `app.py`, the `ecoclean` package, the web demo in `site/`, the tools, the tests and the GitHub Actions workflows.

Out of scope: vulnerabilities in third-party packages or services themselves (report those to their maintainers), and wrong predictions, which are a model limitation.

## Supported versions

Only the latest release receives security fixes.

## How this project handles data and models

- The notebook needs no passwords, tokens or API keys. Never paste one into a cell, because saved outputs become public.
- The dataset download is checked against a known SHA-256 value, and zip entries that would extract outside the data folder are rejected.
- Models load with Keras `safe_mode=True`. Do not load `.keras` or `.h5` files from sources you do not trust: a model file can contain code.
- The app limits upload size, rejects oversized images and keeps error details in the server log.
- The web demo runs the model in the browser and does not upload photos. Its security policy limits which sites it can contact.
- In the Gradio app, uploaded photos are deleted from the server after about an hour. The app keeps no run history and sends no usage analytics.
