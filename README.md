# MLLab

This repo contains some Machine Learning projects 

## First project: infer heat diffusivity

[Heat-equation inverse problem](projects/heat_inverse/README.md): a small neural
network, a direct least-squares baseline, and short lecture/lab modules.

## Multi-project dashboard

Install the dashboard dependencies and start the server from the repository root.

```bash
python -m pip install -r projects/heat_inverse/requirements.txt
python -m projects.heat_inverse.dashboard
```

Open http://127.0.0.1:8765/ and choose an experiment. Heat starts with editable
defaults. Iris, diabetes and clustering use the same fixed settings as their
CLI examples. Switching projects resets the form and clears the previous result.
The server runs one experiment at a time.

[MNIST digit classification](projects/mnist/README.md) adds a linear baseline,
a neural network and per-epoch progress with an optional CPU PyTorch install.

[The registry](projects/dashboard_registry.py) supplies labels, input limits
and runners. GET /projects returns the public definitions. POST /run takes a
flat JSON object such as `{"project":"iris"}`. Heat accepts all six original
fields with or without `"project":"heat"`. Each runner returns a summary and
metrics, optionally a table and base64 PNG with alt text.

### Compare two runs

Run Heat once, change only the optimizer and press **go** again. In **Run
history**, A starts with the newest run. B lists earlier or later runs with
the same project and data settings. The table reports B minus A. Negative
RMSE differences favor B. Accuracy differences are percentage points.
**Load A settings** copies the inputs into the form without training.

Heat matches seed, sensor count, noise and training/test sizes. MNIST matches
seed and training size with a fixed validation set. The other projects use
their fixed seed of 42. Matching uses settings, not a hash of the observations.
Version differences are highlighted. Server time includes data loading,
training and result preparation, so a first download can distort timing.

The tab keeps the newest 50 successful runs across projects in session
storage. Reloading preserves them. If storage is unavailable, history lasts
until reload. **Export all runs** downloads JSON with settings, split keys,
timestamps, metrics, diagnostics, server time and versions. Plots, weights
and images are excluded. **Clear history** clears all projects in this tab.

For an optional browser smoke test, install Playwright and its Chromium
browser, then run `python -m unittest discover -s tests -p browser_history.py`.

### Deploy the dashboard

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/caus7248/MLLab/tree/main)

Approve the free web service in your Render account. When the deployment is live, open its public URL and select an experiment and press **go**.

## Showcase projects

Small, reproducible machine-learning projects that demonstrate common workflows.
The examples use datasets bundled with scikit-learn or generated in code, so no
external data downloads are needed.

| Project | Task | Example |
| --- | --- | --- |
| Iris classifier | Multiclass classification | Scales flower measurements and predicts species with logistic regression |
| Diabetes predictor | Regression | Predicts a quantitative disease-progression measure with linear regression |
| Blob clustering | Unsupervised learning | Groups generated points with K-means and measures silhouette score |

### Run an example

Requires Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
python -m projects.iris_classifier
python -m projects.diabetes_regression
python -m projects.blob_clustering
```

Each command prints a reproducible evaluation metric. For the full test suite, also install the dashboard dependencies above.

```bash
python -m unittest discover -s tests
```
