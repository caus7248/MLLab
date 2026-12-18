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
