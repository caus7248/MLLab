# MLLab

This repo contains some Machine Learning projects 

## First project: infer heat diffusivity

[Heat-equation inverse problem](projects/heat_inverse/README.md): a small neural
network, a direct least-squares baseline, and short lecture/lab modules.

### Deploy the dashboard

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/caus7248/MLLab/tree/main)

Approve the free web service in your Render account. When the deployment is live, open its public URL and press **go** to run the heat experiment.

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

Each command prints a reproducible evaluation metric. To run the tests:

```bash
python -m unittest discover -s tests
```
