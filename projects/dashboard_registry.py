"""Explicit dashboard adapters. The browser receives only public field metadata."""
import base64
import io
import math
from importlib.util import find_spec

from . import blob_clustering, diabetes_regression, iris_classifier
from .heat_inverse import experiment


def encode_plot(figure):
    try:
        plot = io.BytesIO()
        figure.savefig(plot, format="png", dpi=115)
    finally:
        experiment.plt.close(figure)
    return base64.b64encode(plot.getvalue()).decode("ascii")


def recurrent_fd(**config):
    from .recurrent_fd import run
    result, figure = run(**config)
    result["plot"] = encode_plot(figure)
    return result


def mnist(**config):
    if find_spec("torch") is None:
        raise RuntimeError("Install the optional PyTorch dependency to run MNIST.")
    from .mnist.dashboard import classify
    result, figure = classify(**config)
    result["plot"] = encode_plot(figure)
    return result


def heat(**config):
    metrics, figure = experiment.run(**config)
    rows = [
        [name, *(format(scores[key]["rmse"], ".4g")
                 for key in ("mlp", "least_squares", "training_mean"))]
        for name, scores in metrics["scenarios"].items()
    ]
    return {
        "metrics": metrics,
        "summary": (f"{config['optimizer'].upper()} · Seed {config['seed']} · "
                    f"Validation RMSE {metrics['validation_rmse']:.4g}"),
        "table": {
            "headers": ["Scenario", "Network RMSE", "Least squares RMSE", "Mean RMSE"],
            "rows": rows,
        },
        "plot": encode_plot(figure),
        "alt": "Estimated versus true diffusivity for each test scenario",
    }


def scalar(runner, key, label, spec=".4f"):
    def evaluate():
        value = float(runner())
        return {"metrics": {key: value}, "summary": f"{label} {value:{spec}}"}
    return evaluate


def number(label, default, low, high, step=1):
    return dict(label=label, default=default, min=low, max=high, step=step)


PROJECTS = {
    "heat": {
        "title": "Infer heat diffusivity",
        "description": "Estimate α from three temperature snapshots. Compare the network "
                       "with a physics fit and the training mean. Lower RMSE is better.",
        "fields": {
            "optimizer": dict(label="Optimizer", default="lbfgs",
                              choices={"lbfgs": "L-BFGS", "adam": "Adam", "sgd": "SGD"}),
            "sensors": number("Interior sensors", 16, 1, 128),
            "train_size": number("Training trajectories", 1000, 20, 10000),
            "test_size": number("Test trajectories per scenario", 200, 1, 2000),
            "noise": number("Noise standard deviation", 0.01, 0, 1, "any"),
            "seed": number("Seed", 42, 0, 2**32 - 1),
        },
        "run": heat,
    },
    "recurrent_fd": {
        "title": "Recurrent finite differences · heat equation",
        "description": "Compare a fixed attention stencil with a gain fitted on modes 1–4. "
                       "Probe a higher mode on a periodic grid. Try r = 0.49, 0.50 and 0.51 "
                       "at Nyquist. A spectral radius above one predicts growth.",
        "fields": {
            "grid": dict(label="Grid points", default="64",
                         choices={str(n): str(n) for n in (32, 64, 128, 256)}),
            "ratio": number("Diffusion ratio r = κ Δt / Δx²", 0.5, 0, 0.75, "any"),
            "steps": number("Recurrent steps", 50, 1, 200),
            "mode": dict(label="Test mode", default="nyquist",
                         choices={"5": "5", "8": "8", "nyquist": "Nyquist (N/2)"}),
        },
        "run": recurrent_fd,
    },
    "mnist": {
        "title": "Classify MNIST digits",
        "description": "Compare a linear classifier with a hidden layer of 64 ReLU units. "
                       "The first run downloads 11 MB. Errors show true → predicted.",
        "fields": {
            "model": dict(label="Model", default="mlp",
                          choices={"linear": "Linear", "mlp": "MLP · 64 ReLU"}),
            "optimizer": dict(label="Optimizer", default="adam",
                              choices={"adam": "Adam", "sgd": "SGD · momentum 0.9"}),
            "learning_rate": number("Learning rate", 0.001, 0.000001, 0.1, "any"),
            "epochs": number("Epochs", 1, 1, 10),
            "batch_size": number("Batch size", 64, 32, 256),
            "train_size": number("Training images", 5000, 100, 10000),
            "seed": number("Seed", 42, 0, 2**32 - 1),
        },
        "progress": True,
        "unavailable": "" if find_spec("torch") else
                       "MNIST requires PyTorch on the server. See projects/mnist/README.md.",
        "run": mnist,
    },
    "iris": {
        "title": "Classify iris flowers",
        "description": "Use logistic regression to predict species. Accuracy is the "
                       "fraction of held-out flowers classified correctly.",
        "fields": {},
        "run": scalar(iris_classifier.run, "accuracy", "Test accuracy", ".1%"),
    },
    "diabetes": {
        "title": "Predict diabetes progression",
        "description": "Fit a linear regression. Test R² compares squared error with "
                       "predicting the test mean. A perfect fit scores 1.",
        "fields": {},
        "run": scalar(diabetes_regression.run, "r2", "Test R²"),
    },
    "blobs": {
        "title": "Cluster synthetic points",
        "description": "Group 300 points into three clusters with K-means. Silhouette "
                       "scores near 1 indicate well-separated groups.",
        "fields": {},
        "run": scalar(blob_clustering.run, "silhouette", "Silhouette score"),
    },
}


def catalog():
    return {key: {k: v for k, v in project.items() if k != "run"}
            for key, project in PROJECTS.items()}


def parse_request(payload):
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object.")
    params = payload.copy()
    project = params.pop("project", "heat")  # Original flat heat requests omit this.
    if not isinstance(project, str) or project not in PROJECTS:
        raise ValueError("Unknown project.")
    fields = PROJECTS[project]["fields"]
    if params.keys() != fields.keys():
        raise ValueError("Missing or unexpected parameter.")
    for key, field in fields.items():
        value = params[key]
        if "choices" in field:
            if not isinstance(value, str) or value not in field["choices"]:
                raise ValueError(f"Unknown {key}.")
        else:
            types = (int, float) if field["step"] == "any" else (int,)
            if (type(value) not in types or not field["min"] <= value <= field["max"]
                    or not math.isfinite(value)):
                raise ValueError(f"Invalid {field['label'].lower()}.")
    return PROJECTS[project], params
