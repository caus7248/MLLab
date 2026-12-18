"""Render training history and final validation predictions."""
from matplotlib.figure import Figure

from .experiment import run


def classify(progress=lambda row: None, **config):
    metrics, mistakes = run(progress=progress, **config)
    metrics["config"] = config
    history = metrics["history"]
    rows = [[row["epoch"], f"{row['train']['loss']:.4f}", f"{row['train']['accuracy']:.1%}",
             f"{row['validation']['loss']:.4f}", f"{row['validation']['accuracy']:.1%}"]
            for row in history]
    figure = Figure(figsize=(8, 9), layout="constrained")
    grid = figure.add_gridspec(3, 1, height_ratios=[2, 4, 1])
    curves = grid[0].subgridspec(1, 2)
    epochs = [row["epoch"] for row in history]
    for col, metric in enumerate(("loss", "accuracy")):
        axis = figure.add_subplot(curves[col])
        for split in ("train", "validation"):
            axis.plot(epochs, [row[split][metric] for row in history], "o-", label=split)
        axis.set(title=metric.capitalize(), xlabel="Epoch", xticks=epochs)
        axis.legend()

    matrix = figure.add_subplot(grid[1])
    counts = metrics["confusion_matrix"]
    matrix.imshow(counts, cmap="Blues")
    matrix.set(title="Validation counts", ylabel="True digit", xlabel="Predicted digit",
               xticks=range(10), yticks=range(10))
    threshold = max(map(max, counts)) / 2
    for i, row in enumerate(counts):
        for j, value in enumerate(row):
            if value:
                matrix.text(j, i, str(value), ha="center", va="center",
                            color="white" if value > threshold else "black")

    gallery = grid[2].subgridspec(1, 5)
    for i, (image, true, guess) in enumerate(mistakes):
        axis = figure.add_subplot(gallery[i])
        axis.imshow(image, cmap="gray")
        axis.set_title(f"{true} → {guess}")
        axis.axis("off")
    return {
        "metrics": metrics,
        "summary": f"Validation accuracy {rows[-1][-1]} · Loss {rows[-1][-2]}",
        "table": {"headers": ["Epoch", "Train loss", "Train accuracy",
                              "Validation loss", "Validation accuracy"], "rows": rows},
        "alt": "Learning curves, validation confusion matrix and errors labeled true → predicted",
    }, figure
