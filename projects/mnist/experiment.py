"""Small CPU classifier. Keep torch out of dashboard startup."""
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def dataset():
    import numpy as np

    path = Path(os.getenv("MNIST_CACHE", "~/.cache/mllab")).expanduser() / "mnist.npz"
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=30) as response:
            data = response.read(12_000_000)
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("MNIST checksum mismatch")
        temp = path.with_suffix(".tmp")
        temp.write_bytes(data)
        temp.replace(path)
    with np.load(path, allow_pickle=False) as archive:
        return archive["x_train"], archive["y_train"]


def run(seed=42, train_size=5000, epochs=1, batch_size=64, optimizer="adam",
        model="mlp", learning_rate=0.001, progress=lambda row: None):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    images, labels = dataset()
    # Reserve the last 1000 examples for validation across all seeds.
    def subset(indices):
        x = torch.from_numpy(images[indices]).float().div_(255)
        return x, torch.from_numpy(labels[indices]).long()

    train = subset(torch.randperm(len(labels) - 1000)[:train_size].numpy())
    validation = subset(slice(-1000, None))
    del images, labels
    layers = {
        "linear": lambda: nn.Sequential(nn.Flatten(), nn.Linear(784, 10)),
        "mlp": lambda: nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10)),
    }
    model = layers[model]()
    shuffle = torch.Generator().manual_seed(seed)

    if optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=learning_rate)
    elif optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    else:
        raise ValueError("Unknown optimizer.")
    criterion = nn.CrossEntropyLoss()

    def epoch(data, training):
        x, y = data
        model.train(training)
        order = torch.randperm(len(y), generator=shuffle) if training else torch.arange(len(y))
        total = correct = 0
        with torch.set_grad_enabled(training):
            for idx in order.split(batch_size):
                target = y[idx]
                logits = model(x[idx])
                loss = criterion(logits, target)
                if training:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                total += loss.item() * len(idx)
                correct += (logits.argmax(1) == target).sum().item()
        return {"loss": total / len(y), "accuracy": correct / len(y)}

    history = []
    for number in range(1, epochs + 1):
        row = {"epoch": number, "train": epoch(train, True),
               "validation": epoch(validation, False)}
        history.append(row)
        progress(row)
    with torch.no_grad():
        x, truth = validation
        predicted = model(x).argmax(1)
        counts = torch.bincount(10 * truth + predicted, minlength=100).reshape(10, 10)
        wrong = (truth != predicted).nonzero().flatten()[:5]
        mistakes = [(x[i].numpy(), int(truth[i]), int(predicted[i])) for i in wrong]
    metrics = {"history": history, "confusion_matrix": counts.tolist(),
               "validation_size": len(truth), "torch_version": str(torch.__version__)}
    return metrics, mistakes
