# MNIST | What does a hidden layer buy us?

Compare a linear function of the 784 pixels with a network that first learns
64 ReLU features. Both produce ten logits. Cross-entropy rewards giving the
true digit a high probability. Accuracy counts only the winning digit.

## Start locally

From the repository root, use a virtual environment. The following CPU setup
was tested with Python 3.12 on Linux.

```bash
python -m pip install -r projects/heat_inverse/requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m projects.heat_inverse.dashboard
```

Open http://127.0.0.1:8765/ and choose **Classify MNIST digits**. Press **go**.
The first run downloads the [Keras MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz)
and checks its SHA-256. To work offline, place the same file as
`mnist.npz` in `~/.cache/mllab` or the directory specified by `MNIST_CACHE`.
Only the training arrays are loaded. Pixels are divided by 255. The last
1,000 training examples form a fixed validation set. The seed controls
sampling without replacement from the rest, initialization and batch order.
The official test set stays untouched.

## Mini-lab

1. Predict which model will win after one epoch. Run the default MLP with
   Adam, learning rate 0.001, 5,000 images, batches of 64 and seed 42.
2. Change only the model to Linear. Compare loss and accuracy. The training
   rows average predictions during updates. Validation evaluates the fixed
   weights at the end of each epoch.
3. Repeat both runs for three epochs. Inspect the largest off-diagonal
   counts. Rows give true digits and columns give predictions. The gallery
   shows up to five mistakes in validation order.
4. Try SGD with momentum 0.9. Set the learning rate to 0.05 manually.
   Record both settings since this changes two variables. Repeat with
   different seeds before drawing conclusions.

### Reference run

Validation accuracy on CPU with PyTorch 2.16.0+cpu and the settings above.

| Model | Optimizer | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---:|---:|---:|
| Linear | Adam | 88.1% | 90.4% | 92.4% |
| MLP | Adam | 89.2% | 91.6% | 93.4% |
| Linear | SGD | 91.2% | 91.6% | 91.7% |
| MLP | SGD | 88.8% | 92.8% | 92.2% |

Which individual digits account for the difference? Does another seed
reverse the ranking? These are validation results for a single seed.

## Runtime and checks

The default Render configuration keeps PyTorch optional. Without it the
dashboard disables MNIST and leaves the other experiments available.
Check memory, cold start and cache persistence before enabling hosted runs.
One training request occupies the server until completion. The dashboard
requests `application/x-ndjson` from POST /run to receive a progress record
per epoch followed by a result or error. Proxies may buffer records.
Ordinary JSON clients receive a single final response.

Run `python -m unittest discover -s tests -v` for offline checks.
The synthetic training test skips when PyTorch is absent.
