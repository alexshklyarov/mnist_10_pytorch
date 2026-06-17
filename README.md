# MNIST Digit Classification with PyTorch

A small learning project: a fully-connected neural network trained from scratch in PyTorch to classify handwritten digits (0–9) from the **MNIST** dataset.

The goal of this project is educational — to walk through the full pipeline by hand: loading data, normalizing it, defining a model, training with a manual loop, evaluating accuracy, and visualizing what the network learned.

## Results

- **Test accuracy: ~96.9%** (9,691 / 10,000 correct, 309 misclassified)
- Trained for 1000 epochs of full-batch gradient descent
- ~53k trainable parameters

## Model

A simple Multi-Layer Perceptron (MLP) built with `nn.Sequential`:

```
Linear(784 → 64) → ReLU
Linear(64  → 32) → ReLU
Linear(32  → 16) → ReLU
Linear(16  → 10)
```

- **Input:** each 28×28 image is flattened to a 784-dim vector and scaled to `[0, 1]`
- **Loss:** `CrossEntropyLoss` (applied directly to logits)
- **Optimizer:** Adam, learning rate `0.01`
- **Training:** full-batch, 1000 epochs

## Pipeline

1. **Load data** — download MNIST train (60,000) and test (10,000) sets via `torchvision.datasets`
2. **Preprocess** — reshape to `(N, 784)`, cast to `float32`, normalize to `[0, 1]`
3. **Define model** — the MLP described above
4. **Train** — manual loop: forward → loss → `backward()` → `optimizer.step()`
5. **Evaluate** — compute accuracy on the test set under `torch.no_grad()`
6. **Inspect** — find misclassified digits and visualize first-layer weights

## Visualizations

| Sample digit | Misclassified example | Learned first-layer weights |
|---|---|---|
| ![sample](images/sample_digit.png) | ![misclassified](images/misclassified.png) | ![weights](images/weight_templates.png) |

- **Sample digit** — a single training image, sanity-checking that the data loaded correctly.
- **Misclassified example** — one of the 309 test digits the network got wrong (e.g. a `5` predicted as `4`).
- **First-layer weights** — the 64 "templates" each neuron in the first hidden layer responds to, reshaped back to 28×28 and color-coded (`RdBu`).

## Getting Started

### Requirements

- Python 3.13
- `torch`, `torchvision`, `numpy`, `matplotlib`, `certifi`

### Setup

```bash
git clone https://github.com/alexshklyarov/mnist_10_pytorch.git
cd mnist_10_pytorch

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install torch torchvision numpy matplotlib certifi
```

### Run

Open the notebook and run the cells top to bottom:

```bash
jupyter notebook mnist.ipynb
```

The MNIST dataset is downloaded automatically into `./data/` on first run.

## Project Structure

```
.
├── mnist.ipynb     # main notebook: data, model, training, evaluation, visualization
├── images/         # generated plots (sample digit, weights, misclassified)
├── data/           # MNIST dataset (auto-downloaded, gitignored)
└── README.md
```

## License

This is a personal learning project, free to use for educational purposes.
