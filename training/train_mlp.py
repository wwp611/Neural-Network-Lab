"""Rebuild the MNIST 784-16-16-10 demo with Python 3 + NumPy.

Run python training/train_mlp.py /path/to/mnist.npz from the repository root.
Dataset https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
Layer widths inspired by https://github.com/herrerpm/Neural-Network
All code and weights here are independently produced. The included examples
are unmodified MNIST images (LeCun, Cortes & Burges, CC BY-SA 3.0).
"""
import base64
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

source = Path(sys.argv[1])
if hashlib.sha256(source.read_bytes()).hexdigest() != "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1":
    raise ValueError("Expected the original Keras MNIST archive")
ds = np.load(source, allow_pickle=False)
images, labels = ds["x_train"], ds["y_train"]
x = images.reshape(-1, 784).astype(np.float32) / 255
y = np.eye(10, dtype=np.float32)[labels]
rng = np.random.default_rng(1701)
dims = [784, 16, 16, 10]
params = []
for a, b in zip(dims, dims[1:]):
    params += [rng.normal(0, (2/a)**.5, (a, b)).astype(np.float32), np.zeros(b, np.float32)]
w1, b1, w2, b2, w3, b3 = params

def forward(batch):
    h1 = np.maximum(batch @ w1 + b1, 0)
    h2 = np.maximum(h1 @ w2 + b2, 0)
    return h1, h2, h2 @ w3 + b3

m = [np.zeros_like(p) for p in params]
v = [np.zeros_like(p) for p in params]
step, epochs = 0, 24
for epoch in range(epochs):
    order = rng.permutation(len(x))
    rate = .003 if epoch < 14 else .001 if epoch < 21 else .00035
    for start in range(0, len(x), 128):
        ids = order[start:start + 128]
        batch = x[ids]
        h1, h2, z = forward(batch)
        exp = np.exp(z - z.max(axis=1, keepdims=True))
        dz = (exp / exp.sum(axis=1, keepdims=True) - y[ids]) / len(ids)
        dh2 = (dz @ w3.T) * (h2 > 0)
        dh1 = (dh2 @ w2.T) * (h1 > 0)
        grads = [batch.T @ dh1, dh1.sum(0), h1.T @ dh2, dh2.sum(0), h2.T @ dz, dz.sum(0)]
        step += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            if p.ndim > 1:
                g += .00005 * p
            m[i] = .9 * m[i] + .1 * g
            v[i] = .999 * v[i] + .001 * g * g
            p -= rate * (m[i] / (1 - .9**step)) / (np.sqrt(v[i] / (1 - .999**step)) + 1e-8)
    print("epoch", epoch + 1, flush=True)

test_x = ds["x_test"].reshape(-1, 784).astype(np.float32) / 255
test_y = ds["y_test"]
logits = forward(test_x)[-1]
correct = int(np.count_nonzero(logits.argmax(1) == test_y))
print(correct, "/", len(test_x), "first 10", logits.argmax(1)[:10])

# Show high-response training examples without using the test set for training or selection.
examples = []
for h in forward(x)[:2]:
    layer = []
    for unit in h.T:
        top = np.argsort(-unit)[:3]
        layer.append([{"digit": int(labels[i]), "pixels": base64.b64encode(images[i]).decode("ascii")}
                      for i in top if unit[i] > 0])
    examples.append(layer)
    print("active units", (h.max(0) > 0).sum(), "mean on", (h > 0).sum(1).mean())

def encode(p):
    return base64.b64encode(p.astype("<f4")).decode("ascii")

model = dict(dims=dims, epochs=epochs, correct=correct, tested=len(test_x), examples=examples,
             params=[encode(p) for p in params])
Path("dist/assets/mlp-data.js").write_text("const mlpData = " + json.dumps(model, separators=(",", ":")) + ";\n")
