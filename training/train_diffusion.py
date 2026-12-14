"""Train tiny 2-D variance-preserving diffusion models on procedural curves.
Run python training/train_diffusion.py from the repository root (NumPy).
The network predicts v = cos(theta) * eps - sin(theta) * clean.
"""
from pathlib import Path
import json, base64
import numpy as np

shapes = ["spiral", "moons", "rings", "heart"]
freqs = [1, 2, 4, 8, 16, 32]
steps = 7500
batch = 384
dims = [32, 40, 40, 2]


def sample(shape, rng):
    u = rng.random(batch)
    sign = rng.choice([-1, 1], batch)
    t = 2 * np.pi * u
    if shape == "spiral":
        r = .12 + 1.99 * u
        x, y = r * np.cos(t + .35) * sign, r * np.sin(t + .35) * sign
    elif shape == "moons":
        x, y = (1.39 * np.cos(t / 2) - .69) * sign, (1.39 * np.sin(t / 2) - .35) * sign
    elif shape == "rings":
        r = 1.38 + .54 * sign
        x, y = r * np.cos(t), r * np.sin(t)
    elif shape == "heart":
        x = 1.95 * np.sin(t) ** 3
        y = .122 * (13 * np.cos(t) - 5 * np.cos(2*t) - 2 * np.cos(3*t) - np.cos(4*t) + 1.5)
    return np.stack([x, y], axis=1).astype(np.float32) + .038 * rng.standard_normal((batch, 2), dtype=np.float32)


def posterior_batch(shape, rng):
    # Approximate the conditional mean of v with evenly spaced samples along both branches.
    # Drawing angles closer to zero also supervises points just off each thin curve.
    class Quadrature:
        def random(self, n):
            return (np.arange(n)//2+.5)/(n//2)
        def choice(self, values, n):
            return np.tile(values, n//2)
        def standard_normal(self, size, dtype):
            return np.zeros(size, dtype=dtype)
    centers = sample(shape, Quadrature()).astype(np.float32)
    points = []
    for i in range(600):
        u = rng.random((batch, 1), dtype=np.float32)
        a = (np.pi / 2) * u * (.25 + .75*u)
        c, s = np.cos(a), np.sin(a)
        noise = rng.standard_normal((batch, 2), dtype=np.float32)
        x = c * sample(shape, rng) + s*noise
        # Include off-manifold points to stabilize early estimates.
        x[:70] += .105 * noise[:70]
        var = s*s + .038**2 * c*c
        d = -((x[:, :1] - c*centers[:,0])**2 + (x[:,1:] - c*centers[:,1])**2)/(2*var)
        d = np.exp(np.maximum(d-d.max(1,keepdims=True),-65))
        mean = (d @ centers) / d.sum(1,keepdims=True)
        v = s*(c*(1-.038**2)*x-mean)/var
        points.append(np.hstack([features(x, a, s, c), v]))
    return np.concatenate(points)


def features(x, theta, s, c):
    # Attenuate frequencies that are unreliable at high noise.
    f = [x, s, c, np.sin(4*theta), np.cos(4*theta), np.cos(8*theta), np.log(s + .025) / 2]
    for k in freqs:
        envelope = 1 / (1 + (k * s) ** 2)
        f.extend([np.sin(k*x) * envelope, np.cos(k*x) * envelope])
    return np.concatenate(f, axis=1)


def encode(arrays):
    return base64.b64encode(np.concatenate([p.ravel() for p in arrays]).astype("<f4")).decode("ascii")


def train(shape, seed):
    rng = np.random.default_rng(seed)
    params = []
    for a, b in zip(dims, dims[1:]):
        params.extend([rng.normal(0, (1.7 / a)**.5, (a, b)).astype(np.float32), np.zeros(b, np.float32)])
    w, b, w2, b2, w3, b3 = params
    m = [np.zeros_like(p) for p in params]
    var = [np.zeros_like(p) for p in params]
    avg = [p.copy() for p in params]
    checkpoints = [encode(avg)]
    pool = posterior_batch(shape, rng)
    for step in range(1, steps + 1):
        rows = pool[rng.integers(len(pool), size=batch)]
        f, target = rows[:, :32], rows[:, 32:]
        h = np.tanh(f @ w + b)
        g = np.tanh(h @ w2 + b2)
        d = (g @ w3 + b3 - target) / batch
        dg = (d @ w3.T) * (1 - g*g)
        dh = (dg @ w2.T) * (1 - h*h)
        grads = [f.T @ dh, dh.sum(0), h.T @ dg, dg.sum(0), g.T @ d, d.sum(0)]
        lr = .0035 * (.12 + .88 * .5 * (1 + np.cos(np.pi * step / steps)))
        for k, (p, grad) in enumerate(zip(params, grads)):
            m[k] = .9 * m[k] + .1 * grad
            var[k] = .999 * var[k] + .001 * grad * grad
            p -= lr * (m[k] / (1 - .9**step)) / (np.sqrt(var[k] / (1 - .999**step)) + 1e-8)
            avg[k] += (p - avg[k]) * max(.012, 1/step)
        if step in (350, steps):
            checkpoints.append(encode(avg))
            print(shape, step, flush=True)
    return checkpoints


if __name__ == "__main__":
    out = Path("dist/assets/diffusion")
    out.mkdir(exist_ok=True)
    for i, shape in enumerate(shapes):
        data = dict(dims=dims, freq=freqs, steps=[0, 350, steps], weights=train(shape, 2300+i))
        (out / (shape + ".json")).write_text(json.dumps(data, separators=(",", ":")) + "\n")

