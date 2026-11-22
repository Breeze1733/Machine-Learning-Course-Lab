"""Train a single-hidden-layer MLP on MNIST using NumPy."""

import gzip
import os
import struct
from math import cos, pi
from pathlib import Path

# Small matrix multiplications spend less time coordinating BLAS threads.
if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
RAW_DATA = ROOT / "data" / "MNIST" / "raw"


def read_idx(name, expected_shape):
    raw_file = RAW_DATA / name
    compressed_file = raw_file.with_suffix(".gz")
    if raw_file.is_file():
        content = raw_file.read_bytes()
    elif compressed_file.is_file():
        with gzip.open(compressed_file, "rb") as stream:
            content = stream.read()
    else:
        raise FileNotFoundError(f"Place {name} or {name}.gz in {RAW_DATA}")

    dimensions = len(expected_shape)
    magic, *shape = struct.unpack_from(f">{dimensions + 1}I", content)
    header_size = 4 * (dimensions + 1)
    data = np.frombuffer(content, dtype=np.uint8, offset=header_size)
    if magic != 0x0800 + dimensions or tuple(shape) != expected_shape:
        raise ValueError(f"Unexpected MNIST header in {name}")
    return data.reshape(expected_shape)


def load_mnist(split, sample_count):
    images = read_idx(f"{split}-images-idx3-ubyte", (sample_count, 28, 28))
    labels = read_idx(f"{split}-labels-idx1-ubyte", (sample_count,))
    # Each column represents one image or its corresponding one-hot label.
    inputs = images.reshape(sample_count, 784).astype(np.float32).T / 255.0
    targets = np.eye(10, dtype=np.float32)[labels].T
    return inputs, targets


def initialize_parameters(rng, hidden_size):
    return {
        "W1": rng.standard_normal((hidden_size, 784), dtype=np.float32)
        * np.float32(np.sqrt(2 / 784)),
        "b1": np.zeros((hidden_size, 1), dtype=np.float32),
        "W2": rng.standard_normal((10, hidden_size), dtype=np.float32)
        * np.float32(np.sqrt(2 / hidden_size)),
        "b2": np.zeros((10, 1), dtype=np.float32),
    }


def relu(values):
    return np.maximum(values, 0)


def softmax(logits):
    # Subtract the maximum score of each sample before exponentiating.
    exponentials = np.exp(logits - logits.max(axis=0, keepdims=True))
    return exponentials / exponentials.sum(axis=0, keepdims=True)


def forward_propagation(inputs, parameters):
    z1 = parameters["W1"] @ inputs + parameters["b1"]
    a1 = relu(z1)
    z2 = parameters["W2"] @ a1 + parameters["b2"]
    return softmax(z2), (z1, a1)


def compute_loss(probabilities, targets):
    log_probabilities = np.log(np.maximum(probabilities, 1e-12))
    return -(targets * log_probabilities).sum(axis=0).mean()


def backward_propagation(inputs, targets, probabilities, cache, parameters):
    z1, a1 = cache
    # Softmax and cross-entropy give dL/dZ2 = (A2 - Y) / batch size.
    dz2 = (probabilities - targets) / inputs.shape[1]
    dz1 = (parameters["W2"].T @ dz2) * (z1 > 0)
    return {
        "W1": dz1 @ inputs.T,
        "b1": dz1.sum(axis=1, keepdims=True),
        "W2": dz2 @ a1.T,
        "b2": dz2.sum(axis=1, keepdims=True),
    }


def update_parameters(parameters, gradients, learning_rate):
    for name, value in parameters.items():
        value -= learning_rate * gradients[name]


def translate_batch(inputs, rng):
    # Sample a separate shift of up to two pixels per axis for each digit.
    # Padding with zeros keeps pixels from wrapping around the image.
    images = inputs.T.reshape(-1, 28, 28)
    padded = np.pad(images, ((0, 0), (2, 2), (2, 2)))
    offsets = rng.integers(0, 5, size=(2, len(images), 1, 1))
    coordinates = np.arange(28)
    shifted = padded[
        np.arange(len(images))[:, None, None],
        offsets[0] + coordinates[:, None],
        offsets[1] + coordinates,
    ]
    return shifted.reshape(-1, 784).T


def train(inputs, targets, parameters, rng, epochs, batch_size, learning_rate, min_learning_rate):
    sample_count = inputs.shape[1]
    batches = range(0, sample_count, batch_size)
    batches_per_point = (len(batches) + 4) // 5
    augmentation_rng = np.random.default_rng(43)
    loss_points = []
    for epoch in range(1, epochs + 1):
        # Cosine decay makes the final updates smaller.
        schedule_progress = (epoch - 1) / max(1, epochs - 1)
        decay = (1 + cos(pi * schedule_progress)) / 2
        epoch_lr = min_learning_rate + (learning_rate - min_learning_rate) * decay
        order = rng.permutation(sample_count)
        loss_sum = 0.0
        correct = 0
        logged_samples = 0
        logged_loss = 0.0
        for step, start in enumerate(batches, start=1):
            indices = order[start:start + batch_size]
            batch_inputs = translate_batch(inputs[:, indices], augmentation_rng)
            batch_targets = targets[:, indices]

            probabilities, cache = forward_propagation(batch_inputs, parameters)
            loss_sum += compute_loss(probabilities, batch_targets) * indices.size
            correct += np.count_nonzero(
                probabilities.argmax(axis=0) == batch_targets.argmax(axis=0)
            )
            gradients = backward_propagation(
                batch_inputs, batch_targets, probabilities, cache, parameters
            )
            update_parameters(parameters, gradients, epoch_lr)

            # Record the mean loss over each consecutive group of batches.
            if step % batches_per_point == 0 or step == len(batches):
                seen = start + indices.size
                progress = epoch - 1 + seen / sample_count
                mean_loss = (loss_sum - logged_loss) / (seen - logged_samples)
                loss_points.append((progress, mean_loss))
                logged_samples, logged_loss = seen, loss_sum

        print(f"Epoch {epoch:2d}/{epochs} | Loss {loss_sum / sample_count:.4f} | Accuracy {correct / sample_count:.2%}")
    return loss_points


def main():
    rng = np.random.default_rng(42)
    train_inputs, train_targets = load_mnist("train", 60_000)
    test_inputs, test_targets = load_mnist("t10k", 10_000)
    print(f"Train: images {train_inputs.shape}, labels {train_targets.shape}")
    print(f"Test:  images {test_inputs.shape}, labels {test_targets.shape}")

    parameters = initialize_parameters(rng, hidden_size=256)
    print(f"Trainable parameters: {sum(value.size for value in parameters.values()):,}")
    loss_points = train(
        train_inputs, train_targets, parameters, rng,
        epochs=80, batch_size=256, learning_rate=0.28, min_learning_rate=0.03,
    )
    probabilities, _ = forward_propagation(test_inputs, parameters)
    accuracy = np.mean(probabilities.argmax(axis=0) == test_targets.argmax(axis=0))
    print(f"MLP test accuracy: {accuracy:.2%}")

    output = ROOT / "outputs" / "mlp_loss.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    epoch_positions, mean_losses = zip(*loss_points)
    ax.plot(epoch_positions, mean_losses)
    ax.set(xlabel="Epoch", ylabel="Mean cross-entropy loss", title="MLP training loss")
    ax.grid(alpha=0.25)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Loss curve: {output}")


if __name__ == "__main__":
    main()
