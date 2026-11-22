"""Train a LeNet-style convolutional classifier on MNIST with PyTorch."""

from pathlib import Path

import matplotlib
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent


class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Spatial sizes after each convolution and pooling: 28 → 24 → 12 → 8 → 4.
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, images):
        # CrossEntropyLoss expects the raw class scores.
        return self.classifier(self.features(images))


def load_mnist(batch_size):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    data_dir = ROOT / "data"
    train_set = datasets.MNIST(data_dir, train=True, transform=transform, download=True)
    test_set = datasets.MNIST(data_dir, train=False, transform=transform, download=True)
    for name, dataset, size in [("Train", train_set, 60_000), ("Test", test_set, 10_000)]:
        image, _ = dataset[0]
        image_shape = (len(dataset), *image.shape)
        if image_shape != (size, 1, 28, 28) or dataset.targets.shape != (size,):
            raise ValueError(f"Unexpected MNIST shapes for the {name.lower()} set")
        print(f"{name}: images {image_shape}, labels {tuple(dataset.targets.shape)}")
    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True),
        DataLoader(test_set, batch_size=batch_size, shuffle=False),
    )


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    sample_count = len(loader.dataset)
    batches_per_point = (len(loader) + 4) // 5
    loss_points = []
    loss_sum = 0.0
    correct = 0
    seen = 0
    logged_samples = 0
    logged_loss = 0.0
    for step, (images, labels) in enumerate(loader, start=1):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        scores = model(images)
        loss = criterion(scores, labels)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * labels.size(0)
        correct += (scores.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)

        # Record the mean loss over each consecutive group of batches.
        if step % batches_per_point == 0 or step == len(loader):
            mean_loss = (loss_sum - logged_loss) / (seen - logged_samples)
            loss_points.append((seen / sample_count, mean_loss))
            logged_samples, logged_loss = seen, loss_sum

    return loss_sum / sample_count, correct / sample_count, loss_points


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    for images, labels in loader:
        predictions = model(images.to(device)).argmax(dim=1)
        correct += (predictions == labels.to(device)).sum().item()
    return correct / len(loader.dataset)


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"Device: {device}")

    train_loader, test_loader = load_mnist(batch_size=128)
    model = LeNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters()):,}")

    epochs = 10
    loss_points = []
    for epoch in range(1, epochs + 1):
        loss, accuracy, epoch_points = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        loss_points.extend((epoch - 1 + progress, mean_loss) for progress, mean_loss in epoch_points)
        print(f"Epoch {epoch:2d}/{epochs} | Loss {loss:.4f} | Accuracy {accuracy:.2%}")
    print(f"CNN test accuracy: {evaluate(model, test_loader, device):.2%}")

    output = ROOT / "outputs" / "cnn_loss.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    epoch_positions, mean_losses = zip(*loss_points)
    ax.plot(epoch_positions, mean_losses)
    ax.set(xlabel="Epoch", ylabel="Mean cross-entropy loss", title="CNN training loss")
    ax.grid(alpha=0.25)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Loss curve: {output}")


if __name__ == "__main__":
    main()
