import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, auc, confusion_matrix, roc_curve
from torchvision import datasets

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("figures", exist_ok=True)

EPOCHS = 10
BATCH_SIZE = 64
LR = 1e-3


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def train(model, x, y, loss_fn, epochs=EPOCHS):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(x))
        for i in range(0, len(x), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            xb, yb = x[idx].to(device), y[idx].to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"  epoch {ep + 1}/{epochs}  loss={loss.item():.4f}")


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(x[i:i + 1000].to(device)).cpu() for i in range(0, len(x), 1000)])


def fashion_mnist():
    train_set = datasets.FashionMNIST("data/fashion", train=True, download=True)
    test_set = datasets.FashionMNIST("data/fashion", train=False, download=True)
    x_train = train_set.data.float().unsqueeze(1) / 255.0   # (60000, 1, 28, 28)
    y_train = train_set.targets
    x_test = test_set.data.float().unsqueeze(1) / 255.0
    y_test = test_set.targets
    class_names = train_set.classes

    shallow = nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 512), nn.ReLU(),
        nn.Linear(512, 10),
    )

    deep = nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 10),
    )
    cnn = nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), # 32x14x14
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), # 64x7x7
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 120), nn.ReLU(),
        nn.Linear(120, 10),
    )

    models = {"Model 1: Shallow FC": shallow, "Model 2: Deep FC": deep, "Model 3: CNN": cnn}
    results = []
    for name, model in models.items():
        print(f"\nTraining {name} (params = {count_params(model):,})")
        train(model, x_train, y_train, nn.CrossEntropyLoss())
        train_acc = (predict(model, x_train).argmax(1) == y_train).float().mean().item()
        test_acc = (predict(model, x_test).argmax(1) == y_test).float().mean().item()
        results.append((name, count_params(model), train_acc, test_acc))

    print("\n{:<22}{:>12}{:>12}{:>12}".format("Model", "Params", "Train Acc", "Test Acc"))
    for name, n, tr, te in results:
        print(f"{name:<22}{n:>12,}{tr:>12.4f}{te:>12.4f}")

    y_pred = predict(cnn, x_test).argmax(1).numpy()
    cm = confusion_matrix(y_test.numpy(), y_pred)
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Blues", xticks_rotation=45)
    plt.title("CNN Confusion Matrix (Fashion-MNIST)")
    plt.tight_layout()
    plt.savefig("figures/cnn_confusion_matrix.png", dpi=150)
    plt.close()

    errors = cm.copy()
    np.fill_diagonal(errors, 0)
    print("\nTop 5 mis-classifications (true -> predicted):")
    for k in np.argsort(errors.ravel())[::-1][:5]:
        i, j = divmod(k, 10)
        print(f"  {class_names[i]:>12} -> {class_names[j]:<12} {errors[i, j]} 次")


def load_cbcl(split):
    faces = sorted(glob.glob(f"CBCL_full/{split}/face/*.pgm"))
    nonfaces = sorted(glob.glob(f"CBCL_full/{split}/non-face/*.pgm"))
    x = np.stack([np.array(Image.open(f), dtype=np.float32) / 255.0 for f in faces + nonfaces])
    y = np.array([1] * len(faces) + [0] * len(nonfaces), dtype=np.float32)
    return torch.tensor(x).unsqueeze(1), torch.tensor(y)


def cbcl_face():
    x_train, y_train = load_cbcl("train")
    x_test, y_test = load_cbcl("test")
    print(f"\nCBCL train: {len(x_train)} 張, test: {len(x_test)} 張")

    cnn = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), # 16x9x9
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), # 32x4x4
        nn.Flatten(),
        nn.Linear(32 * 4 * 4, 64), nn.ReLU(),
        nn.Linear(64, 1),
        nn.Flatten(0),
    )
    print(f"Training face CNN (params = {count_params(cnn):,})")
    train(cnn, x_train, y_train, nn.BCEWithLogitsLoss())

    scores = torch.sigmoid(predict(cnn, x_test)).numpy()
    y_true = y_test.numpy()
    acc = ((scores > 0.5) == y_true).mean()
    print(f"Test accuracy (threshold 0.5) = {acc:.4f}")

    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"CNN (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], "--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("CBCL Face Detection ROC Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("figures/cbcl_roc.png", dpi=150)
    plt.close()
    print(f"AUC = {roc_auc:.4f}")

    nonface_idx = np.where(y_true == 0)[0]
    top5 = nonface_idx[np.argsort(scores[nonface_idx])[::-1][:5]]
    fig, axes = plt.subplots(1, 5, figsize=(12, 3))
    for rank, (ax, i) in enumerate(zip(axes, top5), 1):
        ax.imshow(x_test[i, 0], cmap="gray")
        ax.set_title(f"#{rank} score={scores[i]:.3f}")
        ax.axis("off")
    plt.suptitle("Top 5 Non-face Samples with Highest Face Score")
    plt.tight_layout()
    plt.savefig("figures/cbcl_top5_nonface.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    fashion_mnist()
    cbcl_face()
