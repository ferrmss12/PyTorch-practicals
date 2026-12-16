import copy
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from data import make_loaders
from model import CancerClassifier

torch.manual_seed(42)  # reproducibility
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"  
EPOCHS, LR, PATIENCE = 50, 1e-3, 5

def train_one_epoch(model, loader, loss_fn, optimizer):
    """one epoch of training: iterate over the training set and update the model weights"""
    model.train()  # Dropout ON
    total_loss = 0.0
    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)  # GPU
        logits = model(X)                  # 1. prediction (forward)
        loss = loss_fn(logits, y)          # 2. loss
        optimizer.zero_grad()              # 3. delete previous gradients (PyTorch accumulates gradients by default)
        loss.backward()                    # 4. autograd
        optimizer.step()                   # 5. weights
        total_loss += loss.item() * len(y)
    return total_loss / len(loader.dataset)

@torch.no_grad()  # no gradient computation to evaluate
def evaluate(model, loader, loss_fn):
    model.eval()  # No dropout
    total_loss, correct = 0.0, 0
    all_preds, all_true = [], []
    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        logits = model(X)
        total_loss += loss_fn(logits, y).item() * len(y)
        preds = logits.argmax(dim=1)  # the class with the highest score
        correct += (preds == y).sum().item()
        all_preds.append(preds.cpu())
        all_true.append(y.cpu())
    n = len(loader.dataset)
    return total_loss / n, correct / n, torch.cat(all_preds), torch.cat(all_true)

def main():
    train_dl, val_dl, test_dl, classes, genes = make_loaders()
    model = CancerClassifier(n_genes=len(genes), n_classes=len(classes)).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss() # Turns the 12 logits into probabilities and computes the cross-entropy loss
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    history = {"train": [], "val": []}
    best_val, best_state, bad_epochs = float("inf"), None, 0

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_dl, loss_fn, optimizer)
        val_loss, val_acc, _, _ = evaluate(model, val_dl, loss_fn)
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        print(f"Epoch {epoch:2d} | train loss {train_loss:.3f} | val loss {val_loss:.3f} | val acc {val_acc:.3f}")

        # Early stopping: 
        if val_loss < best_val:
            best_val, best_state, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
            print(f"New best model saved (epoch {epoch})")
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"⏹Early stopping at epoch {epoch}")
                break

    # Best model evaluation on the test set
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), "best_model.pt")
    _, test_acc, preds, true = evaluate(model, test_dl, loss_fn)
    print(f"\n🎯 Test accuracy: {test_acc:.3f}\n")
    print(classification_report(true, preds, target_names=classes))

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    epochs = range(1, len(history["train"]) + 1)
    axes[0].plot(history["train"], label="train")
    axes[0].plot(history["val"], label="validation")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Learning curves")
    axes[0].legend()
    ConfusionMatrixDisplay(confusion_matrix(true, preds), display_labels=classes).plot(
        ax=axes[1], xticks_rotation=45, colorbar=False)
    axes[1].set_title("Test confusion matrix")
    plt.tight_layout()
    plt.savefig("results.png", dpi=150)
    print("Saved results.png")


if __name__ == "__main__":
    main()

