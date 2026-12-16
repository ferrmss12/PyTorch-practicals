import copy
import torch
import pandas as pd
import matplotlib.pyplot as plt
from data import make_loaders
from model import VAE, vae_loss

torch.manual_seed(42)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
EPOCHS, LR, PATIENCE, BETA, LATENT_DIM = 300, 1e-3, 20, 1.0, 8

def run_epoch(model, loader, optimizer=None):
    """one epoch of either training or validation"""
    training = optimizer is not None
    model.train() if training else model.eval()
    totals = {"loss": 0.0, "recon": 0.0, "kl": 0.0}
    with torch.set_grad_enabled(training):  # only training requires gradients
        for (x,) in loader:
            x = x.to(DEVICE)
            recon, mu, logvar = model(x)
            loss, rec, kl = vae_loss(recon, x, mu, logvar, BETA)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            n = len(x)
            totals["loss"] += loss.item() * n
            totals["recon"] += rec.item() * n
            totals["kl"] += kl.item() * n
    N = len(loader.dataset)
    return {k: v / N for k, v in totals.items()}


def main():
    train_dl, val_dl, X_scaled, X_raw, site = make_loaders()
    model = VAE(n_genes=X_scaled.shape[1], latent_dim=LATENT_DIM).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    history = {"train": [], "val": []}
    best_val, best_state, bad_epochs = float("inf"), None, 0

    for epoch in range(1, EPOCHS + 1):
        tr = run_epoch(model, train_dl, optimizer) # optimizer
        va = run_epoch(model, val_dl) # validation
        history["train"].append(tr)
        history["val"].append(va)
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} | train recon {tr['recon']:.0f} KL {tr['kl']:.1f} "
                  f"| val recon {va['recon']:.0f} KL {va['kl']:.1f}")
        if va["loss"] < best_val:
            best_val, best_state, bad_epochs = va["loss"], copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"Early stopping at epoch {epoch} (best: epoch {epoch - PATIENCE})")
                break

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), "vae.pt")

    # Latent space: encode all samples and save to CSV
    model.eval()
    with torch.no_grad():
        X_all = torch.tensor(X_scaled.values, dtype=torch.float32).to(DEVICE)
        mu, _ = model.encode(X_all)
    latent = pd.DataFrame(mu.cpu().numpy(), index=X_scaled.index,
                          columns=[f"z{i}" for i in range(LATENT_DIM)])
    latent["site"] = site.loc[latent.index]
    latent.to_csv("latent.csv")
    print(f"Saved latent space: {latent.shape[0]} tumours x {LATENT_DIM} dimensions")

    # Reconstrunction and save to CSV
    epochs = range(1, len(history["train"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, title in [(axes[0], "recon", "Reconstruction loss"), (axes[1], "kl", "KL divergence")]:
        ax.plot(epochs, [h[key] for h in history["train"]], label="train")
        ax.plot(epochs, [h[key] for h in history["val"]], label="validation")
        ax.set(xlabel="Epoch", title=title)
        ax.legend()
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    print("Saved training_curves.png") 
    # High KL divergence means the cloud is very spread out, low KL is just one cloud
    # Reconstruction error is low when KL is high, and vice versa. So we want a balance between the two


if __name__ == "__main__":
    main()