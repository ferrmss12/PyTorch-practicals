# The main objective of this script is to compare VAE vs PCA
# and color the latent space by tumor site (COAD vs READ for example)

import torch
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from data import make_loaders, load_crc
from model import VAE

LATENT_DIM = 8
GENES = {
    "MLH1": "MSI marker (silenced in MSI-high)",
    "CDX2": "intestinal differentiation",
    "COL1A1": "stroma / fibroblasts",
    "CD8A": "cytotoxic T cells",
}


def compare_with_pca(X_scaled):
    """PCA with 8 components vs VAE with 8 latent dimensions, on the validation set"""
    idx_tr, idx_val = train_test_split(X_scaled.index.to_list(), test_size=0.15, random_state=42)
    X_tr, X_val = X_scaled.loc[idx_tr].values, X_scaled.loc[idx_val].values
    n_genes = X_scaled.shape[1]

    # 8 PCs PCA: fit on training, evaluate on validation
    pca = PCA(n_components=LATENT_DIM).fit(X_tr)
    pca_err = ((X_val - pca.inverse_transform(pca.transform(X_val))) ** 2).sum(axis=1).mean()

    # VAE
    model = VAE(n_genes=n_genes, latent_dim=LATENT_DIM)
    model.load_state_dict(torch.load("vae.pt", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        x = torch.tensor(X_val, dtype=torch.float32)
        mu, _ = model.encode(x)
        vae_err = ((x - model.decoder(mu)) ** 2).sum(dim=1).mean().item()

    print(f"Validation reconstruction ({LATENT_DIM} dims, {n_genes} genes):")
    print(f"   PCA: error {pca_err:.0f} -> ~{1 - pca_err / n_genes:.0%} of variance explained")
    print(f"   VAE: error {vae_err:.0f} -> ~{1 - vae_err / n_genes:.0%} of variance explained")


def plot_latent_space():
    latent = pd.read_csv("latent.csv", index_col=0)
    X_full, _ = load_crc()  # All genes, not just the top 2000 used for training
    emb = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(
        latent.filter(like="z").values)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.ravel()

    # COAD and READ
    for s, color in [("COAD", "tab:blue"), ("READ", "tab:orange")]:
        mask = (latent["site"] == s).values
        axes[0].scatter(emb[mask, 0], emb[mask, 1], s=10, c=color, label=s)
    axes[0].legend()
    axes[0].set_title("Tumour site")

    # important genes: MLH1, CDX2, COL1A1, CD8A
    for ax, (gene, desc) in zip(axes[1:], GENES.items()):
        values = X_full.loc[latent.index, gene]
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=values, cmap="viridis", s=10)
        plt.colorbar(sc, ax=ax, label="log2 expression")
        ax.set_title(f"{gene}: {desc}")

    axes[-1].axis("off")
    for ax in axes[:-1]:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("t-SNE of the VAE latent space — colours are biology the model never saw")
    plt.tight_layout()
    plt.savefig("latent_space.png", dpi=150)
    print("Saved latent_space.png")


if __name__ == "__main__":
    _, _, X_scaled, _, _ = make_loaders()
    compare_with_pca(X_scaled)
    plot_latent_space()