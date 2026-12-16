import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):
    def __init__(self, n_genes: int, latent_dim: int = 8, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        # ENCODER: genes -> hidden layer -> latent space (mean + log-variance)
        self.encoder = nn.Sequential(
            nn.Linear(n_genes, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        # Divided into two heads: mean and log-variance
        self.fc_mu = nn.Linear(hidden, latent_dim)      # mean
        self.fc_logvar = nn.Linear(hidden, latent_dim)  # log-variance
        # DECODER: lantent space -> genes
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_genes),  
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        """El truco: z = mean + noise * std."""
        std = torch.exp(0.5 * logvar)  # log-variance -> standard deviation
        eps = torch.randn_like(std)    # random noise N(0, 1)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar


def vae_loss(recon, x, mu, logvar, beta: float = 1.0):
    """Loss = reconstruction + beta * KL."""
    recon_loss = F.mse_loss(recon, x, reduction="sum") / x.size(0)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    return recon_loss + beta * kl, recon_loss, kl


if __name__ == "__main__":
    model = VAE(n_genes=2000)
    x = torch.randn(4, 2000)
    recon, mu, logvar = model(x)
    print("Reconstruction:", recon.shape, "| mu:", mu.shape, "| logvar:", logvar.shape)
    total, rec, kl = vae_loss(recon, x, mu, logvar)
    print(f"Loss: {total.item():.1f} (recon {rec.item():.1f} + KL {kl.item():.2f})")