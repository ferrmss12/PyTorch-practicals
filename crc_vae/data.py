from pathlib import Path
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader

DATA_DIR = Path(__file__).parent.parent / "data"
N_GENES = 2000 # Only Colon and Rectum so fewer genes


def load_crc():
    """Colon + rectum"""
    frames = []
    for c in ["COAD", "READ"]:
        df = pd.read_parquet(DATA_DIR / f"{c}_expr.parquet")
        df = df[df.index.str[13:15] == "01"]
        df["site"] = c
        frames.append(df)
    data = pd.concat(frames, join="inner")
    site = data.pop("site")
    return data, site


def make_loaders(batch_size=32, seed=42):
    X, site = load_crc()

    # Train / validation (no test as we are not predicting labels, just exploring latent space)
    idx_tr, idx_val = train_test_split(X.index.to_list(), test_size=0.15, random_state=seed)

    top_genes = X.loc[idx_tr].var().sort_values(ascending=False).index[:N_GENES]
    X = X[top_genes]
    scaler = StandardScaler().fit(X.loc[idx_tr])
    X_scaled = pd.DataFrame(scaler.transform(X), index=X.index, columns=top_genes)

    def to_loader(idx, shuffle):
        tensor = torch.tensor(X_scaled.loc[idx].values, dtype=torch.float32)
        return DataLoader(TensorDataset(tensor), batch_size=batch_size, shuffle=shuffle)

    train_dl = to_loader(idx_tr, shuffle=True)
    val_dl = to_loader(idx_val, shuffle=False)
    return train_dl, val_dl, X_scaled, X.loc[X_scaled.index], site


if __name__ == "__main__":
    train_dl, val_dl, X_scaled, X_raw, site = make_loaders()
    print("Samples:", len(train_dl.dataset), "train |", len(val_dl.dataset), "val")
    print("Genes:", X_scaled.shape[1])
    print(site.value_counts())
    (xb,) = next(iter(train_dl))
    print("One batch:", xb.shape)