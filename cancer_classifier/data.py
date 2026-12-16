from pathlib import Path
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from torch.utils.data import TensorDataset, DataLoader

# 1. Load and retain priamry tumor samples from all TCGA cohorts, keeping only genes present in all cohorts
# 2. Label Encoder: "BRCA" -> 0, "COAD" -> 1, ...
# 3. Split into train/validation/test sets (70%/15%/15%) with stratification
# 4. Keep only the 5000 most variable genes in the training set (more likely to be informative)
# 5. Standardize the expression values (mean=0, std=1) using the training set statistics
# 6. Convert to PyTorch TensorDataset and DataLoader for easy batching and shuffling during training

DATA_DIR = Path(__file__).parent.parent / "data"
COHORTS = ["BRCA", "LUAD", "LUSC", "COAD", "READ", "KIRC",
           "PRAD", "THCA", "SKCM", "LIHC", "STAD", "OV"]
N_GENES = 5000

def load_tcga():
    """Join all TCGA cohorts into a single dataframe, keeping only primary tumors and genes present in all cohorts"""
    frames = []
    for c in COHORTS:
        df = pd.read_parquet(DATA_DIR / f"{c}_expr.parquet")
        df = df[df.index.str[13:15] == "01"]  # only primary tumors (01 = primary tumor, 11 = solid tissue normal, 06 = metastatic)
        df["cancer_type"] = c
        df["cancer_type"] = "COADREAD" if c in ("COAD", "READ") else c
        frames.append(df)
    data = pd.concat(frames, join="inner")  # only keep genes present in all cohorts
    y = data.pop("cancer_type")
    return data, y

def make_loaders(batch_size=64, seed=42):
    X, y = load_tcga()
    encoder = LabelEncoder()
    y_int = encoder.fit_transform(y)  # "BRCA" -> 0, "COAD" -> 1, ...

    # 70% train / 15% validation / 15% test
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y_int, test_size=0.3, stratify=y_int, random_state=seed)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=seed)

    # Genes more variable in the training set are more likely to be informative
    top_genes = X_tr.var().sort_values(ascending=False).index[:N_GENES]
    X_tr, X_val, X_te = X_tr[top_genes], X_val[top_genes], X_te[top_genes]

    scaler = StandardScaler().fit(X_tr) # fit on training set only

    def to_dataset(X, y):
        return TensorDataset(
            torch.tensor(scaler.transform(X), dtype=torch.float32),  # expression
            torch.tensor(y, dtype=torch.long),                        # labels
        )

    train_dl = DataLoader(to_dataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(to_dataset(X_val, y_val), batch_size=batch_size)
    test_dl = DataLoader(to_dataset(X_te, y_te), batch_size=batch_size)
    return train_dl, val_dl, test_dl, encoder.classes_, list(top_genes)

if __name__ == "__main__":
    train_dl, val_dl, test_dl, classes, genes = make_loaders()
    print("Classes:", list(classes))
    print("Samples:", len(train_dl.dataset), len(val_dl.dataset), len(test_dl.dataset))
    xb, yb = next(iter(train_dl))
    print("One batch:", xb.shape, xb.dtype, "|", yb.shape, yb.dtype)

# TensorDataset: links each sample in X with its corresponding label in y, allowing for easy batching and shuffling during training
# DataLoader: provides an iterable over the dataset, allowing for easy batching, shuffling, and parallel loading of data during training
# (64 samples batches, 5000 genes per sample, 12 cancer types)
# shuffle=True in the training Dataloader ensures that the model does not learn the order of the samples, which could lead to overfitting

