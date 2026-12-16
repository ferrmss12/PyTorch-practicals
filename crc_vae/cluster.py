import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from data import load_crc

MARKERS = {
    "CMS1 (MSI-immune)": ["MLH1", "CD8A", "GZMB", "CXCL9"],
    "CMS2 (canonical)": ["MYC", "ASCL2", "AXIN2", "LGR5"],
    "CMS3 (metabolic)": ["ARG2", "SLC5A1", "ALDOB", "FABP1"],
    "CMS4 (mesenchymal)": ["COL1A1", "ZEB1", "TGFB1", "FAP"],
}

latent = pd.read_csv("latent.csv", index_col=0)
Z = latent.filter(like="z").values
X_full, _ = load_crc()

# 1. Groups in the latent space: silhouette score for k=2..8
print("k | silhouette")
for k in range(2, 9):
    labels = KMeans(n_clusters=k, random_state=42, n_init="auto").fit_predict(Z)
    print(f"{k} | {silhouette_score(Z, labels):.3f}")

# 2. Forcing K=4, what are the sizes of the clusters and the average z-score of each signature in each cluster?
labels = KMeans(n_clusters=4, random_state=42, n_init="auto").fit_predict(Z)
print(f"\nCluster sizes: {np.bincount(labels)}\n")

# z-score of each signature in each cluster: which program is high in each one?
rows = {}
for name, genes in MARKERS.items():
    genes = [g for g in genes if g in X_full.columns]
    sig = X_full.loc[latent.index, genes].apply(lambda s: (s - s.mean()) / s.std()).mean(axis=1)
    rows[name] = [sig[labels == k].mean() for k in range(4)]

print(pd.DataFrame(rows, index=[f"cluster {k}" for k in range(4)]).round(2).T)

# Checking for stromal contamination: COL1A1 is a fibroblast marker, FAP is a CAF marker
stroma_immune = [g for g in ["COL1A1", "FAP", "PTPRC", "CD8A", "VIM", "THY1"] if g in X_full.columns]
purity_proxy = X_full.loc[latent.index, stroma_immune].apply(lambda s: (s - s.mean()) / s.std()).mean(axis=1)
for k in range(4):
    print(f"cluster {k}: non-tumour content {purity_proxy[labels == k].mean():+.2f}")