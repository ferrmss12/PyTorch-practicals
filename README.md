# PyTorch practicals — deep learning on TCGA

Three self-directed projects built from scratch in PyTorch on TCGA bulk RNA-seq data (UCSC Xena),
moving from supervised classification to unsupervised representation learning and survival modelling.
The aim was to learn PyTorch by building, and to check every result against biology rather than
stopping at a metric.

```
data/                  download scripts (expression + clinical, with URL fallbacks)
cancer_classifier/     1. pan-cancer classification
crc_vae/               2. variational autoencoder on colorectal cancer
crc_survival/          3. Cox survival model with a hand-written loss
```

Each project follows the same structure: `data.py` (loading and splitting), `model.py`
(architecture), `train.py` (training loop and evaluation).

---

## 1. Pan-cancer classifier

A multilayer perceptron classifying tumours into cancer types from the 5,000 most variable genes
(3,656 training samples, 12 TCGA cohorts, primary tumours only).

| Setting | Test accuracy |
|---|---|
| 12 cancer types | 0.974 |
| 11 types (colon and rectum merged) | 0.991 |

The confusion matrix showed that the dominant error was rectal tumours classified as colon
(recall 0.36 for READ): 9 of 14 rectal tumours were assigned to COAD, while the reverse almost never
happened. Merging the two into COADREAD removed nearly all remaining error, leaving mostly
adenocarcinoma vs squamous lung confusion.

![Confusion matrix](cancer_classifier/results_merged.png)

This reproduces a known result: colon and rectal tumours are largely indistinguishable at the
transcriptomic level, which is why TCGA treats them as a joint COADREAD cohort. The merge was
motivated by the confusion matrix *and* prior biology, so it is reported here as a deliberate
decision, not as a tuned score.

Early stopping on validation loss was essential: validation loss reached its minimum around
epoch 4 while training loss kept falling, a textbook overfitting pattern with 1.3M parameters
and 3,656 samples.

## 2. Variational autoencoder on colorectal cancer

A VAE compressing 2,000 genes into an 8-dimensional latent space (380 COAD/READ primary tumours),
trained with reconstruction + KL loss and the reparameterization trick, with no labels of any kind.

**Reconstruction on held-out tumours (8 dimensions):**

| Method | Variance explained |
|---|---|
| PCA | ~40% |
| VAE | ~39% |

The VAE did not beat PCA. With 323 training samples, there is not enough data for a non-linear
model to show an advantage; methods like scVI operate on hundreds of thousands of cells. Part of the gap is also by design, since the VAE spends capacity on keeping the latent space regularised while PCA optimises reconstruction alone.

![VAE latent space](crc_vae/latent_space.png)

**What the latent space captured:**

- Colon and rectal tumours were completely intermixed, consistent with project 1.
- A region of low *MLH1* with high *CD8A* expression, matching the MSI-immune (CMS1) phenotype.
- A clear *COL1A1* gradient, matching the stromal (CMS4) axis.
- k-means on the latent space gave silhouette scores of ~0.12 for every k from 2 to 8, with no peak
  at k=4: the structure is a continuum, not four discrete subtypes.
- One cluster scored high on *both* CMS1 and CMS4 signatures. Since both include non-tumour markers
  (immune and stromal), this cluster was checked against a non-tumour content score and was the only
  one clearly elevated (+1.03 vs ~-0.3). The strongest axis the model recovered is therefore cell composition rather than molecular subtype — the confounder that purity-guided deconvolution
  methods are designed to handle.

## 3. Survival model with a hand-written Cox loss

A network predicting a single relative risk score per patient, trained with the Cox partial
likelihood loss implemented directly in PyTorch (`logcumsumexp` over the risk set, censored
patients contributing to the comparison groups), evaluated by concordance index with 5-fold
cross-validation. 350 patients, 78 deaths.

| Input | Features | c-index |
|---|---|---|
| Clinical (stage, age) | 2 | 0.701 ± 0.100 |
| Clinical + VAE latent | 10 | 0.689 ± 0.088 |
| VAE latent | 8 | 0.585 ± 0.087 |
| Gene expression | 2,000 | 0.582 ± 0.058 |

Two clinical variables outperformed 2,000 genes. The VAE latent space performed comparably to raw
expression with 250x fewer features, though the fold-to-fold standard deviations overlap, so that
difference is not significant. Adding expression on top of stage and age did not improve prediction.

With 78 events, the rule of thumb of ~10 events per variable allows roughly 8 features, so the
gene-expression model is operating far outside what the data can support. Repeated runs of the same
configuration varied by ~0.015 c-index from random initialisation alone, which is of the same order
as the differences between some of the models compared here.

---

## What I took away

- **The bugs that matter don't raise errors.** A missing `nn.ReLU()` silently collapsed two layers
  into one, and a string match on `"DEAD"` that never matched `"DECEASED"` produced a survival
  dataset with zero events alongside entirely plausible-looking output. Both were caught by checking whether the numbers made sense, not by the code failing.
- **Negative results are results.** PCA matching the VAE, and clinical stage beating transcriptomics,
  are reported here as they came out. Both follow from sample size, and saying so is more useful
  than tuning until the preferred model wins.
- **Model errors can be informative.** The classifier's worst class was not a capacity problem but a biological one, and the VAE's dominant latent axis turned out to be tumour purity.
- **Test data is spent once.** Model choices were made on validation performance; the merge in
  project 1 is flagged above because the confusion matrix informed it.

## Running

```bash
pip install torch pandas numpy scikit-learn matplotlib pyarrow
python data/download.py            # expression matrices
python data/download_clinical.py   # clinical and survival data
cd cancer_classifier && python train.py
cd ../crc_vae && python train.py && python explore.py
cd ../crc_survival && python train.py
```

Data: TCGA via [UCSC Xena](https://xenabrowser.net/). Trained on an Apple M5 GPU (`mps`); each
project trains in under a minute.