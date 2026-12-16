"""Dowload TCGA clinical data from Xena hubs and save as parquet files."""
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent


def candidates(c: str) -> list:
    return [
        f"https://gdc.xenahubs.net/download/TCGA-{c}/Xena_Matrices/TCGA-{c}.survival.tsv.gz",
        f"https://gdc.xenahubs.net/download/TCGA-{c}/Xena_Matrices/TCGA-{c}.GDC_phenotype.tsv.gz",
        f"https://tcga.xenahubs.net/download/TCGA.{c}.sampleMap/{c}_clinicalMatrix.gz",
        f"https://tcga.xenahubs.net/download/TCGA.{c}.sampleMap/{c}_clinicalMatrix",
        f"https://legacy.xenahubs.net/download/TCGA.{c}.sampleMap/{c}_clinicalMatrix.gz",
    ]


def download_clinical(cohort: str) -> None:
    out = DATA_DIR / f"{cohort}_clinical.parquet"
    if out.exists():
        print(f"✅ {cohort} already downloaded")
        return
    for url in candidates(cohort):
        try:
            df = pd.read_csv(url, sep="\t", index_col=0, low_memory=False)
            df.to_parquet(out)
            print(f"✅ {cohort}: {df.shape[0]} samples x {df.shape[1]} variables")
            print(f"   from {url}")
            hits = [c for c in df.columns if any(k in c.upper()
                    for k in ["OS", "SURVIV", "DEATH", "VITAL", "DAYS", "EVENT", "STAGE"])]
            print(f"   🔍 survival columns: {hits[:15]}\n")
            return
        except Exception as e:
            print(f"   ❌ {url.split('/')[-1]} ({type(e).__name__})")
    print(f"⚠️  Could not download {cohort}\n")


if __name__ == "__main__":
    for c in ["COAD", "READ"]:
        download_clinical(c)