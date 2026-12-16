"""Download TCGA expression data from Xena hub and save it as parquet files (much faster than CSV)"""
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent
COHORTS = ["BRCA", "LUAD", "LUSC", "COAD", "READ", "KIRC",
           "PRAD", "THCA", "SKCM", "LIHC", "STAD", "OV"]
BASE_URLS = [
    "https://tcga.xenahubs.net/download/",
    "https://legacy.xenahubs.net/download/",
]


def download_expression(cohort: str) -> None:
    out = DATA_DIR / f"{cohort}_expr.parquet"
    if out.exists():
        print(f"✅ {cohort} already downloaded")
        return
    for base in BASE_URLS:
        url = f"{base}TCGA.{cohort}.sampleMap/HiSeqV2.gz"
        try:
            print(f"⬇️  Downloading {cohort} from {base}...")
            df = pd.read_csv(url, sep="\t", index_col=0)
            df.T.to_parquet(out)
            print(f"   {cohort}: {df.shape[1]} samples x {df.shape[0]} genes")
            return
        except Exception as e:
            print(f"   ❌ failed ({e}), trying next server...")
    print(f"⚠️  Could not download {cohort} from any server")


if __name__ == "__main__":
    for c in COHORTS:
        download_expression(c)

