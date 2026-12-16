from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent.parent / "data"
N_GENES = 2000


def load_survival():
    """Extract survival data from TCGA COAD and READ cohorts, and filter for patients with expression data."""
    expr, clin = [], []
    for c in ["COAD", "READ"]:
        e = pd.read_parquet(DATA_DIR / f"{c}_expr.parquet")
        expr.append(e[e.index.str[13:15] == "01"])
        clin.append(pd.read_parquet(DATA_DIR / f"{c}_clinical.parquet"))
    expr = pd.concat(expr, join="inner")
    clin = pd.concat(clin, join="inner")

    # Vital status column: we want to know if the patient is alive or dead
    vital_col = next((c for c in clin.columns if "vital" in c.lower()), None)
    print(f"Vital status column: {vital_col}")
    print(clin[vital_col].value_counts(dropna=False))

    # Follow-up time: if the patient died, use days to death; otherwise, use days to last follow-up
    dead = clin[vital_col].str.upper().str.contains("DECEASED|DEAD", na=False)
    days_death = pd.to_numeric(clin["days_to_death"], errors="coerce")
    days_followup = pd.to_numeric(clin["days_to_last_followup"], errors="coerce")
    time = np.where(dead, days_death, days_followup)
    # Key idea: cox regression uses the follow-up time and whether the patient died or not to estimate survival probabilities
    surv = pd.DataFrame({"time": time, "event": dead.astype(int)}, index=clin.index)

    # Only retain patients with both expression and survival data, and filter out missing or zero follow-up times
    surv = surv.dropna()
    surv = surv[surv["time"] > 0]
    shared = expr.index.intersection(surv.index)
    expr, surv = expr.loc[shared], surv.loc[shared]

    print(f"\n{len(shared)} patients with expression + survival")
    print(f"Events (deaths): {surv['event'].sum()} ({surv['event'].mean():.0%})")
    print(f"Median follow-up: {surv['time'].median():.0f} days "
          f"({surv['time'].median() / 365:.1f} years)")
    return expr, surv

def load_features():
    """Returns a dictionary of feature sets (clinical, genes, latent) and the survival dataframe"""
    expr, surv = load_survival()
    clin = pd.concat([pd.read_parquet(DATA_DIR / f"{c}_clinical.parquet")
                      for c in ["COAD", "READ"]], join="inner").loc[surv.index]

    # 1) Clinical
    stage_col = next(c for c in clin.columns if "pathologic_stage" in c.lower())
    roman = {"IV": 4, "III": 3, "II": 2, "I": 1}
    stage = clin[stage_col].astype(str).str.extract(r"Stage\s+([IV]+)")[0].map(roman)
    age = pd.to_numeric(clin["age_at_initial_pathologic_diagnosis"], errors="coerce")
    clinical = pd.DataFrame({"stage": stage, "age": age}, index=clin.index)

    # 2) Genes 
    genes = expr[expr.var().sort_values(ascending=False).index[:N_GENES]]

    # 3) VAE latent space (if available)
    latent_file = Path(__file__).parent.parent / "crc_vae" / "latent.csv"
    latent = pd.read_csv(latent_file, index_col=0).filter(like="z") if latent_file.exists() else None
    if latent is None:
        print("⚠️  latent.csv not found — run the VAE project first")

    # only keep patients that are present in all feature sets
    idx = surv.index.intersection(clinical.dropna().index)
    if latent is not None:
        idx = idx.intersection(latent.index)
    print(f"\n✅ {len(idx)} patients in all feature sets | {surv.loc[idx, 'event'].sum():.0f} deaths")
    return {"clinical": clinical.loc[idx], "genes": genes.loc[idx],
            "vae": None if latent is None else latent.loc[idx]}, surv.loc[idx]


if __name__ == "__main__":
    expr, surv = load_survival()