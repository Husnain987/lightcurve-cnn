"""Sample a subset of KOIs for light curve download."""

import pandas as pd

N_SAMPLE = 2500
MAX_PERIOD_DAYS = 100
SEED = 42

df = pd.read_csv("data/raw/koi_catalog.csv")
print(f"Full catalog: {len(df)} KOIs")

df = df[df["koi_period"] <= MAX_PERIOD_DAYS]
print(f"After period cap ({MAX_PERIOD_DAYS} days): {len(df)} KOIs")
print(df["koi_disposition"].value_counts(normalize=True).round(3))

sampled = (
    df.groupby("koi_disposition", group_keys=False)
    .apply(lambda g: g.sample(frac=N_SAMPLE / len(df), random_state=SEED))
    .reset_index(drop=True)
)

print(f"\nSampled: {len(sampled)} KOIs")
print(sampled["koi_disposition"].value_counts())
print(f"Unique stars in sample: {sampled['kepid'].nunique()}")

sampled.to_csv("data/raw/koi_sample.csv", index=False)
print("\nSaved to data/raw/koi_sample.csv")