"""Quick sanity checks on the downloaded KOI catalog."""

import pandas as pd

df = pd.read_csv("data/raw/koi_catalog.csv")

print(f"Shape: {df.shape}")
print(f"\nColumns: {list(df.columns)}")

print("\nClass balance:")
print(df["koi_disposition"].value_counts())
print(df["koi_disposition"].value_counts(normalize=True).round(3))

print("\nOrbital period (days):")
print(df["koi_period"].describe().round(2))

print("\nMissing values per column:")
print(df.isna().sum())

print(f"\nDuplicate KOI names: {df['kepoi_name'].duplicated().sum()}")
print(f"Unique Kepler stars: {df['kepid'].nunique()}")