
import pandas as pd

from pathlib import Path

BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "clean_with_clusters.csv"

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET INFORMATION ==========")

print("\nDataset shape:")
print(df.shape)

print("\nAll column names:")
for i, col in enumerate(df.columns, start=1):
    print(i, col)

print("\nCluster-related columns:")
cluster_cols = [
    col for col in df.columns
    if "cluster" in col.lower()
]

print(cluster_cols)

print("\nFirst 5 rows of cluster-related columns:")
print(df[cluster_cols].head())

print("\nCluster value counts:")
for col in cluster_cols:
    print(f"\n{col}:")
    print(df[col].value_counts(dropna=False))
