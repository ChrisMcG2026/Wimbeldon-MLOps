import os

import pandas as pd

THRESHOLD = 0.05      # a change of more than 5% counts as drift

df = pd.read_csv("clean_data.csv")
newest = df["year"].max()
old = df[df["year"] < newest]
new = df[df["year"] == newest]

print(f"Comparing {newest} with {sorted(old['year'].unique())}")
drift = False
for column in ["aces", "height", "age"]:
    change = (new[column].mean() - old[column].mean()) / old[column].mean()
    flag = abs(change) > THRESHOLD
    drift = drift or flag
    print(f"{column:>8}: {old[column].mean():7.2f} -> {new[column].mean():7.2f} "
          f"({change:+.1%}) {'DRIFT' if flag else 'ok'}")

print("Retraining needed" if drift else "No drift - no retraining needed")

# Pass the answer to the next job in the workflow
if "GITHUB_OUTPUT" in os.environ:
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write(f"drift={str(drift).lower()}\n")
