# =====================================================================
# Christopher McGlynn
# CA3 – Predicting aces at Wimbledon (Python version for the MLOps pipeline)
#
# This is my CA3 R script rewritten in Python so it can run inside the
# GitHub Actions pipeline. It follows the same steps as the R script:
#   Steps 1-7  data preparation, the same as CA2 / CA3 steps 1-8
#   Steps 8-10 the final CA3 model (model_3 / mlr_model_1):
#              Box-Cox aces ~ height + service_points + result,
#              trained and tested on an 80:20 split by match
# Each step says which CA3 step it matches. CA3 steps 10-13 and 16
# (charts, outliers, normality and assumption checks) and the model
# comparison in step 15 are not repeated: they were done in CA3, and
# this script only uses the model they chose.
#
# Output:
#   model.pkl       - the trained model, loaded by app.py
#   clean_data.csv  - one row per player per match, used by the tests
#                     and by drift_check.py
# =====================================================================

import glob

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer

# ---- Step 1: Read every season file in data/ (CA3 step 1) ----------
all_matches = pd.concat(pd.read_csv(f) for f in sorted(glob.glob("data/atp_matches_*.csv")))
all_matches["year"] = all_matches["tourney_date"] // 10000
print("Matches in the full dataset:", len(all_matches))

# ---- Step 2: Keep Wimbledon matches only (CA3 step 2) ---------------
wimbledon = all_matches[all_matches["tourney_name"] == "Wimbledon"]

# ---- Step 3: Remove retirements, walkovers and defaults (CA3 step 3) -
retired = wimbledon["score"].str.contains("RET|W/O|DEF", na=False)
wimbledon = wimbledon[~retired]

# ---- Step 4: Keep only the variables needed (CA3 step 4) ------------
wimbledon = wimbledon[["year", "round",
                       "winner_name", "winner_hand", "winner_ht", "winner_age",
                       "loser_name", "loser_hand", "loser_ht", "loser_age",
                       "w_ace", "l_ace", "winner_rank", "loser_rank",
                       "w_svpt", "l_svpt"]]

# ---- Step 5: Missing data, hand "U" = unknown (CA3 step 5) ---------
wimbledon = wimbledon.replace({"winner_hand": {"U": np.nan}, "loser_hand": {"U": np.nan}})
wimbledon = wimbledon.dropna()
print("Wimbledon matches after cleaning:", len(wimbledon))

# ---- Step 6: Group QF, SF and F into "QF+" (CA3 step 6) ------------
wimbledon["round_group"] = wimbledon["round"].replace({"QF": "QF+", "SF": "QF+", "F": "QF+"})

# ---- Step 7: One row per player per match (CA3 step 8) --------------
# (CA3 step 7, the paired differences for CA2, is not needed here)
wimbledon["match_id"] = range(1, len(wimbledon) + 1)
columns = ["match_id", "year", "round_group", "player", "hand", "height",
           "age", "rank", "service_points", "aces", "result"]

winners = wimbledon[["match_id", "year", "round_group", "winner_name", "winner_hand",
                     "winner_ht", "winner_age", "winner_rank", "w_svpt", "w_ace"]].copy()
winners["result"] = "Won"
losers = wimbledon[["match_id", "year", "round_group", "loser_name", "loser_hand",
                    "loser_ht", "loser_age", "loser_rank", "l_svpt", "l_ace"]].copy()
losers["result"] = "Lost"
winners.columns = columns
losers.columns = columns

players = pd.concat([winners, losers], ignore_index=True)
players.to_csv("clean_data.csv", index=False)
print("Player-match rows:", len(players))

# ---- Step 8: Train and test split by MATCH, 80:20 (CA3 step 17) -----
# Both players from one match stay on the same side of the split
match_numbers = players["match_id"].unique()
rng = np.random.default_rng(1)
training_matches = rng.choice(match_numbers, int(0.8 * len(match_numbers)), replace=False)
training_data = players[players["match_id"].isin(training_matches)]
testing_data = players[~players["match_id"].isin(training_matches)]

FEATURES = ["height", "service_points", "result"]

# ---- Step 9: Build the final model (CA3 steps 9, 14 and 15) --------
# The final CA3 model (model_3):
#   result is turned into a dummy variable (Lost = baseline, Won = 1)
#   aces is Box-Cox transformed. Yeo-Johnson on aces is the same formula
#   as Box-Cox on (aces + 1), the "+1" used in CA3 for the 0-ace rows,
#   and it turns predictions back into aces automatically.
model = TransformedTargetRegressor(
    regressor=Pipeline([
        ("dummies", ColumnTransformer([("result", OneHotEncoder(drop=["Lost"]), ["result"])],
                                      remainder="passthrough")),
        ("mlr", LinearRegression()),
    ]),
    transformer=PowerTransformer(method="yeo-johnson", standardize=False),
)
model.fit(training_data[FEATURES], training_data["aces"])
print("Box-Cox lambda:", round(model.transformer_.lambdas_[0], 2))

# ---- Step 10: Test the model on the testing data (CA3 step 17) ------
predicted = model.predict(testing_data[FEATURES])
actual = testing_data["aces"].to_numpy()
correlation_accuracy = np.corrcoef(actual, predicted)[0, 1]
rmse = np.sqrt(np.mean((predicted - actual) ** 2))
print(f"Training rows: {len(training_data)}, testing rows: {len(testing_data)}")
print(f"Correlation accuracy: {correlation_accuracy:.3f}")
print(f"RMSE: {rmse:.2f} aces")

# ---- Save the model for app.py (CA3 saved it with saveRDS) ----------
joblib.dump(model, "model.pkl")
print("Saved model.pkl")
