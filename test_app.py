import pandas as pd

from app import FEATURES, app

client = app.test_client()

clean = pd.read_csv("clean_data.csv")

# Use a real player-match from the cleaned data as test input
example = clean.iloc[0][FEATURES].to_dict()


# ---- Data tests: check the cleaned data before trusting the model ----

def test_clean_data_has_no_missing_values():
    assert clean.isna().sum().sum() == 0


def test_clean_data_values_are_sensible():
    assert (clean["aces"] >= 0).all()
    assert clean["height"].between(150, 230).all()
    assert set(clean["result"]) == {"Won", "Lost"}


# ---- API tests: check the Flask app built on the model ----


def test_home_page():
    response = client.get("/")
    assert response.status_code == 200


def test_predict_returns_a_sensible_number():
    response = client.get("/predict", query_string=example)
    assert response.status_code == 200
    assert 0 <= response.get_json()["predicted_aces"] < 60


def test_missing_input_is_rejected():
    incomplete = dict(list(example.items())[1:])     # leave out the first input
    response = client.get("/predict", query_string=incomplete)
    assert response.status_code == 400
