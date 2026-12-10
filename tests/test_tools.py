import numpy as np, pandas as pd, pytest
from tools.profile_dataset import profile_dataset
from tools.split import carve_holdout, split_dev
from tools.evaluate import HoldoutVault, compute_metrics, meets


def test_profile_detects_structure():
    df = pd.DataFrame({"customer_id": np.repeat(range(50), 4), "d": pd.date_range("2020-01-01", periods=200).astype(str),
                       "x": np.arange(200.0), "y": np.arange(200) % 2})
    p = profile_dataset(df, "y")
    assert p["datetime_columns"] == ["d"] and p["entity_columns"] == ["customer_id"] and p["n_classes"] == 2


def test_group_split_has_no_overlap():
    df = pd.DataFrame({"g": np.repeat(range(100), 5), "y": np.tile([0, 1], 250)})
    dev, hold = carve_holdout(df, "group", "y", 0.15, 0, group_col="g")
    assert not set(df.g.iloc[dev]) & set(df.g.iloc[hold])
    d = df.iloc[dev].reset_index(drop=True); tr, va = split_dev(d, "group", "y", 0.2, 0, group_col="g")
    assert not set(d.g.iloc[tr]) & set(d.g.iloc[va])


def test_time_split_orders_in_time():
    df = pd.DataFrame({"t": pd.date_range("2020", periods=100).astype(str)[::-1], "y": range(100)})
    dev, hold = carve_holdout(df, "time", "y", 0.2, 0, time_col="t")
    assert pd.to_datetime(df.t.iloc[dev]).max() < pd.to_datetime(df.t.iloc[hold]).min()


def test_vault_allows_one_evaluation_per_iteration(tmp_path):
    import joblib
    from sklearn.dummy import DummyClassifier
    from sklearn.pipeline import Pipeline
    df = pd.DataFrame({"x": range(20), "y": [0, 1] * 10})
    m = Pipeline([("m", DummyClassifier().fit(df[["x"]], df.y))]); joblib.dump(m, tmp_path / "m.joblib")
    v = HoldoutVault(df, "y", "binary_classification", tmp_path / "log.jsonl")
    v.evaluate(str(tmp_path / "m.joblib"), 1)
    with pytest.raises(RuntimeError): v.evaluate(str(tmp_path / "m.joblib"), 1)
    v.evaluate(str(tmp_path / "m.joblib"), 2)


def test_meets_direction():
    assert meets("f1", 0.9, 0.8) and not meets("rmse", 0.9, 0.8) and meets("rmse", 0.7, 0.8)
