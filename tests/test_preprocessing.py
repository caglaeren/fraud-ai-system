import numpy as np
import pandas as pd
import pytest

from src.preprocessing import Preprocessor


def make_df(n=1000, fraud=50, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", rng.uniform(0, 172792, n))
    df["Amount"] = rng.exponential(88, n)
    df["Class"] = 0
    df.loc[: fraud - 1, "Class"] = 1
    return df


@pytest.fixture
def split():
    pre = Preprocessor(test_size=0.2, random_state=42)
    X, y = pre.split_features_and_target(make_df())
    X_train, X_test, y_train, y_test = pre.split_data(X, y)
    return pre, X_train, X_test, y_train, y_test


def test_target_is_separated_from_features():
    pre = Preprocessor()
    X, y = pre.split_features_and_target(make_df())
    assert "Class" not in X.columns
    assert X.shape[1] == 30
    assert set(y.unique()) == {0, 1}


def test_split_is_stratified(split):
    _, _, _, y_train, y_test = split
    assert len(y_test) == 200
    assert y_train.mean() == pytest.approx(0.05, abs=0.01)
    assert y_test.mean() == pytest.approx(0.05, abs=0.01)


def test_scaler_is_fit_on_train_only(split):
    pre, X_train, X_test, _, _ = split
    X_train_s, X_test_s = pre.scale_data(X_train, X_test)

    # train: ortalama 0, std 1
    assert X_train_s["Amount"].mean() == pytest.approx(0.0, abs=1e-9)
    assert X_train_s["Amount"].std(ddof=0) == pytest.approx(1.0, abs=1e-9)
    # scaler istatistikleri train'den gelmeli
    assert pre.amount_scaler.mean_[0] == pytest.approx(X_train["Amount"].mean())
    # test: train istatistigiyle donusturuldugu icin tam 0 olmaz
    assert abs(X_test_s["Amount"].mean()) > 1e-6


def test_scale_data_does_not_modify_inputs(split):
    pre, X_train, X_test, _, _ = split
    before = X_train["Amount"].copy()
    pre.scale_data(X_train, X_test)
    pd.testing.assert_series_equal(X_train["Amount"], before)


def test_smote_balances_training_set_only(split):
    pytest.importorskip("imblearn")
    pre, X_train, X_test, y_train, y_test = split
    X_train_s, X_test_s = pre.scale_data(X_train, X_test)

    X_bal, y_bal = pre.apply_smote(X_train_s, y_train)

    counts = y_bal.value_counts()
    assert counts[0] == counts[1]
    assert len(X_bal) > len(X_train_s)
    assert list(X_bal.columns) == list(X_train_s.columns)
    # test seti degismeden dengesiz kaliyor
    assert y_test.mean() == pytest.approx(0.05, abs=0.01)


def test_undersampling_matches_minority_size(split):
    pre, X_train, _, y_train, _ = split
    X_bal, y_bal = pre.apply_undersampling(X_train, y_train)
    assert y_bal.value_counts()[0] == y_bal.value_counts()[1] == int(y_train.sum())


def test_oversampling_matches_majority_size(split):
    pre, X_train, _, y_train, _ = split
    X_bal, y_bal = pre.apply_oversampling(X_train, y_train)
    assert y_bal.value_counts()[1] == y_bal.value_counts()[0] == int((y_train == 0).sum())
