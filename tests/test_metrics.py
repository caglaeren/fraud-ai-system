import numpy as np
import pytest

from utils.metrics import (
    calculate_classification_metrics,
    calculate_roc_auc,
    find_best_threshold_by_f1,
)


def test_precision_recall_f1_by_hand():
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    y_pred = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    # TP=2, FP=1, FN=1 -> precision=2/3, recall=2/3, f1=2/3
    m = calculate_classification_metrics(y_true, y_pred)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1_score"] == pytest.approx(2 / 3)


def test_no_predicted_positives_does_not_crash():
    y_true = np.array([1, 0, 0])
    y_pred = np.array([0, 0, 0])
    m = calculate_classification_metrics(y_true, y_pred)
    assert m["precision"] == 0 and m["recall"] == 0 and m["f1_score"] == 0


def test_roc_auc_perfect_and_random_order():
    y_true = np.array([0, 0, 1, 1])
    assert calculate_roc_auc(y_true, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert calculate_roc_auc(y_true, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0


def test_best_threshold_picks_highest_f1():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_prob = np.array([0.2, 0.3, 0.6, 0.65, 0.8, 0.95])
    best_t, best_f1, results = find_best_threshold_by_f1(y_true, y_prob)
    # 0.7 esiginde iki fraud da yakalanir ve yanlis alarm yoktur
    assert best_f1 == pytest.approx(1.0)
    assert 0.7 <= best_t <= 0.8
    assert len(results) == 9
