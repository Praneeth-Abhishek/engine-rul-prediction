import pandas as pd

from engine_rul.data import add_rul, split_units


def _frame():
    return pd.DataFrame({"unit": [1, 1, 1, 2, 2], "cycle": [1, 2, 3, 1, 2]})


def test_rul_counts_down_to_zero_for_training_data():
    df = add_rul(_frame(), cap=None)
    assert df["RUL"].tolist() == [2, 1, 0, 1, 0]


def test_rul_uses_final_rul_for_test_data():
    final = pd.Series({1: 10, 2: 5})
    df = add_rul(_frame(), final_rul=final, cap=None)
    assert df["RUL"].tolist() == [12, 11, 10, 6, 5]


def test_rul_is_capped():
    df = pd.DataFrame({"unit": [1] * 200, "cycle": range(1, 201)})
    assert add_rul(df, cap=125)["RUL"].max() == 125


def test_split_keeps_each_engine_on_one_side(fleet):
    fit, hold = split_units(fleet, holdout=0.25)
    assert set(fit["unit"]).isdisjoint(hold["unit"])
    assert len(fit) + len(hold) == len(fleet)
    assert hold["unit"].nunique() == 3
