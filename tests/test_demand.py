import numpy as np
import pandas as pd
import pytest

from inventory_optimization.demand import (
    ContractError,
    horizon_days,
    quantile_levels,
    quantile_matrix,
    read_contract,
    validate_contract,
)


def contract_rows() -> pd.DataFrame:
    """Two items, a store and the DC series, two origins each."""
    rows = []
    for store in ("CA_1", "CA"):
        for item, scale in (("FOODS_3_001", 1.0), ("FOODS_3_002", 3.0)):
            for origin in ("2015-05-25", "2015-06-01"):
                q = scale * np.array([5.0, 7.0, 8.0, 9.0, 10.5, 11.0])
                rows.append(
                    {
                        "item_id": item,
                        "store_id": store,
                        "origin": origin,
                        "horizon_days": 10,
                        "mean": scale * 5.2,
                        "std": scale * 2.34,
                        **dict(zip(("q50", "q80", "q90", "q95", "q98", "q99"), q, strict=True)),
                        "method": "Cleaned ES + error quantiles",
                        "demand_class": "smooth",
                    }
                )
    return pd.DataFrame(rows)


def test_read_contract_round_trips_a_gzipped_file(tmp_path) -> None:
    path = tmp_path / "quantiles.csv.gz"
    contract_rows().sample(frac=1, random_state=0).to_csv(path, index=False)

    df = read_contract(path, stores=("CA_1",))

    assert set(df["store_id"]) == {"CA_1"}
    assert len(df) == 4
    assert pd.api.types.is_datetime64_any_dtype(df["origin"])
    assert list(df["item_id"]) == ["FOODS_3_001"] * 2 + ["FOODS_3_002"] * 2  # sorted
    assert horizon_days(df) == 10
    np.testing.assert_allclose(quantile_matrix(df)[2], 3 * np.array([5, 7, 8, 9, 10.5, 11]))


def test_quantile_levels_follow_the_column_names() -> None:
    np.testing.assert_allclose(quantile_levels(), [0.5, 0.8, 0.9, 0.95, 0.98, 0.99])


def test_unknown_store_is_an_error(tmp_path) -> None:
    path = tmp_path / "quantiles.csv"
    contract_rows().to_csv(path, index=False)
    with pytest.raises(ContractError, match="TX_1"):
        read_contract(path, stores=("CA_1", "TX_1"))


@pytest.mark.parametrize(
    ("break_it", "message"),
    [
        (lambda df: df.drop(columns="q95"), "missing columns"),
        (lambda df: pd.concat([df, df.iloc[:1]]), "more than one row"),
        (lambda df: df.assign(horizon_days=[10] * 7 + [7]), "one positive horizon"),
        (lambda df: df.assign(q50=[np.nan] + [5.0] * 7), "missing values"),
        (lambda df: df.assign(mean=[-1.0] + [5.2] * 7), "negative demand"),
        (lambda df: df.assign(q90=[6.0] + list(df["q90"].iloc[1:])), "decrease"),
    ],
)
def test_validation_catches_broken_contracts(break_it, message) -> None:
    with pytest.raises(ContractError, match=message):
        validate_contract(break_it(contract_rows()))


def test_rounding_ties_are_not_flagged() -> None:
    df = contract_rows()
    df.loc[0, "q80"] = df.loc[0, "q90"] + 0.01  # 2-decimal rounding can swap neighbours
    validate_contract(df)
