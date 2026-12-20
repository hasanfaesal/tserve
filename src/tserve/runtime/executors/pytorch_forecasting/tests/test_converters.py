from types import SimpleNamespace

import narwhals as nw
import numpy as np
import pytest

from tserve.runtime.executors.pytorch_forecasting.converters import (
    from_request,
    to_response,
)
from tserve.types.models import CoercedPredictRequest

PARAMETERS = {
    "time_idx": "time_idx",
    "target": "y",
    "group_ids": ["group"],
    "min_encoder_length": 4,
    "max_encoder_length": 4,
    "max_prediction_length": 3,
    "min_prediction_idx": 5,
    "lags": None,
    "time_varying_known_reals": ["promo"],
    "time_varying_known_categoricals": None,
    "time_varying_unknown_reals": ["y", "traffic"],
    "time_varying_unknown_categoricals": None,
    "static_reals": None,
    "static_categoricals": ["store"],
    "categorical_encoders": {"__group_id__group": SimpleNamespace(classes_={"A": 0})},
}


def _df(**columns):
    return nw.from_dict(columns, backend="pyarrow")


def _request(**kwargs):
    payload = {
        "past": _df(
            day=["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
            y=[1, 2, 3, 4, 5],
            traffic=[10.0, 11.0, 12.0, 13.0, 14.0],
            promo=[0.0, 1.0, 0.0, 1.0, 0.0],
        ),
        "future": _df(
            day=["2024-01-06", "2024-01-07", "2024-01-08"],
            promo=[1.0, 0.0, 1.0],
        ),
        "static": _df(store=["urban"]),
        "time": "day",
        "target": ["y"],
        "fh": 2,
        "model": "pf",
    }
    payload.update(kwargs)
    return CoercedPredictRequest.model_validate(payload)


def test_from_request_builds_frame():
    frame, times = from_request(_request(), PARAMETERS)

    # past (5) + decoder (3). Positional index starts at min_prediction_idx.
    assert frame["time_idx"].tolist() == list(range(5, 13))
    assert frame["group"].tolist() == ["A"] * 8
    assert frame["y"].tolist() == [1, 2, 3, 4, 5, 0, 0, 0]
    assert frame["traffic"].tolist() == [10, 11, 12, 13, 14, 14, 14, 14]
    assert frame["promo"].tolist() == [0, 1, 0, 1, 0, 1, 0, 1]
    assert frame["store"].tolist() == ["urban"] * 8
    # Output timestamps are the first fh rows of future, not the index.
    assert [str(t.date()) for t in times] == ["2024-01-06", "2024-01-07"]


def test_from_request_extrapolates_times_without_future():
    parameters = {**PARAMETERS, "time_varying_known_reals": None}
    request = _request(future=None)

    frame, times = from_request(request, parameters)

    assert len(frame) == 8
    assert [str(t.date()) for t in times] == ["2024-01-06", "2024-01-07"]


def test_from_request_extrapolates_integer_times():
    parameters = {**PARAMETERS, "time_varying_known_reals": None}
    past = _df(t=[10, 11, 12, 13], y=[1.0, 2.0, 3.0, 4.0], traffic=[1, 2, 3, 4])
    request = _request(past=past, future=None, time="t", fh=3)

    _, times = from_request(request, parameters)

    assert times.tolist() == [14, 15, 16]


def test_from_request_passes_time_index_through_when_it_is_a_feature():
    parameters = {**PARAMETERS, "time_varying_known_reals": ["promo", "time_idx"]}
    past = _df(
        time_idx=[7, 8, 9, 10], y=[1, 2, 3, 4], traffic=[1, 2, 3, 4], promo=[0] * 4
    )
    future = _df(time_idx=[11, 12, 13], promo=[1, 1, 1])
    request = _request(past=past, future=future, time="time_idx")

    frame, times = from_request(request, parameters)

    assert frame["time_idx"].tolist() == list(range(7, 14))
    assert times.tolist() == [11, 12]


def test_from_request_rejects_time_index_feature_that_is_not_an_index():
    parameters = {**PARAMETERS, "time_varying_known_reals": ["promo", "time_idx"]}

    with pytest.raises(ValueError, match="known real feature"):
        from_request(_request(), parameters)


@pytest.mark.parametrize(
    ("kwargs", "parameters", "match"),
    [
        pytest.param(
            {"target": ["y", "traffic"]}, {}, "serve one target", id="multi_target"
        ),
        pytest.param({"fh": 4}, {}, "max_prediction_length=3", id="fh_over_horizon"),
        pytest.param(
            {"past": _df(day=["2024-01-01"], y=[1.0], traffic=[1.0], promo=[0.0])},
            {},
            "at least 4",
            id="short_past",
        ),
        pytest.param(
            {},
            {"lags": {"y": [1, 4]}},
            "at least 8.*largest lag=4",
            id="short_past_for_lags",
        ),
        pytest.param(
            {"future": _df(day=["2024-01-06"], promo=[1.0])},
            {},
            "needs 3",
            id="short_future",
        ),
        pytest.param(
            {"future": _df(day=["2024-01-06", "2024-01-07", "2024-01-08"])},
            {},
            r"missing column\(s\) \['promo'\]",
            id="missing_covariate",
        ),
        pytest.param({"future": None}, {}, "future is missing", id="missing_future"),
        pytest.param({"static": None}, {}, "static is missing", id="missing_static"),
        pytest.param(
            {},
            {
                "categorical_encoders": {
                    "__group_id__group": SimpleNamespace(classes_={"A": 0, "B": 1})
                }
            },
            "trained on 2 groups",
            id="two_groups",
        ),
        pytest.param(
            {
                "past": _df(
                    day=["2024-01-02", "2024-01-01", "2024-01-03", "2024-01-04"],
                    y=[1.0] * 4,
                    traffic=[1.0] * 4,
                    promo=[0.0] * 4,
                )
            },
            {},
            "sorted oldest first",
            id="unsorted_past",
        ),
    ],
)
def test_from_request_rejects(kwargs, parameters, match):
    with pytest.raises(ValueError, match=match):
        from_request(_request(**kwargs), {**PARAMETERS, **parameters})


def test_to_response():
    request = _request(quantiles=[0.1, 0.9])
    _, times = from_request(request, PARAMETERS)

    response = to_response(
        np.array([1.0, 2.0]), np.array([[0.5, 1.5], [1.5, 2.5]]), request, times
    )

    assert response.predictions.columns == ["day", "y"]
    assert response.quantiles is not None
    assert response.quantiles.columns == ["day", "y_0.1", "y_0.9"]
    assert response.model == "pf"
    assert response.predictions["y"].to_list() == [1.0, 2.0]
    assert response.quantiles["y_0.9"].to_list() == [1.5, 2.5]
