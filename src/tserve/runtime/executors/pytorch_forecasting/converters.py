"""pytorch-forecasting converters: coerced request ↔ prediction frame.

Domain layer used only inside ``PytorchForecastingExecutor``. It maps a
``CoercedPredictRequest`` onto the one-series frame that
``TimeSeriesDataSet.from_parameters(..., predict=True)`` expects, using
the training recipe stored on the model (``model.dataset_parameters``).
It does not import ``pytorch_forecasting``; the executor builds the
dataset and runs the model.

Notes
-----
The frame is the ``past`` rows followed by ``max_prediction_length``
(``H``) decoder rows. One forward pass always forecasts ``H`` steps, so
``fh`` smaller than ``H`` is served by slicing the output.

See Also
--------
tserve.types.models.CoercedPredictRequest
    Field semantics for the coerced payload.
tserve.types.converters
    Wire converters, not this module.
"""

from typing import Any

import narwhals as nw
import numpy as np
import pandas as pd

from tserve.types import CoercedPredictRequest, CoercedPredictResponse


def from_request(
    request: CoercedPredictRequest, parameters: dict[str, Any]
) -> tuple[pd.DataFrame, pd.Index]:
    """Build the prediction frame and output timestamps for one request.

    The frame holds ``past`` followed by ``H`` decoder rows, with these
    columns, named as the model was trained:

    * a constant group id (the one group the model was trained on);
    * the integer time index;
    * the target (``0`` in decoder rows, which only need a finite value);
    * past-only covariates (last observed value repeated in the decoder);
    * known covariates (``future`` values in the decoder);
    * static covariates broadcast over every row.

    The time index is ``0..n-1`` shifted to start at the training
    ``min_prediction_idx`` (positional), unless the model uses the index
    itself as a known real feature. Then the request time column must
    already be that integer index and is passed through, because a
    shifted index changes the forecast.

    Parameters
    ----------
    request : CoercedPredictRequest
        Internal forecast input.
    parameters : dict
        ``model.dataset_parameters``, the training recipe.

    Returns
    -------
    frame : pandas.DataFrame
        ``past`` plus ``H`` decoder rows, ready for
        ``TimeSeriesDataSet.from_parameters``.
    times : pandas.Index
        ``request.fh`` output timestamps: the first rows of ``future``,
        or the continuation of ``past`` when ``future`` is omitted.

    Raises
    ------
    ValueError
        If the request has more than one target, ``fh`` exceeds ``H``,
        ``past`` is shorter than the encoder needs, ``future`` is too
        short or missing known covariates, a required column is
        missing, the time column is unusable, or the model was trained
        on more than one group.
    """
    horizon = parameters["max_prediction_length"]
    target = parameters["target"]
    time_idx = parameters["time_idx"]

    known_reals = _names(parameters, "time_varying_known_reals")
    index_is_feature = time_idx in known_reals
    covariates = [
        name
        for name in known_reals + _names(parameters, "time_varying_known_categoricals")
        if name != time_idx
    ]
    past_only = [
        name
        for name in _names(parameters, "time_varying_unknown_reals")
        + _names(parameters, "time_varying_unknown_categoricals")
        if name != target
    ]
    static_names = _names(parameters, "static_reals") + _names(
        parameters, "static_categoricals"
    )

    # 1. Reject what one forward pass cannot answer

    if len(request.target) != 1:
        raise ValueError(
            f"pytorch-forecasting models serve one target, got {request.target}. "
            "Set `target` to the single column to forecast."
        )

    if request.fh > horizon:
        raise ValueError(
            f"fh={request.fh} is longer than the model's decoder, "
            f"max_prediction_length={horizon}. The model forecasts {horizon} "
            f"step(s) per pass and is not rolled forward, so send fh <= {horizon}."
        )

    past = request.past.to_pandas()
    future = None if request.future is None else request.future.to_pandas()
    static = None if request.static is None else request.static.to_pandas()

    max_lag = max(
        (lag for lags in (parameters.get("lags") or {}).values() for lag in lags),
        default=0,
    )
    needed = parameters["min_encoder_length"] + max_lag
    if len(past) < needed:
        raise ValueError(
            f"past has {len(past)} row(s) but this model needs at least {needed}: "
            f"min_encoder_length={parameters['min_encoder_length']} plus the "
            f"largest lag={max_lag}. Send more history in past."
        )

    _require("past", past, [request.time, *past_only, *covariates])
    if covariates:
        future = _require("future", future, covariates)
        if len(future) < horizon:
            raise ValueError(
                f"future has {len(future)} row(s) but the model has known "
                f"covariates {covariates}, so it needs {horizon} "
                "(max_prediction_length) rows even when fh is smaller. Padding "
                "them could change the forecast for the steps you asked for."
            )
    if future is not None and len(future) < request.fh:
        raise ValueError(
            f"future has {len(future)} row(s) but fh={request.fh}. Send at "
            "least fh rows, or omit future."
        )
    if static_names:
        static = _require("static", static, static_names)

    # 2. Time: sorted index in, positional or pass-through index for the model

    index = _index(past, request.time, "past")
    if index.hasnans or not (index.is_monotonic_increasing and index.is_unique):
        raise ValueError(
            f"past column {request.time!r} must be unique, sorted oldest "
            "first, and have no missing values."
        )

    count = len(past) + horizon
    if index_is_feature:
        if not pd.api.types.is_integer_dtype(index) or (
            index.to_series().diff().dropna().ne(1).any()
        ):
            raise ValueError(
                f"{time_idx!r} is a known real feature of this model, so "
                f"{request.time!r} must hold that index: consecutive integers "
                "that continue the training index."
            )
        last = int(index[-1])
        steps = [*(int(value) for value in index), *range(last + 1, last + 1 + horizon)]
    else:
        # The training filter drops series that end before min_prediction_idx.
        start = int(parameters.get("min_prediction_idx") or 0)
        steps = list(range(start, start + count))

    # 3. Frame: past rows, then decoder rows

    data: dict[str, Any] = {time_idx: steps}
    for name, value in _group(parameters).items():
        data[name] = [value] * count

    data[target] = _extend(past[request.target[0]].astype(float), [0.0] * horizon)
    for name in past_only:
        data[name] = _extend(past[name], [past[name].iloc[-1]] * horizon)
    if future is not None:
        for name in covariates:
            data[name] = _extend(past[name], future[name].iloc[:horizon])
    if static is not None:
        for name in static_names:
            data[name] = [static[name].iloc[0]] * count

    return pd.DataFrame(data), _times(request, index, future)


def to_response(
    point: np.ndarray,
    quantile_values: np.ndarray | None,
    request: CoercedPredictRequest,
    times: pd.Index,
) -> CoercedPredictResponse:
    """Turn model output into a ``CoercedPredictResponse``.

    Quantile columns are named ``{target}_{alpha}``, like the sktime
    path. ``request_id`` is ``""``; server routes assign the call id.

    Parameters
    ----------
    point : numpy.ndarray
        Point forecast, shape ``(fh,)``.
    quantile_values : numpy.ndarray or None
        Quantile forecasts, shape ``(fh, len(request.quantiles))``, in
        the order of ``request.quantiles``.
    request : CoercedPredictRequest
        Supplies the time column, target name, quantiles, and model id.
    times : pandas.Index
        Output timestamps from ``from_request``.

    Returns
    -------
    CoercedPredictResponse
        Narwhals ``predictions`` (and ``quantiles`` when requested).
    """
    target = request.target[0]
    predictions = pd.DataFrame({request.time: times, target: point})
    quantiles = None
    if quantile_values is not None:
        alphas = request.quantiles
        assert alphas is not None
        quantiles = pd.DataFrame(
            {
                request.time: times,
                **{
                    f"{target}_{alpha}": quantile_values[:, position]
                    for position, alpha in enumerate(alphas)
                },
            }
        )

    return CoercedPredictResponse(
        predictions=nw.from_native(predictions, eager_only=True),
        quantiles=None
        if quantiles is None
        else nw.from_native(quantiles, eager_only=True),
        model=request.model,
        request_id="",
    )


def _names(parameters: dict[str, Any], key: str) -> list[str]:
    """Return a dataset parameter that may be ``None`` as a list."""
    return list(parameters.get(key) or [])


def _require(name: str, table: pd.DataFrame | None, columns: list[str]) -> pd.DataFrame:
    """Return ``table`` if present with all required columns, or raise."""
    available = [] if table is None else list(table.columns)
    missing = [column for column in columns if column not in available]
    if table is None or missing:
        raise ValueError(
            f"{name} is missing column(s) {missing} that the model was trained "
            f"with. {name} has: {available}."
        )
    return table


def _index(table: pd.DataFrame, time: str, name: str) -> pd.Index:
    """Read the time column as integers or timestamps."""
    values = table[time]
    if pd.api.types.is_numeric_dtype(values):
        if not pd.api.types.is_integer_dtype(values):
            raise ValueError(
                f"{name} column {time!r} must hold integers or timestamps, "
                f"got dtype {values.dtype}."
            )
        return pd.Index(values)

    try:
        return pd.DatetimeIndex(pd.to_datetime(values))
    except (ValueError, TypeError) as error:
        raise ValueError(
            f"{name} column {time!r} could not be read as timestamps.\n\n"
            f"Original error: {error}\n\nUse ISO 8601 (e.g. "
            f'"2024-01-01") in every row, or send integers.'
        ) from error


def _group(parameters: dict[str, Any]) -> dict[str, Any]:
    """Return the single trained value of every group id column.

    The request carries no group, and a wrong group would apply that
    group's target scale. Only a model trained on one group is served.
    """
    encoders = parameters.get("categorical_encoders") or {}
    values = {}
    for name in parameters["group_ids"]:
        classes = getattr(encoders.get(f"__group_id__{name}"), "classes_", {})
        trained = [value for value in classes if value == value]
        if len(trained) != 1:
            raise ValueError(
                f"model was trained on {len(trained)} groups of {name!r} "
                f"({trained}). A request has no group, so only a model "
                "trained on exactly one group can be served."
            )
        values[name] = trained[0]
    return values


def _extend(column: pd.Series, tail: Any) -> pd.Series:
    """Append decoder values to a past column, keeping its dtype."""
    tail = pd.Series(list(tail), dtype=column.dtype)
    return pd.concat([column.reset_index(drop=True), tail], ignore_index=True)


def _times(
    request: CoercedPredictRequest, index: pd.Index, future: pd.DataFrame | None
) -> pd.Index:
    """Return ``fh`` output timestamps: from ``future``, else past + spacing."""
    if future is not None:
        return _index(future, request.time, "future")[: request.fh]

    if not isinstance(index, pd.DatetimeIndex):
        last = int(index[-1])
        return pd.Index(range(last + 1, last + 1 + request.fh))

    freq = index.freqstr or (pd.infer_freq(index) if len(index) >= 3 else None)
    if freq is None:
        raise ValueError(
            f"could not infer how far apart the {request.time!r} timestamps "
            f"are, from {len(index)} row(s). Send at least 3 rows at a fixed "
            "interval, or send future with the timestamps to forecast."
        )
    return pd.date_range(index[-1], periods=request.fh + 1, freq=freq)[1:]
