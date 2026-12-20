import narwhals as nw
import numpy as np
import pandas as pd
import pytest

from tserve.runtime.executors.pytorch_forecasting.executor import (
    PytorchForecastingExecutor,
    _check_quantiles,
)
from tserve.types.models import CoercedPredictRequest, ModelInfo

pytest.importorskip("pytorch_forecasting")

from lightning.pytorch import Trainer
from pytorch_forecasting import (
    BaseModel,
    TemporalFusionTransformer,
    TimeSeriesDataSet,
)
from pytorch_forecasting.metrics import (
    MAE,
    MultiLoss,
    NormalDistributionLoss,
    QuantileLoss,
)


def _info(**kwargs):
    payload = {
        "id": "pf",
        "executor": "pytorch-forecasting",
        "source": "object",
    }
    payload.update(kwargs)
    return ModelInfo(**payload)


def _model(**kwargs):
    # Untrained BaseModel is enough: load/warmup only inspect type,
    # dataset_parameters, and loss, then call eval().
    model = BaseModel()
    model.dataset_parameters = {"time_idx": "t", "target": "y", "group_ids": ["g"]}
    for name, value in kwargs.items():
        setattr(model, name, value)
    return model


def test_load():
    executor = PytorchForecastingExecutor()
    model = _model()

    executor.load(_info(), model)

    assert executor._model is model
    assert executor._info is not None
    assert executor._info.id == "pf"


def test_warmup():
    executor = PytorchForecastingExecutor()
    model = _model()
    model.train()
    executor.load(_info(), model)

    executor.warmup()

    assert model.training is False


def test_load_rejects_non_object_source():
    executor = PytorchForecastingExecutor()

    with pytest.raises(ValueError, match="live object"):
        executor.load(_info(source="directory"), _model())


def test_load_rejects_non_base_model():
    executor = PytorchForecastingExecutor()

    with pytest.raises(TypeError, match="v1 BaseModel"):
        executor.load(_info(), object())


def test_load_rejects_missing_dataset_parameters():
    executor = PytorchForecastingExecutor()

    with pytest.raises(ValueError, match="dataset_parameters"):
        executor.load(_info(), BaseModel())


def test_load_rejects_multiloss():
    executor = PytorchForecastingExecutor()
    model = _model(loss=MultiLoss([MAE(), MAE()]))

    with pytest.raises(ValueError, match="MultiLoss"):
        executor.load(_info(), model)


@pytest.mark.parametrize(
    ("loss", "quantiles", "expected"),
    [
        pytest.param(QuantileLoss(), None, None, id="none_requested"),
        pytest.param(QuantileLoss(), [0.1, 0.9], [1, 5], id="quantile_subset"),
        pytest.param(QuantileLoss(), [0.1 + 1e-9], [1], id="quantile_float_tolerance"),
        pytest.param(NormalDistributionLoss(), [0.3, 0.7], None, id="distribution"),
    ],
)
def test_check_quantiles(loss, quantiles, expected):
    assert _check_quantiles(loss, quantiles, "pf") == expected


@pytest.mark.parametrize(
    ("loss", "quantiles", "match"),
    [
        pytest.param(
            QuantileLoss(), [0.3], r"trained for quantiles \[0.02", id="untrained"
        ),
        pytest.param(MAE(), [0.5], "point forecast only", id="point_loss"),
    ],
)
def test_check_quantiles_rejects(loss, quantiles, match):
    with pytest.raises(ValueError, match=match):
        _check_quantiles(loss, quantiles, "pf")


def _trained_tft(groups):
    """Train a tiny TFT for one epoch. ``x_known`` is a known future real."""
    rng = np.random.default_rng(0)
    rows = [
        {
            "group": group,
            "time_idx": t,
            "y": float(np.sin(t / 4) + 0.1 * rng.normal()),
            "x_known": float(t % 7),
        }
        for group in groups
        for t in range(60)
    ]
    dataset = TimeSeriesDataSet(
        pd.DataFrame(rows),
        time_idx="time_idx",
        target="y",
        group_ids=["group"],
        max_encoder_length=12,
        max_prediction_length=3,
        time_varying_known_reals=["x_known"],
        time_varying_unknown_reals=["y"],
    )
    model = TemporalFusionTransformer.from_dataset(
        dataset,
        hidden_size=4,
        attention_head_size=1,
        hidden_continuous_size=4,
        loss=QuantileLoss(),
    )
    Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    ).fit(model, dataset.to_dataloader(train=True, batch_size=16, num_workers=0))
    return model


@pytest.fixture(scope="module")
def tft():
    return _trained_tft(["A"])


def _df(**columns):
    return nw.from_dict(columns, backend="pyarrow")


def _request(**kwargs):
    days = pd.date_range("2024-01-01", periods=20).strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(1)
    payload = {
        "past": _df(
            day=days,
            y=rng.normal(size=20).tolist(),
            x_known=[float(t % 7) for t in range(20)],
        ),
        "future": _df(
            day=["2024-01-21", "2024-01-22", "2024-01-23"],
            x_known=[6.0, 0.0, 1.0],
        ),
        "time": "day",
        "target": ["y"],
        "fh": 3,
        "model": "pf",
    }
    payload.update(kwargs)
    return CoercedPredictRequest.model_validate(payload)


def _executor(model):
    executor = PytorchForecastingExecutor()
    executor.load(_info(), model)
    executor.warmup()
    return executor


def test_predict_matches_library(tft):
    request = _request()
    executor = _executor(tft)

    response = executor.predict(request)

    # model.predict is the library's own path for the same frame.
    from tserve.runtime.executors.pytorch_forecasting.converters import from_request

    frame, _ = from_request(request, tft.dataset_parameters)
    reference = tft.predict(frame, mode="prediction")
    reference = reference["prediction"] if isinstance(reference, dict) else reference
    assert response.predictions.columns == ["day", "y"]
    assert response.predictions["y"].to_numpy() == pytest.approx(
        reference[0].numpy(), abs=1e-5
    )
    assert response.predictions["day"].to_list()[0].isoformat().startswith("2024-01-21")


def test_predict_slices_to_fh(tft):
    executor = _executor(tft)
    full = executor.predict(_request(fh=3)).predictions["y"].to_numpy()

    short = executor.predict(_request(fh=1)).predictions["y"].to_numpy()

    assert short.shape == (1,)
    assert short[0] == pytest.approx(full[0], abs=1e-6)


def test_predict_quantiles(tft):
    executor = _executor(tft)

    response = executor.predict(_request(quantiles=[0.1, 0.9]))

    assert response.quantiles is not None
    assert response.quantiles.columns == ["day", "y_0.1", "y_0.9"]
    assert response.quantiles.shape == (3, 3)


def test_predict_is_deterministic(tft):
    executor = _executor(tft)

    first = executor.predict(_request()).predictions["y"].to_numpy()
    second = executor.predict(_request()).predictions["y"].to_numpy()

    assert (first == second).all()


def test_predict_rejects_untrained_quantile(tft):
    executor = _executor(tft)

    with pytest.raises(ValueError, match="trained for quantiles"):
        executor.predict(_request(quantiles=[0.33]))


def test_predict_rejects_two_trained_groups():
    executor = _executor(_trained_tft(["A", "B"]))

    with pytest.raises(ValueError, match="trained on 2 groups"):
        executor.predict(_request())
