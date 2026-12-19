import pytest

from tserve.runtime.executors.pytorch_forecasting.executor import (
    PytorchForecastingExecutor,
)
from tserve.types.models import ModelInfo

pytest.importorskip("pytorch_forecasting")

from pytorch_forecasting import BaseModel
from pytorch_forecasting.metrics import MAE, MultiLoss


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
