# Live objects

Registry models cover published checkpoints. To serve an estimator you configured yourself, pass `(id, estimator)` pairs to [`Server`][tserve.server.serve.Server]. The CLI only accepts names, so this is Python-only. For a spec string instead of an instance, see [Craft specs](craft-specs.md).

```python
from tserve.server import Server
from sktime.forecasting.chronos import ChronosForecaster

bolt = ChronosForecaster(
    model_path="amazon/chronos-bolt-mini",
    config={"device_map": "auto"},
)

Server(
    model=[
        "chronos_bolt",
        ("bolt-mini-local", bolt),
    ],
    host="127.0.0.1",
    port=8000,
).run()
```

That name is what predict requests send as `model`:

```json
{
  "models": [
    {"id": "naive", "executor": "sktime", "source": "registry"},
    {"id": "chronos_bolt", "executor": "sktime", "source": "registry"},
    {"id": "bolt-mini-local", "executor": "sktime", "source": "object"}
  ]
}
```

## Rules

- The object must be an sktime `BaseForecaster` or a pytorch-forecasting v1 `BaseModel`. Anything else, including a v2 `BaseModel`, raises `TypeError` naming the model and the type you passed.
- Models must be unique across the whole list. A collision — including with a registry model — raises `ValueError` before the second load.
- Registry models, live objects, [craft specs](craft-specs.md), and [saved models](models-dir.md) mix freely in one `model` list.
- The estimator's own dependencies have to be installed; TServe only adds the ones its [extras](../models/index.md#dependencies) declare. pytorch-forecasting models need `tserve[server,pytorch-forecasting]`. There is no Docker tag for that extra.

## pytorch-forecasting

Pass a model that is already trained. TServe does not fit it, and it does not load a `.ckpt` or a directory.

```python
from tserve.server import Server

# trained_tft is a fitted pytorch_forecasting v1 BaseModel, still in this process
Server(
    model=[("sales-tft", trained_tft)],
    host="127.0.0.1",
    port=8000,
).run()
```

`GET /models` then lists `{"id": "sales-tft", "executor": "pytorch-forecasting", "source": "object"}`.

These models keep the training recipe (`dataset_parameters`) and always forecast a fixed decoder length `H = max_prediction_length`. A request has to match that recipe:

- One `target`. `MultiLoss` (more than one target) is rejected at load.
- The model must have been trained on exactly one group. A request carries no group id, and the wrong group would use that group's target scale.
- `fh` must be `<= H`. A shorter `fh` still runs the full decoder and returns the first `fh` steps.
- `past` needs at least `min_encoder_length` rows, plus the largest lag if the model uses lags.
- If the model has known future covariates besides the time index, `future` must hold `H` rows even when `fh` is smaller. Those later steps can change the forecast for the steps you asked for, so TServe does not pad them.
- `past` must include every covariate the model was trained with. `static` must include the static columns.
- If `time_idx` is itself a known real feature, the request `time` column must already be that integer index: consecutive integers continuing the training index. Otherwise TServe builds a positional index and returns your timestamps separately.
- Quantiles depend on the loss. `QuantileLoss`: only the levels the model was trained on. A distribution loss such as `NormalDistributionLoss`: any requested levels. A point loss such as MAE: omit `quantiles`.

Warmup only calls `model.eval()`. A shape or category error shows up on the first request, not at startup. The trained-model tests for this path use a Temporal Fusion Transformer.

## Configured Hub estimators

The same mechanism serves a checkpoint or revision the registry does not name:

```python
from tserve.server import Server
from sktime.forecasting.ttm import TinyTimeMixerForecaster

ttm = TinyTimeMixerForecaster(
    model_path="ibm-granite/granite-timeseries-ttm-r3",
    revision="52-16-dec-52-r3",
    fit_strategy="zero-shot",
)

Server(
    model=["chronos_bolt", ("ttm-local", ttm)],
    host="127.0.0.1",
    port=8000,
).run()
```

Each object is loaded and warmed up like any other model, so startup pays the same download and warmup cost once. Registry models and extras are on the [catalog](../models/index.md). The same checkpoint as a spec string: [Craft specs](craft-specs.md).
