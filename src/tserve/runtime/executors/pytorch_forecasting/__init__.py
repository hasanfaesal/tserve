"""pytorch-forecasting executor plugin (name ``pytorch-forecasting``).

The plugin is registered so ``create_executor`` can construct it. It
serves a live, trained v1 ``BaseModel`` passed as ``(id, model)``.

See Also
--------
tserve.runtime.executors.pytorch_forecasting.executor.PytorchForecastingExecutor
    Load, warmup, and predict.
tserve.runtime.executors.pytorch_forecasting.converters
    Request to prediction frame, and output back to a response.
"""

from tserve.runtime.executors.pytorch_forecasting.executor import (
    PytorchForecastingExecutor,
)

__all__ = ["PytorchForecastingExecutor"]
