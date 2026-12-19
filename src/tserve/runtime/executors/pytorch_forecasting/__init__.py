"""pytorch-forecasting executor plugin (name ``pytorch-forecasting``).

The plugin is registered so ``create_executor`` can construct it.
``load`` and ``warmup`` are implemented; ``predict`` still raises
``NotImplementedError``.

See Also
--------
tserve.runtime.executors.pytorch_forecasting.executor.PytorchForecastingExecutor
    Load and warmup implementation.
"""

from tserve.runtime.executors.pytorch_forecasting.executor import (
    PytorchForecastingExecutor,
)

__all__ = ["PytorchForecastingExecutor"]
