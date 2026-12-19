"""pytorch-forecasting ``Executor``: keep a live v1 model, then warmup.

Registered as executor name ``pytorch-forecasting``. ``load`` accepts
only ``source="object"`` and a trained v1 ``BaseModel``. ``warmup``
calls ``model.eval()``. ``predict`` still raises ``NotImplementedError``.

See Also
--------
tserve.runtime.executors.base.Executor
    Contract this class implements for load and warmup.
"""

from typing import Any

from tserve.runtime.executors.base import Executor
from tserve.runtime.executors.plugins import register
from tserve.types import CoercedPredictRequest, CoercedPredictResponse, ModelInfo


@register("pytorch-forecasting")
class PytorchForecastingExecutor(Executor):
    """Hold one trained pytorch-forecasting v1 model.

    Attributes
    ----------
    _info : ModelInfo or None
        Listing row set by ``load``, or ``None`` before load.
    _model : any or None
        v1 ``BaseModel`` set by ``load``, or ``None`` before load.
    """

    def __init__(self) -> None:
        """Set ``_info`` and ``_model`` to ``None``. See the class docstring."""
        self._info: ModelInfo | None = None
        self._model: Any = None

    def load(self, info: ModelInfo, model: Any) -> None:
        """Keep a live v1 ``BaseModel`` after checking it can be served.

        Only ``source="object"`` is accepted. Checkpoint / directory
        loading is out of scope for this executor. The object must be
        a v1 ``BaseModel`` with ``dataset_parameters`` (needed later to
        build prediction data) and a loss that is not ``MultiLoss``
        (multi-target outputs are not served yet).

        Parameters
        ----------
        info : ModelInfo
            Must carry ``source="object"``.
        model : any
            In-process pytorch-forecasting v1 ``BaseModel``.

        Raises
        ------
        ValueError
            If ``source`` is not ``"object"``, ``dataset_parameters``
            is missing, or the loss is ``MultiLoss``.
        TypeError
            If ``model`` is not a v1 ``BaseModel``.
        ImportError
            If ``pytorch-forecasting`` is not installed.
        """
        if info.source != "object":
            raise ValueError(
                f"pytorch-forecasting model {info.id!r} can only be loaded "
                f"from a live object, not source={info.source!r}. Pass "
                "(id, model) with a trained v1 BaseModel. Checkpoint "
                "loading is not supported yet."
            )

        try:
            from pytorch_forecasting import BaseModel
            from pytorch_forecasting.metrics import MultiLoss
        except ImportError as error:
            raise ImportError(
                "pytorch-forecasting executor requires the "
                "pytorch-forecasting extra; install with pip install "
                "'tserve[pytorch-forecasting]'"
            ) from error

        if not isinstance(model, BaseModel):
            raise TypeError(
                f"model {info.id!r} must be a pytorch-forecasting v1 "
                f"BaseModel, got {type(model).__name__}"
            )

        if not getattr(model, "dataset_parameters", None):
            raise ValueError(
                f"model {info.id!r} has no dataset_parameters. Serving "
                "needs the training recipe stored on the fitted model "
                "(target, time index, encoder and decoder lengths)."
            )

        if isinstance(model.loss, MultiLoss):
            raise ValueError(
                f"model {info.id!r} uses MultiLoss, which predicts more "
                "than one target. This executor serves one target per "
                "request."
            )

        self._info = info
        self._model = model

    def warmup(self) -> None:
        """Switch the loaded model to eval mode.

        Does not build a dummy batch or run a forward pass. A synthetic
        ``TimeSeriesDataSet`` is fragile (unseen categories, lag
        alignment), so this is a weaker check than sktime dummy
        fit/predict.
        """
        self._model.eval()

    def predict(self, request: CoercedPredictRequest) -> CoercedPredictResponse:
        """Raise ``NotImplementedError`` (predict is not implemented).

        Parameters
        ----------
        request : CoercedPredictRequest
            Unused except ``request.model`` in the error message.

        Returns
        -------
        CoercedPredictResponse
            Never returns; declared to match ``Executor.predict``.

        Raises
        ------
        NotImplementedError
            Always. Message includes ``request.model``.
        """
        raise NotImplementedError(
            "pytorch-forecasting predict is not implemented yet "
            f"(model {request.model!r})"
        )
