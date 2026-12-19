"""pytorch-forecasting ``Executor``: keep a live v1 model, warmup, predict.

Registered as executor name ``pytorch-forecasting``. ``load`` accepts
only ``source="object"`` and a trained v1 ``BaseModel``. ``warmup``
calls ``model.eval()``. ``predict`` builds the prediction frame from the
request, runs one forward pass, and slices the output to ``fh``.

See Also
--------
tserve.runtime.executors.base.Executor
    Contract this class implements.
tserve.runtime.executors.pytorch_forecasting.converters.from_request
    Maps ``CoercedPredictRequest`` onto the prediction frame.
"""

import math
from typing import Any

from tserve.runtime.executors.base import Executor
from tserve.runtime.executors.plugins import register
from tserve.runtime.executors.pytorch_forecasting.converters import (
    from_request,
    to_response,
)
from tserve.types import CoercedPredictRequest, CoercedPredictResponse, ModelInfo


def _check_quantiles(
    loss: Any, quantiles: list[float] | None, model_id: str
) -> list[int] | None:
    """Reject quantiles the model's loss cannot produce.

    * ``QuantileLoss``: only the trained quantiles exist.
    * ``DistributionLoss``: any quantile can be derived.
    * Any other (point) loss: no quantiles.

    Parameters
    ----------
    loss : any
        ``model.loss``.
    quantiles : list of float or None
        ``request.quantiles``.
    model_id : str
        Loaded model id, for error messages.

    Returns
    -------
    list of int or None
        For ``QuantileLoss``, the index of each requested quantile in
        the trained output. ``None`` otherwise.

    Raises
    ------
    ValueError
        If ``quantiles`` is set and the loss cannot produce them.
    """
    from pytorch_forecasting.metrics import DistributionLoss, QuantileLoss

    if not quantiles or isinstance(loss, DistributionLoss):
        return None

    if not isinstance(loss, QuantileLoss):
        raise ValueError(
            f"Model {model_id!r} was trained with {type(loss).__name__}, which "
            f"gives a point forecast only, so the requested quantiles "
            f"{quantiles} are unavailable. Drop `quantiles` from the request."
        )

    trained = list(loss.quantiles)
    indices = []
    for alpha in quantiles:
        matches = [
            position
            for position, value in enumerate(trained)
            if math.isclose(alpha, value, abs_tol=1e-6)
        ]
        if not matches:
            raise ValueError(
                f"Model {model_id!r} was trained for quantiles {trained}, so "
                f"{alpha} is unavailable. Request a subset of those."
            )
        indices.append(matches[0])
    return indices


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
        a v1 ``BaseModel`` with ``dataset_parameters`` (needed to
        build prediction data) and a loss that is not ``MultiLoss``
        (multi-target outputs are not served).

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
        """Forecast ``request.fh`` steps with one forward pass.

        Builds the prediction frame with ``from_request``, runs the
        model under ``torch.no_grad()``, and slices the ``H``-step output
        to ``fh``. This is not ``model.predict``: that builds a Lightning
        ``Trainer`` per call and, for DeepAR, samples. Point forecasts
        are ``model.to_prediction``. Quantiles are read from the trained
        output (``QuantileLoss``) or derived (``DistributionLoss``).

        Quantiles the loss cannot produce are rejected before inference.
        DeepAR decoder targets are teacher-forced with the ``0`` fill, so
        its forecasts depend on that fill; TFT point forecasts do not.

        Parameters
        ----------
        request : CoercedPredictRequest
            Internal forecast input. See
            ``tserve.types.models.CoercedPredictRequest``.

        Returns
        -------
        CoercedPredictResponse
            Point predictions and optional quantile table.

        Raises
        ------
        ValueError
            If the request does not fit the model (see ``from_request``)
            or asks for quantiles the loss cannot produce.
        RuntimeError
            If building the dataset or running the model failed. The
            message quotes the library's own error.
        """
        import torch
        from pytorch_forecasting import TimeSeriesDataSet
        from pytorch_forecasting.utils import move_to_device

        model = self._model
        indices = _check_quantiles(model.loss, request.quantiles, request.model)
        frame, times = from_request(request, model.dataset_parameters)

        try:
            dataset = TimeSeriesDataSet.from_parameters(
                model.dataset_parameters, frame, predict=True
            )
            x, _ = next(iter(dataset.to_dataloader(train=False, batch_size=1)))

            with torch.no_grad():
                out = model(move_to_device(x, model.device))
                point = model.to_prediction(out)[0, : request.fh]
                quantile_values = None
                if request.quantiles:
                    prediction = out["prediction"]
                    quantile_values = (
                        prediction[..., indices]
                        if indices is not None
                        else model.loss.to_quantiles(
                            prediction, quantiles=request.quantiles
                        )
                    )[0, : request.fh]
        except Exception as error:
            raise RuntimeError(
                f"Model {request.model!r} failed to forecast {request.fh} "
                f"step(s) ahead from the {len(frame)} row(s) built from the "
                f"request.\n\nOriginal error: {error}\n\nCheck that past and "
                "future carry every column the model was trained with, with "
                "the same dtypes and categories."
            ) from error

        return to_response(
            point.float().cpu().numpy(),
            None if quantile_values is None else quantile_values.float().cpu().numpy(),
            request,
            times,
        )
