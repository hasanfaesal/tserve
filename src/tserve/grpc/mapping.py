"""Map ``tserve.v1`` predict messages to and from wire ``(metadata, files)``.

The pairs are the ones produced and consumed by ``encode_request`` /
``decode_request`` / ``encode_response`` / ``decode_response`` in
``tserve.types.converters``. Proto3 cannot tell an unset field from its
zero value, so ``request_from_proto`` restores the HTTP semantics.

Status messages (Health / Models / Stats) map to the pydantic results in
``tserve.types.models`` via ``result_to_proto`` / ``result_from_proto``.
"""

from google.protobuf import json_format
from google.protobuf.message import Message
from pydantic import BaseModel

from tserve.grpc import tserve_pb2


def request_to_proto(
    metadata: dict, files: dict[str, bytes]
) -> tserve_pb2.PredictRequest:
    """Build a ``PredictRequest`` from ``encode_request`` output."""
    fields = {k: v for k, v in metadata.items() if v is not None}
    return tserve_pb2.PredictRequest(**fields, **files)


def request_from_proto(
    msg: tserve_pb2.PredictRequest,
) -> tuple[dict, dict[str, bytes]]:
    """Split a ``PredictRequest`` into ``decode_request`` input.

    Empty ``quantiles`` becomes ``None``; empty ``model`` is omitted so
    the pydantic default applies; unset or empty ``future`` / ``static``
    are skipped, as in ``POST /predict/bytes``.
    """
    metadata = {
        "time": msg.time,
        "target": list(msg.target),
        "fh": msg.fh,
        "quantiles": list(msg.quantiles) or None,
    }
    if msg.model:
        metadata["model"] = msg.model
    files = {"past": msg.past}
    for frame in ["future", "static"]:
        if msg.HasField(frame) and getattr(msg, frame):
            files[frame] = getattr(msg, frame)
    return metadata, files


def response_to_proto(
    metadata: dict, files: dict[str, bytes]
) -> tserve_pb2.PredictResponse:
    """Build a ``PredictResponse`` from ``encode_response`` output."""
    return tserve_pb2.PredictResponse(**metadata, **files)


def response_from_proto(
    msg: tserve_pb2.PredictResponse,
) -> tuple[dict, dict[str, bytes]]:
    """Split a ``PredictResponse`` into ``decode_response`` input."""
    metadata = {"model": msg.model, "request_id": msg.request_id}
    files = {"predictions": msg.predictions}
    if msg.HasField("quantiles"):
        files["quantiles"] = msg.quantiles
    return metadata, files


def result_to_proto[M: Message](result: BaseModel, message_cls: type[M]) -> M:
    """Build a status message from a pydantic result.

    ``None`` fields are left unset so ``optional`` presence carries them.
    """
    return json_format.ParseDict(result.model_dump(exclude_none=True), message_cls())


def result_from_proto[R: BaseModel](msg: Message, model_cls: type[R]) -> R:
    """Validate a status message as a pydantic result.

    Zero values and empty lists are kept (they are required fields);
    unset ``optional`` fields are omitted so pydantic restores ``None``.
    ``int64`` arrives as a JSON string and is coerced by pydantic.
    """
    return model_cls.model_validate(
        json_format.MessageToDict(
            msg,
            preserving_proto_field_name=True,
            always_print_fields_with_no_presence=True,
        )
    )
