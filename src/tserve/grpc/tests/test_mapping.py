import types

import pytest

pytest.importorskip("google.protobuf")

from pydantic import ValidationError

from tserve.grpc import tserve_pb2
from tserve.grpc.mapping import (
    request_from_proto,
    request_to_proto,
    response_from_proto,
    response_to_proto,
    result_from_proto,
    result_to_proto,
)
from tserve.types import models
from tserve.types._examples import (
    HEALTH_OK,
    HEALTH_UNHEALTHY,
    MODELS_RESULT,
    STATS_RESULT,
)
from tserve.types.converters import (
    coerce_request,
    coerce_response,
    decode_request,
    decode_response,
    encode_request,
    encode_response,
)
from tserve.types.models import PredictRequest, PredictResponse


def _request(**kwargs):
    payload = {
        "past": {"timestamp": ["2024-01-01"], "sales": [120]},
        "time": "timestamp",
        "target": ["sales"],
        "fh": 1,
        "model": "naive",
    }
    payload.update(kwargs)
    return coerce_request(PredictRequest.model_validate(payload))


def _response(**kwargs):
    payload = {
        "predictions": {"timestamp": ["2024-01-02"], "sales": [120.0]},
        "model": "naive",
        "request_id": "req-1",
    }
    payload.update(kwargs)
    return coerce_response(PredictResponse.model_validate(payload))


def _over_wire(msg):
    return type(msg).FromString(msg.SerializeToString())


def _server_decode(msg):
    return decode_request(*request_from_proto(_over_wire(msg)))


def test_request_roundtrip():
    request = _request(
        future={"timestamp": ["2024-01-02"]},
        quantiles=[0.1, 0.9],
    )

    decoded = _server_decode(request_to_proto(*encode_request(request)))

    assert decoded.time == "timestamp"
    assert decoded.target == ["sales"]
    assert decoded.fh == 1
    assert decoded.model == "naive"
    assert decoded.quantiles == [0.1, 0.9]
    assert decoded.past.to_dict(as_series=False) == request.past.to_dict(
        as_series=False
    )
    assert decoded.future.to_dict(as_series=False) == {"timestamp": ["2024-01-02"]}
    assert decoded.static is None


def test_request_empty_quantiles_is_none():
    msg = request_to_proto(*encode_request(_request()))

    assert len(msg.quantiles) == 0
    assert _server_decode(msg).quantiles is None


def test_request_empty_model_uses_default():
    msg = request_to_proto(*encode_request(_request()))
    msg.model = ""

    metadata, _ = request_from_proto(_over_wire(msg))

    assert "model" not in metadata
    assert _server_decode(msg).model == "naive"


@pytest.mark.parametrize(
    "future",
    [pytest.param(None, id="unset"), pytest.param(b"", id="empty")],
)
def test_request_missing_future_is_skipped(future):
    msg = request_to_proto(*encode_request(_request()))
    if future is not None:
        msg.future = future

    _, files = request_from_proto(_over_wire(msg))

    assert set(files) == {"past"}
    assert _server_decode(msg).future is None


def test_request_unset_fh_fails_validation():
    msg = request_to_proto(*encode_request(_request()))
    msg.ClearField("fh")

    with pytest.raises(ValidationError):
        _server_decode(msg)


@pytest.mark.parametrize("with_quantiles", [True, False])
def test_response_roundtrip(with_quantiles):
    kwargs = (
        {"quantiles": {"timestamp": ["2024-01-02"], "sales_0.5": [120.0]}}
        if with_quantiles
        else {}
    )
    msg = response_to_proto(*encode_response(_response(**kwargs)))

    decoded = decode_response(*response_from_proto(_over_wire(msg)))

    assert isinstance(msg, tserve_pb2.PredictResponse)
    assert decoded.model == "naive"
    assert decoded.request_id == "req-1"
    assert decoded.predictions["sales"].to_list() == [120.0]
    if with_quantiles:
        assert decoded.quantiles is not None
        assert decoded.quantiles["sales_0.5"].to_list() == [120.0]
    else:
        assert decoded.quantiles is None


def _stats_idle():
    stats = models.StatsResult.model_validate(STATS_RESULT)
    stats.memory.gpu_mb = None
    latency = stats.models["naive"].latency_s
    latency.mean = latency.fastest = latency.slowest = None
    stats.models["naive"].requests.failed = 0
    return stats


@pytest.mark.parametrize(
    ("result", "message_cls"),
    [
        pytest.param(
            models.HealthResult.model_validate(HEALTH_OK),
            tserve_pb2.HealthResponse,
            id="health_ok",
        ),
        pytest.param(
            models.HealthResult.model_validate(HEALTH_UNHEALTHY),
            tserve_pb2.HealthResponse,
            id="health_error",
        ),
        pytest.param(
            models.ModelsResult.model_validate(MODELS_RESULT),
            tserve_pb2.ModelsResponse,
            id="models",
        ),
        pytest.param(
            models.ModelsResult(models=[]),
            tserve_pb2.ModelsResponse,
            id="models_empty",
        ),
        pytest.param(
            models.StatsResult.model_validate(STATS_RESULT),
            tserve_pb2.StatsResponse,
            id="stats",
        ),
        pytest.param(_stats_idle(), tserve_pb2.StatsResponse, id="stats_none_zero"),
    ],
)
def test_result_roundtrip(result, message_cls):
    msg = _over_wire(result_to_proto(result, message_cls))

    assert result_from_proto(msg, type(result)) == result


def test_result_none_stays_unset():
    msg = result_to_proto(_stats_idle(), tserve_pb2.StatsResponse)

    assert not msg.memory.HasField("gpu_mb")
    assert not msg.models["naive"].latency_s.HasField("mean")


@pytest.mark.parametrize(
    ("model_cls", "message_cls"),
    [
        (models.HealthError, tserve_pb2.HealthError),
        (models.HealthResult, tserve_pb2.HealthResponse),
        (models.ModelInfo, tserve_pb2.ModelInfo),
        (models.ModelsResult, tserve_pb2.ModelsResponse),
        (models.MemoryStats, tserve_pb2.MemoryStats),
        (models.LatencySummary, tserve_pb2.LatencySummary),
        (models.RequestCounts, tserve_pb2.RequestCounts),
        (models.ModelStats, tserve_pb2.ModelStats),
        (models.StatsResult, tserve_pb2.StatsResponse),
    ],
    ids=lambda cls: cls.__name__,
)
def test_status_proto_matches_pydantic(model_cls, message_cls):
    proto_fields = message_cls.DESCRIPTOR.fields_by_name

    assert set(proto_fields) == set(model_cls.model_fields)
    for name, field in model_cls.model_fields.items():
        if types.NoneType in getattr(field.annotation, "__args__", ()):
            assert proto_fields[name].has_presence, f"{name} needs `optional`"
