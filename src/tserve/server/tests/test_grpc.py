import pytest

pytest.importorskip("grpc")

import grpc
import narwhals as nw
import pandas as pd

from tserve.grpc import tserve_pb2, tserve_pb2_grpc
from tserve.grpc.mapping import (
    request_to_proto,
    response_from_proto,
    result_from_proto,
)
from tserve.runtime.bootstrap import bootstrap
from tserve.server.grpc import build_grpc_server
from tserve.types.converters import (
    coerce_request,
    decode_response,
    encode_request,
)
from tserve.types.models import (
    CoercedPredictRequest,
    HealthResult,
    ModelsResult,
    PredictRequest,
    StatsResult,
)


@pytest.fixture(scope="module")
def runtime():
    return bootstrap(["naive"])


@pytest.fixture(scope="module")
def stub(runtime):
    server, port = build_grpc_server(runtime, "127.0.0.1", 0)
    server.start()
    with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
        yield tserve_pb2_grpc.TServeStub(channel)
    server.stop(grace=None)


def _proto(request: CoercedPredictRequest) -> tserve_pb2.PredictRequest:
    return request_to_proto(*encode_request(request))


def _small_request() -> CoercedPredictRequest:
    return coerce_request(
        PredictRequest.model_validate(
            {
                "past": {
                    "timestamp": ["2024-01-01", "2024-01-02", "2024-01-03"],
                    "sales": [1.0, 2.0, 3.0],
                },
                "time": "timestamp",
                "target": ["sales"],
                "fh": 2,
            }
        )
    )


def test_predict_returns_forecast(stub):
    msg = stub.Predict(_proto(_small_request()))
    response = decode_response(*response_from_proto(msg))

    assert response.model == "naive"
    assert response.request_id
    assert response.predictions.shape[0] == 2


def test_predict_failure_is_invalid_argument_with_request_id(stub):
    msg = _proto(_small_request())
    msg.fh = 0

    with pytest.raises(grpc.RpcError) as info:
        stub.Predict(msg)

    error = info.value
    assert isinstance(error, grpc.Call)
    assert error.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "fh" in error.details()
    assert dict(error.trailing_metadata())["request-id"]


def test_predict_accepts_message_over_grpc_default_limit(stub):
    n = 400_000
    past = pd.DataFrame(
        {
            "timestamp": pd.date_range("2000-01-01", periods=n, freq="h"),
            "sales": [float(i) for i in range(n)],
        }
    )
    msg = _proto(
        CoercedPredictRequest(
            past=nw.from_native(past), time="timestamp", target=["sales"], fh=1
        )
    )
    assert msg.ByteSize() > 4 * 1024 * 1024

    stub.Predict(msg)


def test_health(stub):
    msg = stub.Health(tserve_pb2.HealthRequest())

    assert not msg.HasField("error")
    assert result_from_proto(msg, HealthResult) == HealthResult(status="ok")


def test_models(stub, runtime):
    result = result_from_proto(stub.Models(tserve_pb2.ModelsRequest()), ModelsResult)

    assert result == runtime.loaded_models()
    assert "naive" in [model.id for model in result.models]


def test_stats_counts_grpc_predict(stub):
    def naive_total():
        msg = stub.Stats(tserve_pb2.StatsRequest())
        return result_from_proto(msg, StatsResult).models["naive"].requests.total

    before = naive_total()
    stub.Predict(_proto(_small_request()))

    assert naive_total() == before + 1


def test_port_in_use_fails(runtime):
    server, port = build_grpc_server(runtime, "127.0.0.1", 0)
    server.start()
    try:
        with pytest.raises(RuntimeError, match="Failed to bind"):
            build_grpc_server(runtime, "127.0.0.1", port)
    finally:
        server.stop(grace=None)
