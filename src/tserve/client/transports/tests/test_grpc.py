from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("grpc")

import grpc

from tserve.client.transports.grpc import MAX_MESSAGE_BYTES, GrpcTransport
from tserve.runtime.bootstrap import bootstrap
from tserve.server.grpc import build_grpc_server
from tserve.types.converters import coerce_request, decode_response, encode_request
from tserve.types.models import HealthResult, ModelsResult, PredictRequest, StatsResult


@pytest.fixture(scope="module")
def runtime():
    return bootstrap(["naive"])


@pytest.fixture(scope="module")
def transport(runtime):
    server, port = build_grpc_server(runtime, "127.0.0.1", 0)
    server.start()
    transport = GrpcTransport(f"127.0.0.1:{port}")
    yield transport
    transport.close()
    server.stop(grace=None)


def _encoded(**kwargs):
    payload = {
        "past": {
            "timestamp": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "sales": [1.0, 2.0, 3.0],
        },
        "time": "timestamp",
        "target": ["sales"],
        "fh": 2,
    }
    payload.update(kwargs)
    return encode_request(coerce_request(PredictRequest.model_validate(payload)))


def test_predict(transport):
    metadata, files = transport.predict(*_encoded())

    assert metadata["model"] == "naive"
    assert metadata["request_id"]
    assert set(files) == {"predictions"}
    assert decode_response(metadata, files).predictions.shape[0] == 2


def test_predict_failure_raises_runtime_error(transport):
    metadata, files = _encoded()
    metadata["fh"] = 0

    with pytest.raises(RuntimeError, match="fh") as info:
        transport.predict(metadata, files)

    assert isinstance(info.value.__cause__, grpc.RpcError)


def test_status(transport, runtime):
    assert transport.health() == HealthResult(status="ok")
    assert transport.models() == runtime.loaded_models()
    assert isinstance(transport.models(), ModelsResult)
    assert "naive" in transport.stats().models
    assert isinstance(transport.stats(), StatsResult)


def test_unreachable_server_raises_runtime_error():
    transport = GrpcTransport("127.0.0.1:1", timeout=1.0)

    with pytest.raises(RuntimeError):
        transport.health()
    transport.close()


def test_opened_channel_uses_message_limit_and_is_closed():
    with patch("tserve.client.transports.grpc.grpc.insecure_channel") as open_channel:
        transport = GrpcTransport("host:1")
        transport.close()

    options = dict(open_channel.call_args.kwargs["options"])
    assert options["grpc.max_send_message_length"] == MAX_MESSAGE_BYTES
    assert options["grpc.max_receive_message_length"] == MAX_MESSAGE_BYTES
    open_channel.return_value.close.assert_called_once()


def test_injected_channel_is_not_closed():
    channel = MagicMock()

    GrpcTransport("ignored", channel=channel).close()

    channel.close.assert_not_called()
