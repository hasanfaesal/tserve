import pytest

pytest.importorskip("grpc")

from fastapi.testclient import TestClient

from tserve.client import Client
from tserve.client.transports.grpc import GrpcTransport
from tserve.client.transports.http import HttpTransport
from tserve.server import Server
from tserve.server.grpc import build_grpc_server


@pytest.fixture(scope="module")
def clients():
    server = Server()
    http = Client(
        server.url,
        transport=HttpTransport(server.url, httpx_client=TestClient(server.app)),
    )
    grpc_server, port = build_grpc_server(server.runtime, "127.0.0.1", 0)
    grpc_server.start()
    grpc = Client(server.url, transport=GrpcTransport(f"127.0.0.1:{port}"))
    yield http, grpc
    grpc.close()
    http.close()
    grpc_server.stop(grace=None)


def test_grpc_and_http_return_same_forecast(clients):
    request = {
        "past": {
            "timestamp": [
                "2024-01-01",
                "2024-01-02",
                "2024-01-03",
                "2024-01-04",
                "2024-01-05",
            ],
            "sales": [120, 135, 128, 142, 138],
            "price": [9.99, 9.49, 9.99, 8.99, 9.99],
        },
        "future": {
            "timestamp": ["2024-01-06", "2024-01-07", "2024-01-08"],
            "price": [8.99, 9.99, 8.99],
        },
        "static": {"store_type": ["urban"]},
        "time": "timestamp",
        "target": ["sales"],
        "fh": 3,
        "model": "naive",
        "quantiles": [0.1, 0.5, 0.9],
    }
    http, grpc = clients

    http_result = http.predict(**request)
    grpc_result = grpc.predict(**request)

    assert http_result.model == grpc_result.model == "naive"
    assert http_result.predictions == grpc_result.predictions
    assert http_result.quantiles is not None
    assert http_result.quantiles == grpc_result.quantiles
