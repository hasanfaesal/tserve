"""gRPC ``tserve.v1.TServe`` servicer.

``Predict`` mirrors ``POST /predict/bytes``: ``request_from_proto`` →
``decode_request`` → ``scheduler.run`` → ``encode_response`` →
``response_to_proto``. Failures abort with ``INVALID_ARGUMENT`` and
``str(exc)`` (HTTP 400 parity); ``request-id`` is sent in trailing
metadata on every call.

``Health`` / ``Models`` / ``Stats`` build the same pydantic results as
``GET /health`` / ``/models`` / ``/stats`` and map them with
``result_to_proto``.
"""

import uuid
from concurrent.futures import ThreadPoolExecutor

import grpc

from tserve.grpc import tserve_pb2, tserve_pb2_grpc
from tserve.grpc.mapping import (
    request_from_proto,
    response_to_proto,
    result_to_proto,
)
from tserve.runtime.bootstrap import Runtime
from tserve.types import HealthResult, StatsResult
from tserve.types.converters import decode_request, encode_response

# gRPC defaults to 4 MB, too small for long Arrow ``past`` frames.
MAX_MESSAGE_BYTES = 64 * 1024 * 1024


class _Servicer(tserve_pb2_grpc.TServeServicer):
    def __init__(self, runtime: Runtime) -> None:
        self.runtime = runtime

    def Predict(
        self, request: tserve_pb2.PredictRequest, context: grpc.ServicerContext
    ) -> tserve_pb2.PredictResponse:
        request_id = str(uuid.uuid4())
        context.set_trailing_metadata((("request-id", request_id),))
        try:
            response = self.runtime.scheduler.run(
                decode_request(*request_from_proto(request))
            )
        except Exception as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        response.request_id = request_id
        return response_to_proto(*encode_response(response))

    def Health(
        self, request: tserve_pb2.HealthRequest, context: grpc.ServicerContext
    ) -> tserve_pb2.HealthResponse:
        return result_to_proto(HealthResult(status="ok"), tserve_pb2.HealthResponse)

    def Models(
        self, request: tserve_pb2.ModelsRequest, context: grpc.ServicerContext
    ) -> tserve_pb2.ModelsResponse:
        return result_to_proto(self.runtime.loaded_models(), tserve_pb2.ModelsResponse)

    def Stats(
        self, request: tserve_pb2.StatsRequest, context: grpc.ServicerContext
    ) -> tserve_pb2.StatsResponse:
        return result_to_proto(
            StatsResult.model_validate(self.runtime.stats.snapshot()),
            tserve_pb2.StatsResponse,
        )


def build_grpc_server(
    runtime: Runtime, host: str, port: int
) -> tuple[grpc.Server, int]:
    """Build an unstarted gRPC server bound to ``host:port``.

    Parameters
    ----------
    runtime : Runtime
        Shared with the HTTP app, so models load once.
    host : str
        Bind address.
    port : int
        Bind port; ``0`` lets the OS pick one.

    Returns
    -------
    server : grpc.Server
        Call ``start()`` / ``stop(grace)``.
    port : int
        The bound port (useful when ``port=0``).
    """
    server = grpc.server(
        ThreadPoolExecutor(),
        options=[
            ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
            ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
            # gRPC enables SO_REUSEPORT on Linux, so a busy port would bind silently.
            ("grpc.so_reuseport", 0),
        ],
    )
    tserve_pb2_grpc.add_TServeServicer_to_server(_Servicer(runtime), server)
    address = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    bound_port = server.add_insecure_port(address)
    return server, bound_port
