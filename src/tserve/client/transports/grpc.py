"""gRPC transport for the ``tserve.v1.TServe`` service.

Mirrors ``HttpTransport``: the same ``(metadata, files)`` wire pair goes
out as a ``PredictRequest`` and comes back from a ``PredictResponse``.
Not exported from ``tserve.client.transports``, so HTTP-only installs do
not need ``grpcio``; import it from this module.
"""

from collections.abc import Callable

import grpc
from google.protobuf.message import Message

from tserve.client.transports.base import BaseTransport
from tserve.grpc import tserve_pb2, tserve_pb2_grpc
from tserve.grpc.mapping import request_to_proto, response_from_proto, result_from_proto
from tserve.types import HealthResult, ModelsResult, StatsResult

# gRPC defaults to 4 MB, too small for long Arrow ``past`` frames.
MAX_MESSAGE_BYTES = 64 * 1024 * 1024


class GrpcTransport(BaseTransport):
    """gRPC transport for the TServe ``Predict`` / status RPCs.

    Parameters
    ----------
    target : str
        Server address as ``host:port``, e.g. ``"127.0.0.1:50051"``
        (no scheme). Ignored when ``channel`` is given.
    timeout : float, default 60.0
        Per-call deadline in seconds.
    channel : grpc.Channel or None, default None
        Optional prebuilt channel. When omitted, opens an insecure
        channel to ``target`` with ``max_message_bytes`` limits. An
        injected channel is not closed by ``close``.
    max_message_bytes : int, default 64 MB
        Send and receive limit for a newly opened channel.

    Notes
    -----
    Any ``grpc.RpcError`` raises ``RuntimeError`` with the server's
    details, the same contract as ``HttpTransport``. The original
    error is kept as ``__cause__``.

    Examples
    --------
    >>> from tserve.client import Client
    >>> from tserve.client.transports.grpc import GrpcTransport
    >>> transport = GrpcTransport("127.0.0.1:50051")
    >>> with Client("http://127.0.0.1:8000", transport=transport) as client:
    ...     client.health()
    """

    def __init__(
        self,
        target: str,
        *,
        timeout: float = 60.0,
        channel: grpc.Channel | None = None,
        max_message_bytes: int = MAX_MESSAGE_BYTES,
    ) -> None:
        """Construct a transport. See ``GrpcTransport`` for parameters."""
        self._timeout = timeout
        self._owns_channel = channel is None
        self._channel = channel or grpc.insecure_channel(
            target,
            options=[
                ("grpc.max_send_message_length", max_message_bytes),
                ("grpc.max_receive_message_length", max_message_bytes),
            ],
        )
        self._stub = tserve_pb2_grpc.TServeStub(self._channel)

    def predict(
        self, metadata: dict, bytes_encoded: dict[str, bytes]
    ) -> tuple[dict, dict[str, bytes]]:
        """Call ``Predict`` and return the response wire pair.

        Raises
        ------
        RuntimeError
            If the RPC fails (bad request, unreachable server, deadline).
        """
        msg = self._call(self._stub.Predict, request_to_proto(metadata, bytes_encoded))
        return response_from_proto(msg)

    def health(self) -> HealthResult:
        """Call ``Health`` and validate it as ``HealthResult``."""
        msg = self._call(self._stub.Health, tserve_pb2.HealthRequest())
        return result_from_proto(msg, HealthResult)

    def models(self) -> ModelsResult:
        """Call ``Models`` and validate it as ``ModelsResult`` (loaded only)."""
        msg = self._call(self._stub.Models, tserve_pb2.ModelsRequest())
        return result_from_proto(msg, ModelsResult)

    def stats(self) -> StatsResult:
        """Call ``Stats`` and validate it as ``StatsResult``."""
        msg = self._call(self._stub.Stats, tserve_pb2.StatsRequest())
        return result_from_proto(msg, StatsResult)

    def close(self) -> None:
        """Close the channel if this transport opened it."""
        if self._owns_channel:
            self._channel.close()

    def _call[M: Message](self, rpc: Callable[..., M], request: Message) -> M:
        try:
            return rpc(request, timeout=self._timeout)
        except grpc.RpcError as exc:
            details = exc.details() if isinstance(exc, grpc.Call) else str(exc)
            raise RuntimeError(details) from exc
