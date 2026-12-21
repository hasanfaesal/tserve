# gRPC

TServe can serve the same loaded models over gRPC (`tserve.v1.TServe`) alongside HTTP. It is opt-in and uses a separate `grpc` extra (`grpcio` and `protobuf`), so HTTP-only installs stay unchanged.

## Install

Add the `grpc` extra on whichever side uses it:

=== "uv"

    ```bash
    uv pip install "tserve[server,grpc]"
    uv pip install "tserve[client,grpc]"
    ```

=== "pip"

    ```bash
    pip install "tserve[server,grpc]"
    pip install "tserve[client,grpc]"
    ```

Neither `server` nor `client` pulls in `grpcio`. Docker images do not install the `grpc` extra yet.

## Start the server

Pass `--grpc-port` on the CLI (or `grpc_port=` to [`Server`][tserve.server.serve.Server]):

```bash
tserve --grpc-port 50051
```

Both transports share one `Runtime`, so models load once and `/stats` counts requests from both HTTP and gRPC. Startup logs the bound gRPC address (`gRPC  127.0.0.1:50051`, or the OS-chosen port when `--grpc-port 0`).

If `--grpc-port` or `grpc_port` is set without `tserve[grpc]`, `Server` raises `ImportError` before any model loads.

gRPC starts before uvicorn and stops with a 5-second grace period when uvicorn exits (including `Ctrl+C`).

## Call from Python

Import [`GrpcTransport`][tserve.client.transports.grpc.GrpcTransport] from `tserve.client.transports.grpc` and pass it explicitly to [`Client`][tserve.client.client.Client]:

```python
from tserve.client import Client
from tserve.client.transports.grpc import GrpcTransport

past = {
    "timestamp": ["2024-01-01", "2024-01-02", "2024-01-03"],
    "sales": [120, 135, 128],
}

transport = GrpcTransport("127.0.0.1:50051", timeout=60.0)
with Client("http://127.0.0.1:8000", transport=transport) as client:
    print(client.health())
    result = client.predict(
        past=past,
        time="timestamp",
        target=["sales"],
        fh=3,
        model="naive",
    )

print(result.predictions)
```

`GrpcTransport` is not re-exported from `tserve.client.transports`, so HTTP-only installs do not import `grpcio`.

- `url` on `Client` is ignored when `transport` is given (`Client` does not parse `grpc://` URLs).
- `target` is `host:port` with no scheme.
- `timeout` (default `60.0` s) and `max_message_bytes` (default 64 MB) are set on `GrpcTransport`.
- Passing a prebuilt `channel=` uses it instead of opening one, and `close()` leaves an injected channel open.

## Contract

The source of truth is `src/tserve/grpc/tserve.proto` (package `tserve.v1`, service `TServe`). All four RPCs are unary:

| RPC | HTTP counterpart |
| --- | --- |
| `Predict` | `POST /predict/bytes` |
| `Health` | `GET /health` |
| `Models` | `GET /models` |
| `Stats` | `GET /stats` |

`Predict` mirrors `POST /predict/bytes`, not JSON `POST /predict`: the client resolves `time` and `target`, and sends tables as Arrow IPC streams inside `bytes` fields.

Because proto3 cannot distinguish an unset scalar or repeated field from its default value:

| proto3 field | server behavior |
| --- | --- |
| empty `model` | omitted so the default `"naive"` applies |
| empty `quantiles` | treated as `None` (no quantiles) |
| `fh = 0` (unset) | fails existing `fh > 0` validation |
| unset or empty `future` / `static` | skipped, same as `POST /predict/bytes` |

## Errors and metadata

Predict failures abort with `INVALID_ARGUMENT` and `str(exc)` (parity with HTTP 400). Every `Predict` call sends `request-id` in trailing metadata.

[`GrpcTransport`][tserve.client.transports.grpc.GrpcTransport] converts any `grpc.RpcError` into `RuntimeError` with the server's `details()` message (keeping the original error on `__cause__`), matching `HttpTransport`. See [Errors](../reference/errors.md).

## Call with `grpcurl`

Server reflection is not enabled, so pass the `.proto` file:

```bash
grpcurl -plaintext -import-path src -proto tserve/grpc/tserve.proto \
  127.0.0.1:50051 tserve.v1.TServe/Health
```

## Limits and current scope

- **Insecure channel only** — TLS is not implemented yet.
- **64 MB message limit** — both server and `GrpcTransport` raise send and receive limits from gRPC's 4 MB default.
- **Not included yet** — streaming RPCs, `grpc.health.v1`, server reflection, `grpc://` URL selection in `Client`, and Docker image support.
