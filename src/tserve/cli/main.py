"""argparse CLI for ``tserve``.

Builds a ``Server`` from flags and calls ``run``. Returns 0 on
normal exit and on ``KeyboardInterrupt``.
"""

import argparse
from pathlib import Path
from typing import Any

from tserve import __version__


def parse_model(tokens: list[str]) -> list[str | Path | tuple[str, Any]]:
    """Turn leftover positional tokens into ``Server`` ``model`` items.

    A token without ``=`` is a registry id (or ``--models-dir`` stem).
    A token with ``=`` is split on the first ``=`` into ``(id, spec)``.
    Specs may contain further ``=`` (constructor kwargs).

    Parameters
    ----------
    tokens : list of str
        Raw leftover positional ids.

    Returns
    -------
    list of str or (str, str)
        Registry ids and craft ``(id, spec)`` pairs.

    Raises
    ------
    ValueError
        Empty id or spec after ``=``, or a token that looks like a
        craft spec but has no ``id=`` prefix.
    """
    items: list[str | Path | tuple[str, Any]] = []
    for token in tokens:
        if "=" not in token:
            if "(" in token:
                raise ValueError(
                    f"unknown model {token!r}; wrap a craft spec as id=spec,"
                    " e.g. 'my-model=NaiveForecaster()'."
                )
            items.append(token)
            continue

        model_id, spec = token.split("=", 1)
        model_id = model_id.strip()
        spec = spec.strip()
        if not model_id:
            raise ValueError("model craft entry has an empty id")
        if not spec:
            raise ValueError(f"model entry {model_id!r} has an empty craft spec")
        items.append((model_id, spec))
    return items


def _build_parser() -> argparse.ArgumentParser:
    """Build the ``tserve`` parser.

    Flags: leftover positional ids (extra catalog ids or ``id=spec``
    craft tokens; ``naive`` is always loaded as a test baseline),
    ``--models-dir`` (rewrites matching stems to paths; does not
    auto-load the directory), ``--host`` (default ``127.0.0.1``),
    ``--port`` (default 8000), ``--grpc-port`` (default off; needs
    the ``grpc`` extra), ``--log-level`` (default ``info``;
    ``debug``, ``info``, ``warning``, ``error``, or ``critical``).

    Returns
    -------
    argparse.ArgumentParser
        Parser with ``prog="tserve"``.
    """
    parser = argparse.ArgumentParser(prog="tserve", allow_abbrev=False)
    parser.add_argument(
        "--version",
        action="version",
        version=f"tserve {__version__}",
    )
    parser.add_argument(
        "--models-dir",
        dest="models_dir",
        default=None,
        help="directory of models to load (default: none)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--grpc-port",
        dest="grpc_port",
        type=int,
        default=None,
        help="also serve gRPC on this port (needs tserve[grpc]; default: off)",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        dest="log_level",
        choices=["debug", "info", "warning", "error", "critical"],
        help="TServe and uvicorn verbosity (default: info)",
    )
    parser.add_argument(
        "positional_model",
        nargs="*",
        metavar="MODEL",
        help="extra catalog models or id=craft-spec",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse argv, construct ``Server``, and run it.

    ``KeyboardInterrupt`` from ``server.run`` returns 0.

    Parameters
    ----------
    argv : list of str, optional
        Arguments for ``parse_args``. ``None`` uses ``sys.argv``.

    Returns
    -------
    int
        Always ``0`` on return. ``parser.error`` exits via
        ``SystemExit`` instead of returning.

    Raises
    ------
    SystemExit
        From ``ArgumentParser.error`` or argparse usage errors.
    ValueError
        If positional tokens are malformed (empty ``id=spec``,
        a bare craft spec), or ``Server`` / ``bootstrap`` reject a
        load spec (duplicate id, unknown registry id, non-zip path,
        unknown executor).
    TypeError
        If a model object is not a sktime ``BaseForecaster``.
    ImportError
        If the executor extra is not installed, or ``--grpc-port``
        is set without the ``grpc`` extra.

    See Also
    --------
    tserve.server.serve.Server
        Constructed from leftover positionals, ``--models-dir``,
        ``--host``, ``--port``, ``--grpc-port``, and ``--log-level``.
    [Install and serve](../server/index.md)
        Install server and model-family dependencies.
    [Models catalog](../models/index.md)
        Registry ids accepted as leftover positionals.
    [Docker](../server/docker.md)
        Container entrypoint.
    [Startup errors](../reference/errors.md#startup)
        Failures that occur before uvicorn binds the port.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    from tserve.server import Server

    server = Server(
        model=parse_model(args.positional_model),
        models_dir=args.models_dir,
        host=args.host,
        port=args.port,
        grpc_port=args.grpc_port,
        log_level=args.log_level,
    )
    try:
        server.run()
    except KeyboardInterrupt:
        return 0
    return 0
