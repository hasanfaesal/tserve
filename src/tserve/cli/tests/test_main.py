from unittest.mock import MagicMock, patch

import pytest

from tserve import __version__
from tserve.cli.main import main, parse_model


def _run(argv):
    server = MagicMock()
    with patch("tserve.server.Server", return_value=server) as Server:
        code = main(argv)
    return code, Server, server


def test_main():
    code, Server, server = _run([])

    assert code == 0
    Server.assert_called_once_with(
        model=[],
        models_dir=None,
        host="127.0.0.1",
        port=8000,
        grpc_port=None,
        log_level="info",
    )
    server.run.assert_called_once()


def test_main_forwards_flags():
    _, Server, _ = _run(
        [
            "naive",
            "chronos_2",
            "--models-dir",
            "/models",
            "--host",
            "0.0.0.0",
            "--port",
            "9000",
            "--grpc-port",
            "50051",
            "--log-level",
            "debug",
        ]
    )

    Server.assert_called_once_with(
        model=["naive", "chronos_2"],
        models_dir="/models",
        host="0.0.0.0",
        port=9000,
        grpc_port=50051,
        log_level="debug",
    )


def test_main_parses_craft_token():
    _, Server, _ = _run(
        [
            "naive",
            'drift=NaiveForecaster(strategy="drift")',
        ]
    )

    Server.assert_called_once_with(
        model=["naive", ("drift", 'NaiveForecaster(strategy="drift")')],
        models_dir=None,
        host="127.0.0.1",
        port=8000,
        grpc_port=None,
        log_level="info",
    )


def test_main_positional_models():
    _, Server, _ = _run(["naive", "chronos_2"])

    Server.assert_called_once_with(
        model=["naive", "chronos_2"],
        models_dir=None,
        host="127.0.0.1",
        port=8000,
        grpc_port=None,
        log_level="info",
    )


def test_parse_model():
    assert parse_model(["naive", "chronos_2"]) == ["naive", "chronos_2"]
    assert parse_model(
        ['ttm-local=TinyTimeMixerForecaster(model_path="x", revision="a=b")']
    ) == [("ttm-local", 'TinyTimeMixerForecaster(model_path="x", revision="a=b")')]


@pytest.mark.parametrize(
    ("tokens", "match"),
    [
        pytest.param(["NaiveForecaster()"], "id=spec", id="bare_spec"),
        pytest.param(["=NaiveForecaster()"], "empty id", id="empty_id"),
        pytest.param(["mine="], "empty craft spec", id="empty_spec"),
    ],
)
def test_parse_model_rejects(tokens, match):
    with pytest.raises(ValueError, match=match):
        parse_model(tokens)


def test_main_version(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])

    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip() == f"tserve {__version__}"
