# UV / Pip

Python >= 3.12. Install TServe from PyPI with [uv](https://docs.astral.sh/uv/) or pip, then start `tserve`. Editable installs from a clone stay on [From source](source.md).

## Install

=== "uv"

    ```bash
    uv pip install "tserve[server,hub]"
    ```

=== "pip"

    ```bash
    pip install "tserve[server,hub]"
    ```

`server` is enough to serve `naive` (a test baseline). The `hub` extra above covers Chronos Bolt/T5, TTM, and TimesFM 2.x. Do not add `client` on a machine that only serves.

A live pytorch-forecasting model needs `tserve[server,pytorch-forecasting]`. That extra has no Docker tag. How to pass the object: [Live objects](live-objects.md#pytorch-forecasting).

## Dependencies

--8<-- "includes/model-dependencies.md"

Replace `hub` in the install above with another extra from the table. `full` is the union extra. `all-extras` is a pip convenience for `client,server,full` and is not a Docker tag. Each extra's command and models: [catalog](../models/index.md#start-a-server).

A CPU build of torch: [CPU-only install](#cpu-only-install).

## CPU-only install

Family extras pull `torch`. Pick the CPU build for your OS on the [PyTorch install page](https://pytorch.org/get-started/locally/), install it, then install TServe as above. If a later install replaces that build, run the PyTorch command again.

Swap `hub` for any other family extra from [Dependencies](#dependencies). A GPU host can also use a `*-gpu` image: [GPU images](docker.md#gpu-images).

--8<-- "includes/serve.md"

## Next

- [From source](source.md) — editable install from a clone
- [Live objects](live-objects.md) — Python can also serve estimators you configured in the session
- [Craft specs](craft-specs.md) — load a sktime craft spec as `(id, spec)` or CLI `id=spec`
- [Models from a directory](models-dir.md) — serve saved sktime `.zip` files
- [Dashboard](dashboard.md) — the console at [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
