# Installation

Choose how you want to run the TServe server. **Docker is the fastest and recommended way**: each image already contains the dependencies for its model family, and separate CPU and GPU tags remove any torch setup work.

## Docker

Install [Docker Desktop](https://docs.docker.com/desktop/) on macOS or Windows, or [Docker Engine](https://docs.docker.com/engine/install/) on Linux.

Pull the `hub` image, which supports Chronos Bolt/T5, TTM, and TimesFM 2.x:

=== "CPU"

    ```bash
    docker pull sktime/tserve:hub
    ```

=== "GPU"

    NVIDIA hosts need the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) and `--gpus all` at runtime:

    ```bash
    docker pull sktime/tserve:hub-gpu
    ```

Other model families use different image tags. Choose the model first, then use its tag from the [model catalog](models/index.md#dependencies). Every CPU tag has a `-gpu` variant. For Hugging Face tokens, cache volumes, and all Docker options, see [Docker](server/docker.md).

## UV / Pip

TServe requires Python 3.12 or newer. Install the `server` extra and the extra for the model family you need. The examples below install the `hub` family. A CPU build of torch: [CPU-only install](server/pip.md#cpu-only-install).

=== "uv"

    Install [uv](https://docs.astral.sh/uv/getting-started/installation/), create a virtual environment, and install TServe:

    ```bash
    uv venv
    ```

    ```bash
    uv pip install "tserve[server,hub]"
    ```

=== "pip"

    Create a [virtual environment](https://docs.python.org/3/library/venv.html), activate it, and install TServe:

    === "macOS / Linux"

        ```bash
        python -m venv .venv
        source .venv/bin/activate
        ```

    === "Windows PowerShell"

        ```powershell
        py -m venv .venv
        .venv\Scripts\Activate.ps1
        ```

    ```bash
    python -m pip install "tserve[server,hub]"
    ```

The `server` extra alone supports the `naive` test baseline. Replace `hub` with another [family extra](models/index.md#dependencies), or use `full` for every family. A live pytorch-forecasting model needs `tserve[server,pytorch-forecasting]`; that extra has no Docker tag. See [Live objects](server/live-objects.md#pytorch-forecasting).

## From source

Use a source install when developing TServe or testing unreleased changes. The [From source](server/source.md) guide covers cloning the repository, editable installs, and dependency extras.

## Next

Continue to the [Quick start](quick-start.md) to launch the server and send your first prediction.
