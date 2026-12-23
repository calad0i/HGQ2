# Installation

HGQ2 requires Python 3.10 or newer, Keras 3.16 or newer and `quantizers>=2.1,<3`. The package installs Keras and quantizers. Choose a backend before running your model.

## Choose a backend

Run **one** of these pairs of commands in a fresh environment. The examples use a POSIX shell.

```bash
# PyTorch 2.12 or newer
python -m pip install "HGQ2[torch]"
export KERAS_BACKEND=torch
```

```bash
# JAX
python -m pip install HGQ2 jax
export KERAS_BACKEND=jax
```

```bash
# TensorFlow
python -m pip install HGQ2 tensorflow
export KERAS_BACKEND=tensorflow
```

Set `KERAS_BACKEND` before importing Keras or HGQ. On Torch, HGQ enables compilation by default and emits a warning when it installs the trainer hook. See [PyTorch compilation](torch.md) for the opt-out and warning controls.

## Install from a checkout

For development, install the checkout in editable mode. This example includes the Torch and documentation dependencies.

```bash
git clone https://github.com/calad0i/HGQ2.git
cd HGQ2
python -m pip install -e ".[torch,docs]"
```

If you already have your preferred backend, use `python -m pip install -e .` instead.

## Verify the environment

```python
from importlib.metadata import version

import keras
import hgq

print('Backend', keras.backend.backend())
for package in ('hgq2', 'keras', 'quantizers'):
    print(package, version(package))
```

If the backend is unexpected, check the environment variable and start a new Python process. Run `python -m pip check` to identify incompatible dependencies.

## Optional conversion tools

Install the converter you plan to use. The project's test dependencies specify these minimum versions.

```bash
python -m pip install "alkaid>=0.9"
python -m pip install "hls4ml>=1.4"
```

Converter support depends on the layers, shapes, hardware target and I/O mode. Check [project status](status.md) before choosing a deployment workflow.

Continue with [Getting started](getting_started.md).
