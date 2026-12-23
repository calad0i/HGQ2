# PyTorch compilation

On the Torch backend, importing `hgq` hooks the Keras trainer for **all models in the process** for dynamo compilation. HGQ uses `torch.compile` for training, evaluation and prediction. The hook requires PyTorch 2.12 or newer for compilation. With dynamo compilation in force, training & inference performance roughly matches XLA compiled JAX on nvidia gpus.


```{warning}
Torch compilation uses hooks and patches to workaround many issues upstream. Tested on `torch==2.15.0`, may break on other versions. Use JAX if possible.
```

## Configure before importing HGQ2

| Effect                                     | Flag                                  |
| ------------------------------------------ | ------------------------------------- |
| HGQ compilation with an import warning     | Leave both variables unset            |
| HGQ compilation without the import warning | `HGQ_SILENCE_TORCH_COMPILE_WARNING=1` |
| Native Keras Torch behavior                | `HGQ_DISABLE_TORCH_COMPILE=1`         |

For example, to keep native Keras behavior for an entire run, launch your script with

```bash
KERAS_BACKEND=torch HGQ_DISABLE_TORCH_COMPILE=1 python train.py
```

The opt-out skips the hook and the warning.

## Compilation mode control

With the hook enabled, the following example uses TorchInductor in its default mode.

```python
import os

os.environ['KERAS_BACKEND'] = 'torch'

import keras
from hgq.layers import QDense

model = keras.Sequential([keras.Input((8,)), QDense(4)])
model.compile(optimizer='adam', loss='mse')
```

Pass `jit_compile` to `model.compile()` to change how Keras builds its step functions.

| `jit_compile`                                                           | effect                            |
| ----------------------------------------------------------------------- | --------------------------------- |
| Omitted, `"auto"`, `True` or `"default"`                                | TorchInductor in default mode     |
| `False`                                                                 | Skip compilation                  |
| `"reduce-overhead"`, `"max-autotune"` or `"max-autotune-no-cudagraphs"` | Use the named TorchInductor mode  |
| A registered backend such as `"eager"` or `"aot_eager"`                 | Run TorchDynamo with that backend |

Keras can disable compilation for unsupported models or execution settings, like with `run_eagerly=True`. The hook wraps the Keras step functions used by `fit`, `evaluate`, `predict` and their batch variants. A direct call such as `model(x)` bypasses those steps.
