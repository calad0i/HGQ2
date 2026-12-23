# QKeras compatibility

```{warning}
The QKeras compatibility layer is in **alpha**. Use it only for testing and development. **Do not use it in production.** Future maintenance is not guaranteed.

For new models, including L1 trigger applications, use the [HGQ2 API](getting_started.md) directly. The compatibility layer exposes only a small subset of HGQ2.
```

[Installing HGQ2](install.md) already provides its own `qkeras` package. Do not install original QKeras alongside it. HGQ2 does not support loading models serialized by original QKeras.

HGQ2 implements a limited set of QKeras-style Python calls for building models. For example, you can create quantizer configurations directly.

```python
from qkeras import quantized_bits, quantized_relu

weights = quantized_bits(bits=4, integer=1)
activations = quantized_relu(bits=4, integer=1)
```
