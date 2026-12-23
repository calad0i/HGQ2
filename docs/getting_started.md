# Getting started with HGQ2

HGQ2 trains a model's weights and bit widths together. This example trains a small MNIST classifier, monitors its estimated hardware cost, calibrates its activation ranges and generates Verilog with Alkaid. Start with the [installation guide](install.md) to select a Keras backend.

## Build a classifier

Use `QConv2D` and `QDense` where the model should learn quantized kernels. A stride of two in the first convolution keeps the feature maps small so the example converts quickly. Ordinary Keras layers handle reshaping and pooling. Configuration scopes apply while layers are created.

```python
import keras
import numpy as np

from hgq.config import LayerConfigScope, QuantizerConfigScope
from hgq.layers import QConv2D, QDense
from hgq.utils import trace_minmax
from hgq.utils.sugar import FreeEBOPs

with (
    QuantizerConfigScope(place='weight', default_q_type='kbi', overflow_mode='SAT_SYM'),
    QuantizerConfigScope(place='datalane', default_q_type='kif', overflow_mode='WRAP'),
    LayerConfigScope(enable_ebops=True, beta0=1e-5),
):
    model = keras.Sequential(
        [
            keras.Input((28, 28)),
            keras.layers.Reshape((28, 28, 1)),
            QConv2D(4, 3, strides=2, activation='relu'),
            keras.layers.MaxPooling2D(2),
            QConv2D(8, 3, activation='relu'),
            keras.layers.MaxPooling2D(2),
            keras.layers.Flatten(),
            QDense(10),
        ]
    )

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy'],
)
```

The ten outputs are logits (one should use `from_logits=True` in general when possible). On Torch, this call uses the [default compilation path](torch.md). For debugging run, pass `jit_compile=False` to `model.compile`.

## Train and monitor hardware cost

The effective bit-operation count (EBOPs) estimates the cost of quantized operations. `beta0` sets the initial weight of the EBOP penalty in the training loss. The `FreeEBOPs` callback records the current estimate at the end of each epoch. It leaves the penalty weight unchanged.

```python
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

history = model.fit(
    x_train,
    y_train,
    batch_size=128,
    epochs=15,
    validation_split=0.1,
    callbacks=[FreeEBOPs()],
    verbose=2,
)
print(history.history['ebops'][-1])
```

Compare validation accuracy and EBOPs together. If both fall sharply early in training, try a smaller `beta0` or wider initial quantizers. See the [FAQ](faq.md) for ways to isolate the cause.

## Calibrate and save

For activations using `WRAP`, run `trace_minmax` after training and before saving or converting the model. It updates the integer widths and signs using representative inputs. Use the same preprocessing as inference and include examples near the expected extremes.

```python
calibration = x_train[:4096]
ebops = trace_minmax(model, calibration, verbose=1)
print('Calibrated EBOPs', ebops)
print(model.evaluate(x_test, y_test, return_dict=True))
model.save('mnist.keras')
```

By default, tracing resets the tracked ranges. Pass `reset=False` to extend existing ranges with another calibration batch.

## Hardware conversion

[Install Alkaid](install.md#optional-conversion-tools) in the training environment. Its Keras tracer automatically loads HGQ2’s layer handlers. Trace the calibrated classifier, then run the resulting hardware model on the same images as Keras.

```python
from alkaid.converter import trace_model
from alkaid.trace import trace

inputs, outputs = trace_model(model)
design = trace(inputs, outputs)

reference = model.predict(x_test, batch_size=5000, verbose=0)
converted = design.predict(x_test)
print('Maximum absolute error', np.max(np.abs(reference - converted)))
print('Different predictions', np.count_nonzero(reference.argmax(1) != converted.argmax(1)))
```

Check both the logits and the predicted classes. Investigate mismatches before generating the Verilog project in `mnist_rtl`.

```python
from alkaid.codegen import RTLModel

rtl = RTLModel(design, 'mnist_rtl', flavor='verilog', latency_cutoff=5)
rtl.write()
```

See the [Alkaid guide](https://calad0i.github.io/alkaid) for simulation, pipelining and hardware targets. The [small jet tagger](https://github.com/calad0i/HGQ2/blob/master/example/small_jet_tagger.ipynb) applies the same workflow to a dense classifier.

## Choose quantizer settings

| Setting | Meaning                                                                                       |
| ------- | --------------------------------------------------------------------------------------------- |
| `kif`   | Tracks sign, integer and fractional bits. The default for activation data lanes.              |
| `kbi`   | Tracks sign, non-sign bit width and integer bits. The default for weights, biases and tables. |
| `float` | Minifloat training. No really supported by the backends for now...                            |
| `dummy` | Bypasses quantization for debugging.                                                          |

`default_q_type` selects which quantizer to create. `q_type` filters which quantizer configurations a scope changes. `place` selects weights, biases, activation data lanes or tables. Inner scopes override outer settings. To override a single layer, pass a `QuantizerConfig` to `iq_conf`, `kq_conf` or `bq_conf`.

```python
from hgq.config import QuantizerConfig

kernel = QuantizerConfig('kbi', 'weight', b0=6, i0=2)
projection = QDense(16, kq_conf=kernel)
```

The default KBI integer constraint is `[-24, 24]`. For fixed-point quantizers, `null_xgrad_on_zero_width=True` zeros the input gradient where the total width is zero or negative. This option has no effect on trainable WRAP quantizers during training.

## Share bit widths across axes

Choose one axis convention. `heterogeneous_axis` lists axes along which the parameters may vary. `homogeneous_axis` lists axes along which they are shared.

```python
# One set of bit widths per output channel of the dense kernel.
with QuantizerConfigScope(place='weight', heterogeneous_axis=(-1,)):
    per_channel = QDense(16)

# Independent weights, with activation widths shared across the batch.
with (
    QuantizerConfigScope(place='weight', homogeneous_axis=()),
    QuantizerConfigScope(place='datalane', homogeneous_axis=(0,)),
):
    per_weight = QDense(16)
```

For custom sharing rules, supply a `bw_mapper` implementing `BitwidthMapperBase`. The default implementation is `hgq.quantizer.internal.DefaultBitwidthMapper`.
