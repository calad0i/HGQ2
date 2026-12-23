# Project status

## Training backends

HGQ2 uses Keras 3.16 or newer with TensorFlow, JAX or PyTorch. Choose a Keras backend for training.

| Backend    | Compilation                                                                                                             |
| ---------- | ----------------------------------------------------------------------------------------------------------------------- |
| JAX        | XLA, default-on as in Keras                                                                                             |
| TensorFlow | XLA, default-on as in Keras                                                                                             |
| PyTorch    | TorchDynamo and TorchInductor, default-on for `torch>=2.12`. See [PyTorch compilation](torch.md) for modes and opt-out. |

```{warning}
Torch compilation uses hooks and patches to workaround many issues upstream. Tested on `torch==2.15.0`, may break on other versions. Use JAX if possible.
```

## Quantization

HGQ2 supports quantization-aware training with trainable bit widths. Quantization parameters can be shared across a tensor or vary along selected axes, for example by output channel.

| Format              | Parameters                                         |
| ------------------- | -------------------------------------------------- |
| Fixed point (`kbi`) | Sign, total bit width and integer width            |
| Fixed point (`kif`) | Sign, integer width and fractional width           |
| Minifloat (`float`) | Mantissa width, exponent width and exponent offset |

Use `Quantizer` as a standalone layer. `QuantizerConfigScope` and `LayerConfigScope` set defaults for quantizers and layers created within each scope.

## Layers

| Operation                      | Layers in `hgq.layers`                                                                            |
| ------------------------------ | ------------------------------------------------------------------------------------------------- |
| Dense and convolution          | `QDense`, `QEinsumDense`, `QConv1D`, `QConv2D`, `QConv3D`                                         |
| Batch normalization            | `QBatchNormalization`, `QBatchNormDense`, `QEinsumDenseBatchnorm`                                 |
| Elementwise arithmetic         | `QAdd`, `QSubtract`, `QMultiply`, `QMaximum`, `QMinimum`                                          |
| Tensor products and reductions | `QDot`, `QEinsum`, `QSum`, `QMeanPow2`, `QAveragePow2`                                            |
| Pooling                        | Max and average pooling in 1D, 2D and 3D, with local and global variants                          |
| Activations                    | `QUnaryFunctionLUT`, `QAffinedUnaryFunctionLUT`, `QSoftmax`                                       |
| Attention                      | `QMultiHeadAttention`, `QLinformerAttention`                                                      |
| Table-based layers             | `QDenseT`, `QEinsumDenseT`, `QConvT1D`, `QConvT2D`,`QMultiHeadAttentionT`, `QLinformerAttentionT` |
| Recurrent                      | `QSimpleRNN`, `QGRU`                                                                              |
| Spiking                        | `QSimpleSNN`, `QSimpleSNNCell`, `QLIF`, `QLIFCell`                                                |

## Training and calibration

- `FreeEBOPs` logs the estimated effective bit operations (EBOPs) per epoch.
- `BetaScheduler` schedules the EBOP penalty weight. `BetaPID` adjusts it in response to a target EBOP count.
- `ParetoFront` saves checkpoints on the Pareto front of selected metrics, such as validation accuracy and EBOPs.
- `trace_minmax` calibrates activation ranges on representative inputs before inference or conversion.


## Hardware conversion

[Alkaid](https://calad0i.github.io/alkaid/) is the default hardware backend for HGQ2. Its Keras tracer uses the layer handlers shipped with HGQ2. The [getting-started example](getting_started.md#hardware-conversion) shows how to compare predictions and generate Verilog. `hls4ml` may also be used for certain layers and hardware targets.

- Use fixed input dimensions for the hardware design, leaving the batch size unspecified.
- Calibrate activation ranges before tracing if using WRAP activations.
- With Alkaid or hls4ml, generate the hardware design from the traced model and verify the predictions

For help, include a minimal model, package versions, backend, device, compilation mode and any converter settings in a [GitHub issue](https://github.com/calad0i/HGQ2/issues).
