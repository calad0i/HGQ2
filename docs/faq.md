# Frequently asked questions

## When should I use HGQ2?

Use HGQ2 when the precision of individual weights or activations (groups) affects the cost of deploying your network. The training loss can penalize effective bit operations (EBOPs), so you can compare validation accuracy against an estimate of hardware cost. The [HGQ paper](https://arxiv.org/abs/2405.00645) describes the method and its evaluation.

## Which backend is fastest?

Usually JAX, though you may want to measure the model on the device you intend to use. JAX, TensorFlow, and Torch all offer compiled training paths now (torch still needs workarounds). See [project status](status.md) for backend details.

## Why do I see a Torch warning when I import HGQ?

HGQ hooks the Keras Torch trainer for the entire process, including standard Keras models. Set `HGQ_DISABLE_TORCH_COMPILE=1` before import to keep native Keras behavior. To retain the hook and silence its warning, set `HGQ_SILENCE_TORCH_COMPILE_WARNING=1`. See [PyTorch compilation](torch.md) for per-model settings and debugging.

## Why did accuracy and EBOPs collapse together?

1. Reduce `beta0` in `LayerConfigScope` to weaken the hardware cost penalty.
2. Increase the initial width with `b0` for KBI or `f0` for KIF. Check `i0` if values saturate.
3. Check the bit-width regularizers in the quantizer configuration.
4. Build a fresh model inside `QuantizerConfigScope(default_q_type="dummy")` to isolate quantization effects. Compare with the same preprocessing, initialization and optimizer.

## Can I reuse a QKeras model?

HGQ2 cannot load models serialized by original QKeras. HGQ2 ships its own [QKeras compatibility layer](qkeras.md) in **alpha** for testing and development only.

## How do I cite or contribute to HGQ2?

See the [repository](https://github.com/calad0i/HGQ2) for the LGPLv3 license, citation entries and issue tracker. You can also ask questions in `#hgq2` on the [FastML Slack workspace](https://fastml.slack.com/).
