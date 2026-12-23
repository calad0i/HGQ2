HGQ2: High Granularity Quantization 2
=============================================

[![repo](https://img.shields.io/badge/repo-github-gx)](https://github.com/calad0i/hgq2)
[![PyPI](https://img.shields.io/pypi/v/hgq2?color=green)](https://pypi.org/project/HGQ2/)
[![LGPLv3](https://img.shields.io/badge/License-LGPLv3-blue.svg)](https://www.gnu.org/licenses/lgpl-3.0.en.html)
[![Documentation](https://github.com/calad0i/HGQ2/actions/workflows/sphinx-build.yml/badge.svg)](https://calad0i.github.io/HGQ2/)

<img src="https://calad0i.github.io/HGQ2/_images/overview.svg" alt="HGQ2 Overview" width="650"/>

HGQ2 trains quantized neural networks for low-latency inference on FPGAs. It learns bit widths alongside model weights. You can give each weight or activation its own precision, or share precision across axes such as channels.

- Use Keras layers such as `QDense`, `QConv2D` and `QMultiHeadAttention` with JAX, PyTorch, or TensorFlow.
- Choose fixed-point or experimental minifloat quantization.
- Track effective bit operations (EBOPs) during training and adjust the penalty to trade accuracy against estimated hardware cost.
- Calibrate activation ranges, convert the model with Alkaid and check its predictions before generating RTL or HLS code.

## Installation

Use Python 3.10+ and choose a Keras backend. HGQ2 requires `keras>=3.16` and `quantizers>=2.1,<3`. For example, to install in a POSIX shell, run

```bash
python -m pip install "HGQ2[torch]" alkaid
export KERAS_BACKEND=torch
```

This installs PyTorch for training and [Alkaid](https://calad0i.github.io/alkaid/) for hardware conversion. For other Keras backends and development installs, see [Installation](https://calad0i.github.io/HGQ2/install.html).

## Usage

Please refer to the [documentation](https://calad0i.github.io/HGQ2/) for more details on how to use the library.

Below is a minimal example of classifier accepts 16 features and produces logits for three classes.

```python
import keras
from hgq.config import LayerConfigScope
from hgq.layers import QDense

with LayerConfigScope(enable_ebops=True, beta0=1e-5):
    model = keras.Sequential(
        [
            keras.Input((16,)),
            QDense(32, activation='relu'),
            QDense(3),
        ]
    )

model.compile(
    optimizer='adam',
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
)
```

The [getting-started guide](https://calad0i.github.io/HGQ2/getting_started.html) covers training, calibration and [hardware conversion with Alkaid](https://calad0i.github.io/HGQ2/getting_started.html#hardware-conversion). Check [project status](https://calad0i.github.io/HGQ2/status.html) for hardware limitations.

### Torch compilation

On the Torch backend, importing `hgq` hooks the Keras trainer process-wide. With PyTorch 2.12+, `model.compile()`, `jit_compile="auto"` and `jit_compile=True` use TorchInductor by default. Pass `jit_compile=False` to skip compilation for one model.

Set either variable **before importing HGQ**.

- `HGQ_DISABLE_TORCH_COMPILE=1` keeps native Keras behavior.
- `HGQ_SILENCE_TORCH_COMPILE_WARNING=1` keeps the hook and silences its warning.

See [PyTorch compilation](https://calad0i.github.io/HGQ2/torch.html) for compilation modes, warm-up costs and troubleshooting.

## Citation

If you use HGQ2 in your research, please consider citing the following paper:

```bibtex
@inproceedings{hgq,
  author = {Sun, Chang and Que, Zhiqiang and Aarrestad, Thea and Loncar, Vladimir and Ngadiuba, Jennifer and Luk, Wayne and Spiropulu, Maria},
  title = {HGQ: High Granularity Quantization for Real-time Neural Networks on FPGAs},
  year = {2026},
  isbn = {9798400720796},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  url = {https://doi.org/10.1145/3748173.3779200},
  doi = {10.1145/3748173.3779200},
  booktitle = {Proceedings of the 2026 ACM/SIGDA International Symposium on Field Programmable Gate Arrays},
  pages = {79–91},
  numpages = {13},
  keywords = {quantization-aware training, fpga, real-time inference, neural networks, hardware-software codesign, low-latency, quantization},
  location = {USA},
  series = {FPGA '26}
}
```

If LUT-based layers are used, please also cite the following paper:

```bibtex
@inproceedings{hgq-lut,
  author={Sun, Chang and Que, Zhiqiang and Zadeh, Bakhtiar and Liu, Qibin and Alvarez, Kevin H. and Luk, Wayne and Spiropulu, Maria},
  booktitle={2026 IEEE 34th Annual International Symposium on Field-Programmable Custom Computing Machines (FCCM)},
  title={HGQ-LUT: Fast LUT-Aware Training and Efficient Architectures for DNN Inference},
  year={2026},
  volume={},
  number={},
  pages={19-28},
  keywords={Modeling;Table lookup;Training;Field programmable gate arrays;Timing;Manuals;Hardware;Accuracy;Neural networks;Elementary particles;machine learning;lookup-based inference;quantization;co-design;fpga},
  doi={10.1109/FCCM68464.2026.00017},
  series = {FCCM '26}
}
```
