.. High Granularity Quantization documentation master file, created by
   sphinx-quickstart on Sat Nov 25 16:28:11 2023.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

===============================
High Granularity Quantization 2
===============================

.. image:: https://img.shields.io/badge/repo-github-gx
   :target: https://github.com/calad0i/hgq2
   :alt: repo

.. image:: https://img.shields.io/pypi/v/hgq2?color=green
   :target: https://pypi.org/project/HGQ2/
   :alt: PyPI

.. image:: https://img.shields.io/badge/License-LGPLv3-blue.svg
   :target: https://www.gnu.org/licenses/lgpl-3.0.en.html
   :alt: LGPLv3

.. image:: https://github.com/calad0i/HGQ2/actions/workflows/sphinx-build.yml/badge.svg
   :target: https://calad0i.github.io/HGQ2/
   :alt: Documentation

HGQ2 trains quantized neural networks for low-latency inference on FPGAs. It learns bit widths alongside model weights. You can give each weight or activation its own precision, or share precision across axes such as channels.

- Use Keras layers such as ``QDense``, ``QConv2D`` and ``QMultiHeadAttention`` with TensorFlow, JAX or PyTorch.
- Choose fixed-point or experimental minifloat quantization.
- Track effective bit operations (EBOPs) during training and adjust the penalty to trade accuracy against estimated hardware cost.
- Calibrate activation ranges and compare converted predictions with the trained model.

.. rst-class:: light
.. image:: _static/overview.svg
   :alt: HGQ-overview
   :width: 600

Start with :doc:`install` and :doc:`getting_started`. If you use PyTorch, read
:doc:`torch` for the default compilation behavior and how to opt out.

.. code-block:: python
   :caption: Three-class classifier

   import keras
   from hgq.config import LayerConfigScope
   from hgq.layers import QDense

   with LayerConfigScope(enable_ebops=True, beta0=1e-5):
       model = keras.Sequential([
           keras.Input((16,)),
           QDense(32, activation="relu"),
           QDense(3),
       ])

   model.compile(
       optimizer="adam",
       loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
   )

.. code-block:: bibtex
   :caption: Citation - If you use HGQ2 in your research, please consider citing the following paper:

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


Index
=================

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   install.md
   getting_started.md
   torch.md
   status.md
   qkeras.md
   faq.md

.. toctree::
   :maxdepth: 3
   :caption: API Reference:

   autodoc/hgq
   autodoc/hgq.config
   autodoc/hgq.constraints
   autodoc/hgq.layers
   autodoc/hgq.quantizer
   autodoc/hgq.regularizers
   autodoc/hgq.utils
   autodoc/qkeras

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
