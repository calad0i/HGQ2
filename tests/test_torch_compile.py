import os
import subprocess
import sys
import warnings

import keras
import numpy as np
import pytest
from keras import ops

from hgq.config import LayerConfigScope, QuantizerConfig, QuantizerConfigScope
from hgq.layers import (
    QBatchNormalization,
    QDense,
    QEinsumDenseBatchnorm,
    QSoftmax,
    Quantizer,
)
from hgq.layers.ops import QSum
from hgq.layers.rnn import QSimpleRNN
from hgq.regularizers import MonoL1
from hgq.utils.torch_compile import MODES, patch_torch_trainer
from qkeras.initializers import QInitializer

skip_non_torch = pytest.mark.skipif(keras.backend.backend() != 'torch', reason='torch backend only')


def _sync_weights(src: keras.Model, dst: keras.Model):
    for v_src, v_dst in zip(src.variables, dst.variables):
        v_dst.assign(v_src)


def _run_kind(model: keras.Model, kind: str, x: np.ndarray, y: np.ndarray):
    if kind == 'train':
        return float(ops.convert_to_numpy(model.train_on_batch(x, y)))
    if kind == 'test':
        return float(ops.convert_to_numpy(model.test_on_batch(x, y)))
    return ops.convert_to_numpy(model.predict_on_batch(x))


def test_patch_noop_on_non_torch(monkeypatch):
    monkeypatch.setattr(keras.backend, 'backend', lambda: 'jax')
    assert patch_torch_trainer.__wrapped__() is None


@skip_non_torch
class TestTorchCompileDispatch:
    @staticmethod
    def _tiny_model(jit_compile=None, **kwargs):
        with QuantizerConfigScope(default_q_type='dummy'):
            model = keras.Sequential([keras.Input((4,)), QDense(2, enable_ebops=False)])
        if jit_compile is not None:
            kwargs['jit_compile'] = jit_compile
        model.compile(optimizer=keras.optimizers.SGD(1e-2), loss='mse', **kwargs)
        return model

    @pytest.mark.parametrize(('disable', 'silent'), [('0', '0'), ('1', '0'), ('0', '1')])
    def test_import_options(self, disable, silent):
        env = dict(os.environ, HGQ_DISABLE_TORCH_COMPILE=disable, HGQ_SILENCE_TORCH_COMPILE_WARNING=silent)
        script = """
import keras
trainer = keras.Model.__bases__[0]
original = trainer.make_train_function
import hgq
print(trainer.make_train_function is original, keras.Sequential().jit_compile)
"""
        result = subprocess.run([sys.executable, '-Walways', '-c', script], env=env, capture_output=True, text=True, check=True)
        assert result.stdout.strip() == ('True False' if disable == '1' else 'False True')
        assert result.stderr.count('HGQ hooks the Keras Torch trainer and TorchDynamo') == int(disable == silent == '0')

    def test_run_eagerly(self):
        assert self._tiny_model(run_eagerly=True).jit_compile is False

    def test_grouped_steps_compile_one_batch_at_a_time(self, monkeypatch):
        import torch

        sizes, callbacks = [], []

        def spy_compile(fn, **kwargs):
            def compiled(data):
                sizes.append(len(data))
                return fn(data)

            return compiled

        monkeypatch.setattr(torch, 'compile', spy_compile)
        model = self._tiny_model(True, steps_per_execution=4)
        x = np.ones((10, 4), dtype='float32')
        y = np.zeros((10, 2), dtype='float32')
        callback = keras.callbacks.LambdaCallback(on_train_batch_end=lambda batch, logs: callbacks.append(batch))
        model.fit(x, y, batch_size=2, validation_data=(x, y), callbacks=[callback], verbose=0)

        assert sizes == [1] * 10  # Five training and five validation batches
        assert int(model.optimizer.iterations.numpy()) == 5
        assert len(callbacks) == 2

    @pytest.mark.parametrize(
        ('kind', 'jit_compile', 'torch_ver', 'exc', 'match'),
        [
            ('train', 'invalid_mode', None, ValueError, 'expected a bool, "auto", a mode'),
            ('test', 'unknown_backend', None, ValueError, 'expected a bool, "auto", a mode'),
            ('predict', 'eager', '2.11.0', RuntimeError, 'requires torch>=2.12'),
        ],
    )
    def test_validation_errors(self, monkeypatch, kind: str, jit_compile: str, torch_ver: str | None, exc, match: str):
        import torch

        if torch_ver is not None:
            monkeypatch.setattr(torch, '__version__', torch_ver)
        model = self._tiny_model(jit_compile)
        with pytest.raises(exc, match=match):
            getattr(model, f'make_{kind}_function')()

    @pytest.mark.parametrize(
        ('kind', 'jit_compile'),
        [
            ('train', 'default'),
            ('train', 'reduce-overhead'),
            ('test', 'max-autotune'),
            ('predict', 'max-autotune-no-cudagraphs'),
            ('train', 'eager'),
            ('test', 'aot_eager'),
            ('predict', 'auto'),
            ('train', True),
            ('test', None),  # omitted jit_compile
            ('train', False),
        ],
    )
    def test_dispatch_and_caching(self, monkeypatch, kind: str, jit_compile):
        import torch

        compile_calls: list[tuple[str | None, str | None]] = []
        cudagraph_marks = 0

        def spy_compile(fn, *, backend=None, mode=None, **kwargs):
            compile_calls.append((backend, mode))
            return lambda data: fn(data)

        def spy_mark_step():
            nonlocal cudagraph_marks
            cudagraph_marks += 1

        monkeypatch.setattr(torch, 'compile', spy_compile)
        monkeypatch.setattr(torch.compiler, 'cudagraph_mark_step_begin', spy_mark_step)

        x = np.linspace(-0.5, 0.5, 8, dtype='float32').reshape(2, 4)
        y = np.zeros((2, 2), dtype='float32')
        model = self._tiny_model(jit_compile)
        model(x, training=True)

        make_fn = getattr(model, f'make_{kind}_function')
        make_fn()
        fn1 = getattr(model, f'{kind}_function')
        assert model.jit_compile == (True if jit_compile in (None, 'auto') else jit_compile)
        make_fn(force=False)
        assert getattr(model, f'{kind}_function') is fn1

        _run_kind(model, kind, x, y)

        if jit_compile is not False:
            mode = 'default' if jit_compile in (None, True, 'auto') else jit_compile
            expected = ('inductor', mode) if mode in MODES else (mode, None)
            assert compile_calls == [expected]
            assert cudagraph_marks == (1 if jit_compile == 'reduce-overhead' else 0)
            make_fn(force=True)
            assert getattr(model, f'{kind}_function') is not fn1
        else:
            assert compile_calls == []
            assert cudagraph_marks == 0


@pytest.mark.gpu
@skip_non_torch
@pytest.mark.parametrize(
    ('kind', 'q_type', 'overflow_mode', 'enable_ebops'),
    [
        ('train', 'kbi', 'SAT_SYM', True),
        ('test', 'kif', 'WRAP', False),
    ],
)
def test_quantizer_compile_parity_and_no_recompile(monkeypatch, kind: str, q_type: str, overflow_mode: str, enable_ebops: bool):
    jit_compile = 'eager'
    import torch
    from torch._dynamo.testing import CompileCounter

    class _WarnIdentity(keras.layers.Layer):
        def call(self, inputs):
            warnings.warn('reorderable warning in compiled graph')
            return inputs

    reg = MonoL1(1e-2)
    w_kw = {'br': reg, 'ir': reg} if q_type == 'kbi' else {'fr': reg, 'ir': reg}
    models = []
    for jc in (False, jit_compile):
        with (
            QuantizerConfigScope(
                default_q_type=q_type,
                place='weight',
                k0=1,
                i0=2,
                f0=3,
                b0=5,
                overflow_mode=overflow_mode,
                round_mode='RND',
                **w_kw,
            ),
            QuantizerConfigScope(
                default_q_type='kif', place='datalane', i0=2, f0=3, overflow_mode=overflow_mode, round_mode='TRN', fr=reg
            ),
            LayerConfigScope(enable_ebops=enable_ebops, beta0=1e-2 if enable_ebops else 0.0),
        ):
            m = keras.Sequential([keras.Input((3,)), QDense(2, enable_iq=True), _WarnIdentity()])
        m.compile(optimizer=keras.optimizers.SGD(1e-2), loss='mse', jit_compile=jc)  # type: ignore[arg-type]
        models.append(m)

    m_ref, m_jit = models
    rng = np.random.default_rng(0)
    x0, y0 = rng.uniform(-0.8, 0.8, (2, 3)).astype('float32'), rng.uniform(-0.5, 0.5, (2, 2)).astype('float32')
    x1, y1 = rng.uniform(-0.8, 0.8, (2, 3)).astype('float32'), rng.uniform(-0.5, 0.5, (2, 2)).astype('float32')
    m_ref(x0, training=True)
    m_jit(x0, training=True)
    _sync_weights(m_ref, m_jit)

    counter = CompileCounter()
    if jit_compile == 'eager':
        orig_compile = torch.compile
        monkeypatch.setattr(torch, 'compile', lambda fn, **kw: orig_compile(fn, backend=counter))

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        l_ref0, l_jit0 = _run_kind(m_ref, kind, x0, y0), _run_kind(m_jit, kind, x0, y0)
        frames_step1 = counter.frame_count
        l_ref1, l_jit1 = _run_kind(m_ref, kind, x1, y1), _run_kind(m_jit, kind, x1, y1)

    if jit_compile == 'eager':
        assert frames_step1 > 0
        if kind == 'train' and hasattr(torch._dynamo.config, 'trace_autograd_ops'):
            assert frames_step1 == 1
            assert m_jit.layers[0].losses
        assert counter.frame_count == frames_step1
    assert warnings.warn in torch._dynamo.config.reorderable_logging_functions
    for layer in m_jit._flatten_layers():
        assert type(layer._call_signature._parameters) is dict

    np.testing.assert_allclose([l_jit0, l_jit1], [l_ref0, l_ref1], rtol=1e-5, atol=1e-6)
    for v_ref, v_jit in zip(m_ref.variables, m_jit.variables):
        np.testing.assert_allclose(ops.convert_to_numpy(v_jit), ops.convert_to_numpy(v_ref), rtol=1e-5, atol=1e-6)


@pytest.mark.gpu
@skip_non_torch
def test_cuda_inductor_adam_quantizer_updates():
    import torch

    if not torch.cuda.is_available():
        pytest.skip('requires CUDA Inductor')

    def make_model(jit_compile):
        with (
            QuantizerConfigScope(place='all', k0=1, b0=3, i0=0, default_q_type='kbi', overflow_mode='sat_sym'),
            QuantizerConfigScope(place='datalane', k0=0, i0=3, f0=3, default_q_type='kif', overflow_mode='wrap'),
        ):
            model = keras.Sequential([keras.Input((16,)), QDense(64, activation='relu'), QDense(32), QDense(5)])
        model.compile(optimizer='adam', loss='mse', jit_compile=jit_compile)
        return model

    ref, jit = make_model(False), make_model(True)
    _sync_weights(ref, jit)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(128, 16)).astype('float32')
    y = rng.normal(size=(128, 5)).astype('float32')
    for _ in range(2):
        ref.train_on_batch(x, y)
        jit.train_on_batch(x, y)
        # Adam's normalized first update can hide incorrect gradient magnitudes.
        for expected, actual in zip(ref.optimizer.variables, jit.optimizer.variables, strict=True):
            np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=1e-4, atol=1e-6, err_msg=expected.path)


def _make_qinit_dense():
    q = Quantizer(QuantizerConfig('kbi', 'weight', k0=1, b0=3, i0=2))
    q.build((3, 2))
    return QDense(2, kernel_initializer=QInitializer(keras.initializers.GlorotUniform(seed=0), q))


def _layer_cases():
    return [
        ('qdense_qinit', 'train', (2, 3), _make_qinit_dense),
        ('qbatchnorm', 'train', (2, 3), lambda: QBatchNormalization()),
        ('qeinsum_dense_bn', 'train', (2, 2, 3), lambda: QEinsumDenseBatchnorm('bij,jk->bik', (2, 2), bias_axes='k')),
        ('qsoftmax', 'test', (2, 3), lambda: QSoftmax(axis=-1)),
        ('qsum', 'predict', (2, 3), lambda: QSum(axes=-1, keepdims=False)),
        ('qsimplernn', 'train', (8, 3, 2), lambda: QSimpleRNN(2, paq_conf=QuantizerConfig('dummy'), unroll=False)),
    ]


@pytest.mark.gpu
@skip_non_torch
@pytest.mark.parametrize(('name', 'kind', 'x_shape', 'factory'), _layer_cases(), ids=[c[0] for c in _layer_cases()])
def test_minimal_layers_dynamo(name: str, kind: str, x_shape: tuple[int, ...], factory):
    import torch

    rng = np.random.default_rng(7)
    x = rng.uniform(-0.7, 0.7, x_shape).astype('float32')

    models = []
    layers_built = []
    for jc in (False, 'eager'):
        with QuantizerConfigScope(default_q_type='dummy'), LayerConfigScope(enable_ebops=True, beta0=1e-3):
            layer = factory()
            layers_built.append(layer)
            m = keras.Sequential([keras.Input(x_shape[1:]), layer])
        m(x, training=True)
        m.compile(optimizer=keras.optimizers.SGD(1e-2), loss='mse', jit_compile=jc)  # type: ignore[arg-type]
        models.append(m)

    m_ref, m_jit = models
    _sync_weights(m_ref, m_jit)
    y = rng.uniform(-0.5, 0.5, (x_shape[0], *m_ref.output_shape[1:])).astype('float32')

    with torch._dynamo.error_on_graph_break(True):
        out_jit = _run_kind(m_jit, kind, x, y)
    out_ref = _run_kind(m_ref, kind, x, y)
    np.testing.assert_allclose(out_jit, out_ref, rtol=1e-5, atol=1e-6)
    if isinstance(layers_built[1], QBatchNormalization):
        assert isinstance(layers_built[1]._reduction_axes, tuple)
    assert torch.__version__ >= '2.12'
