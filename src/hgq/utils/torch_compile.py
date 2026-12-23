import copy
import functools
import os
import warnings

import keras

MODES = ('default', 'reduce-overhead', 'max-autotune', 'max-autotune-no-cudagraphs')


@functools.cache
def _patch_keras():
    import torch
    from keras.layers import Layer
    from quantizers._torch_ops import Surrogate

    # Let AOTAutograd trace Surrogate.backward. Dynamo inlining loses the backward tags and splits the region required by remat.
    torch.compiler.allow_in_graph(Surrogate)

    clear_losses = Layer._clear_losses

    def _clear_losses(self):
        self._losses[:] = []
        clear_losses(self)

    Layer._clear_losses = _clear_losses
    torch._dynamo.config.reorderable_logging_functions.add(warnings.warn)


def _plain_containers(model):
    from keras.layers import BatchNormalization

    for layer in model._flatten_layers():
        sig = layer._call_signature
        if type(sig._parameters) is not dict:
            layer._call_signature = sig = copy.copy(sig)
            sig._parameters = dict(sig.parameters)
        if isinstance(layer, BatchNormalization) and layer._reduction_axes is not None:
            layer._reduction_axes = tuple(layer._reduction_axes)  # type: ignore


def _patch_optimizer(optimizer):
    parallel = getattr(optimizer, '_parallel_update_step', None)
    if parallel is None or '_parallel_update_step' in vars(optimizer):
        return
    import torch

    def update(grads, variables, learning_rate):
        # Inductor can fuse dependent quantizer gradients into parallel Triton
        # foreach blocks. Use Keras' per-variable updates to avoid a data race.
        if torch.compiler.is_compiling() and variables[0].value.is_cuda:
            return keras.optimizers.Optimizer._backend_update_step(optimizer, grads, variables, learning_rate)
        return parallel(grads, variables, learning_rate)

    optimizer._parallel_update_step = update


def _wrap(make_function, attr: str):
    @functools.wraps(make_function)
    def wrapper(self, force=False):
        jit_compile = self.jit_compile
        if (getattr(self, attr) is not None and not force) or not self._use_torch_compile():
            return make_function(self, force)
        import torch

        if torch.__version__ < '2.12':
            # Dynamo before 2.12 drops all regularization losses
            raise RuntimeError(f'jit_compile={jit_compile!r} requires torch>=2.12, got {torch.__version__}')
        if jit_compile is True or jit_compile == 'auto':
            backend, mode = 'inductor', 'default'
        elif jit_compile in MODES:
            backend, mode = 'inductor', jit_compile
        elif jit_compile in (torch._dynamo.list_backends(exclude_tags=())):
            backend, mode = jit_compile, None
        else:
            backends = torch._dynamo.list_backends(exclude_tags=())
            raise ValueError(f'jit_compile={jit_compile!r}: expected a bool, "auto", a mode {MODES} or a backend {backends}')
        _patch_keras()
        _plain_containers(self)
        self._jit_compile = False  # Keras builds its plain step function
        try:
            make_function(self, force)
        finally:
            self._jit_compile = jit_compile
        fn = getattr(self, attr)
        model, train = self, attr == 'train_function'
        if train and backend == 'inductor':
            _patch_optimizer(self.optimizer)
        TorchTrainer = keras.Model.__bases__[0]
        if (
            train
            and type(self).train_step is TorchTrainer.train_step
            and getattr(self, 'ddp_model', None) is None
            and 'autograd' in TorchTrainer.train_step.__code__.co_names
            and hasattr(torch._dynamo.config, 'trace_autograd_ops')
        ):
            layers = model._flatten_layers()

            def train_step(data):
                logs = fn(data)
                # autograd.grad consumed these graphs. Keep the last loss values for callbacks.
                for layer in layers:
                    if layer._losses:
                        layer._losses[:] = [loss.detach() for loss in layer._losses]
                return logs

            _compiled = torch.compile(train_step, backend=backend, mode=mode)
            _compiled = torch._dynamo.config.patch(trace_autograd_ops=True)(_compiled)
        else:
            _compiled = torch.compile(fn, backend=backend, mode=mode)

        def step(data):
            # Make all grads null so no different .grad in each step triggering recompilation
            model._clear_losses()
            if train:
                model.zero_grad()
            if mode == 'reduce-overhead':
                torch.compiler.cudagraph_mark_step_begin()
            return _compiled(data)

        def run_batches(data):
            # Keep Keras' callback cadence, but don't unroll multiple optimizer
            # updates into one Inductor graph. Each batch reuses the same step.
            logs = {}
            for batch in data:
                logs = step([batch])
            return logs

        setattr(self, attr, run_batches if attr != 'predict_function' and model.steps_per_execution > 1 else step)

    return wrapper


@functools.cache
def patch_torch_trainer():
    """Enable HGQ's torch.compile integration for all Keras Torch models."""
    if keras.backend.backend() != 'torch' or os.getenv('HGQ_DISABLE_TORCH_COMPILE') == '1':
        return
    import torch
    from quantizers._backends import get_backend

    TorchTrainer = keras.Model.__bases__[0]
    for x in (torch.zeros(0), torch.nn.Parameter(torch.zeros(0))):
        get_backend(x)
    if os.getenv('HGQ_SILENCE_TORCH_COMPILE_WARNING') != '1':
        warnings.warn(
            'HGQ hooks the Keras Torch trainer and TorchDynamo. Set HGQ_DISABLE_TORCH_COMPILE=1 to disable. '
            'See https://calad0i.github.io/HGQ2/torch.html',
            stacklevel=2,
        )
    # Torch normally resolves "auto" to False before the step functions are built.
    TorchTrainer._resolve_auto_jit_compile = lambda self: True
    for kind in ('train', 'test', 'predict'):
        name = f'make_{kind}_function'
        setattr(TorchTrainer, name, _wrap(getattr(TorchTrainer, name), f'{kind}_function'))
