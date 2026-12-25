# Copyright (C) 2025-now yui-mhcp project author. All rights reserved.
# Licenced under the Affero GPL v3 Licence (the "Licence").
# you may not use this file except in compliance with the License.
# See the "LICENCE" file at the root of the directory for the licence information.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
    Project replacements of the `transformers`-based parts of the TRT-LLM LLM API inputs :
        - `RuntimeTokenizer` : the LLM API tokenizer, backed by the model's own `Tokenizer`
        - `install_input_processor` : replaces the input processor TRT-LLM registered for a
          checkpoint by its project version, when there is one (see `_PROCESSOR_MIXINS`)
        - `install_project_inputs`  : both of them, for the `LLM` of a checkpoint

    The input processor registry of TRT-LLM is per process : the installation has to run in the
    parent process (before `LLM(...)`) **and** in the MPI worker (before it builds its model engine,
    see `worker.start_worker_session`). Both make the same decision from the
    checkpoint files alone.

    Adding a model = a mixin overriding the `transformers`-dependent methods of its TRT-LLM
    processor class, listed in `_PROCESSOR_MIXINS` (see `qwen_vl.QwenVLInputProcessorMixin`) :
        - `unsupported_reason(model_dir, config)` (classmethod) : `None` when the checkpoint is
          served exactly as the stock processor would, else why (the stock one is then kept)
        - the processor-specific hooks (preprocessing, token-id fast path, ...)
"""
import os
import logging
import importlib

from utils.file_utils import load_json

logger = logging.getLogger(__name__)

# what `install_input_processor` decided for a checkpoint
PROJECT = 'project'     # the project processor is installed
DEFAULT = 'default'     # no model-specific processor : TRT-LLM uses its tokenizer-only `DefaultInputProcessor`
STOCK   = 'stock'       # the TRT-LLM processor is kept (no project version, or unsupported checkpoint)

# TRT-LLM processor class (exact match) -> the project mixin replacing its `transformers` parts,
# as `{module.qualname : (module of this package, mixin name)}` : nothing is imported for a model
# that does not need it
_PROCESSOR_MIXINS   = {
    'tensorrt_llm._torch.models.modeling_qwen2vl.Qwen2VLInputProcessorBase'     : ('qwen_vl', 'QwenVLInputProcessorMixin'),
    'tensorrt_llm._torch.models.modeling_qwen2vl.Qwen2_5VLInputProcessorBase'   : ('qwen_vl', 'QwenVLInputProcessorMixin'),
    'tensorrt_llm._torch.models.modeling_qwen3vl.Qwen3VLInputProcessorBase'     : ('qwen_vl', 'QwenVLInputProcessorMixin')
}

# `(stock class, model_type) -> project class`
_project_classes    = {}

def install_project_inputs(path, kwargs, *, use_hf_processor = False, image_cache_size = None):
    """
        Installs the project input processor of the checkpoint `path` in this process, and adds a
        `RuntimeTokenizer` to the `LLM` arguments `kwargs` when nothing needs the `transformers` one :
        a stock processor may rely on it, and the tokenizer settings of the caller are kept.

        Return : the decision of `install_input_processor`, `None` when `path` is not a local
        checkpoint (the LLM API downloads it, with its stock inputs)
    """
    if not os.path.isdir(path): return None

    status  = install_input_processor(
        path, enable = not use_hf_processor, image_cache_size = image_cache_size
    )
    own_tokenizer   = any(
        kwargs.get(name, None) for name in ('tokenizer', 'custom_tokenizer', 'skip_tokenizer_init', 'lora_config')
    )
    if status in (PROJECT, DEFAULT) and not use_hf_processor and not own_tokenizer:
        from .tokenizer import RuntimeTokenizer

        kwargs['tokenizer'] = RuntimeTokenizer(
            path,
            trust_remote_code   = kwargs.get('trust_remote_code', False),
            use_fast    = kwargs.get('tokenizer_mode', 'auto') != 'slow'
        )
    return status

def install_input_processor(model_dir, *, enable = True, image_cache_size = None):
    """
        Installs the project input processor of the checkpoint `model_dir` in the TRT-LLM registry
        of this process (or restores the stock one with `enable = False`).

        Arguments :
            - model_dir : the local checkpoint directory
            - enable    : `False` restores the TRT-LLM processor (reference path)
            - image_cache_size  : the budget (bytes) of the preprocessed images cache of a
                                  processor caching them (`None` : its default, `0` : disabled)
        Return :
            - `PROJECT`, `DEFAULT` or `STOCK` (see above)

        The TRT-LLM registry is keyed by **model class**, resolved from the checkpoint architecture
        as `create_input_processor` does, and the processor is registered back through the public
        `register_input_processor`, with the placeholder metadata already registered for its
        `model_type`.
    """
    config  = load_json(os.path.join(model_dir, 'config.json'))
    architectures   = config.get('architectures', None) or []
    if not architectures: return STOCK

    from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class
    from tensorrt_llm.inputs.registry import (
        INPUT_PROCESSOR_REGISTRY, MULTIMODAL_PLACEHOLDER_REGISTRY, register_input_processor
    )

    model_cls   = get_registered_model_class(architectures[0])
    if model_cls is None: return STOCK

    current = INPUT_PROCESSOR_REGISTRY._input_processors_cls_by_model_type.get(model_cls, None)
    if current is None: return DEFAULT

    stock   = getattr(current, '_stock_processor_cls', current)
    model_type  = config.get('model_type', None)
    metadata    = MULTIMODAL_PLACEHOLDER_REGISTRY.get_placeholder_metadata(model_type) if model_type else None

    mixin   = _get_mixin(stock)
    if mixin is None:
        reason = 'no project processor for `{}`'.format(_qualname(stock))
    elif not enable:
        reason = 'disabled'
    else:
        missing = [name for name in mixin.required_hooks if not hasattr(stock, name)]
        reason  = 'this TRT-LLM version has no {}'.format(missing) if missing else mixin.unsupported_reason(
            model_dir, config
        )
    if reason is None and metadata is None:
        reason = 'no placeholder metadata registered for `{}`'.format(model_type)

    if reason is not None:
        if current is not stock:
            register_input_processor(stock, model_type, metadata)(model_cls)
        logger.info('Stock TRT-LLM input processor `{}` kept for `{}` : {}'.format(
            stock.__name__, model_dir, reason
        ))
        return STOCK

    key = (stock, model_type)
    if key not in _project_classes:
        _project_classes[key] = type('Project{}'.format(stock.__name__), (mixin, stock), {
            '__module__'    : mixin.__module__,
            '_stock_processor_cls'  : stock
        })
    cls = _project_classes[key]
    if image_cache_size is not None: cls.image_cache_size = image_cache_size

    register_input_processor(cls, model_type, metadata)(model_cls)
    logger.info('Project input processor installed for `{}` ({})'.format(model_dir, model_type))
    return PROJECT

def _get_mixin(processor_cls):
    entry = _PROCESSOR_MIXINS.get(_qualname(processor_cls), None)
    if entry is None: return None

    module, name = entry
    return getattr(importlib.import_module('.' + module, __name__), name)

def _qualname(cls):
    return '{}.{}'.format(cls.__module__, cls.__qualname__)

def __getattr__(name):
    # lazy : importing the package must not import `tensorrt_llm` (`install_input_processor` only
    # does it when called)
    if name == 'RuntimeTokenizer':
        from .tokenizer import RuntimeTokenizer
        return RuntimeTokenizer
    raise AttributeError(name)
