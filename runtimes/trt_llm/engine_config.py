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

""" The arguments of the `LLM` : its KV cache, and the settings required by some kinds of models """
import os
import glob
import inspect
import logging
import dataclasses

from .checkpoint import get_weight_files, is_audio_encoder_decoder, is_hybrid

logger = logging.getLogger(__name__)

_default_kv_cache_free_gpu_memory_fraction  = 0.25

# The snapshots of the recurrent state of a hybrid model : a prefix is only reused from one of them. One at the end of
# each prompt (free, and resumed by the next pass of a turn), and one every N tokens (a prefix shared up to any point).
# A smaller interval costs more than it saves : each snapshot splits the prefill
_hybrid_state_config    = {
    'periodic_snapshot_interval'    : 1024,
    'additional_snapshot_offsets_from_end'  : [0]
}
# the only rule supported by the V1 KV cache manager
_v1_hybrid_state_config = {'periodic_snapshot_interval' : 1024}

_llm_argnames   = None

def build_llm_kwargs(path,
                     config,
                     /,
                     *,

                     kv_cache_dtype  = None,
                     kv_cache_kwargs = None,
                     kv_cache_free_gpu_memory    = None,
                     kv_cache_enable_block_reuse = True,
                     kv_cache_free_gpu_memory_fraction = None,
                     kv_cache_host_memory    = None,

                     ** kwargs
                    ):
    """
        Returns the arguments of the `LLM` serving the checkpoint `path` (`config` : its HF config).

        Arguments :
            - kv_cache_dtype    : the quantization of the KV cache (`auto`, `fp8`, `nvfp4`). The one of the weights
                                  always comes from the checkpoint
            - kv_cache_free_gpu_memory  : its GPU budget, in bytes, Mb or Gb (see `to_bytes`)
            - kv_cache_free_gpu_memory_fraction : its GPU budget, as a fraction of the free memory
            - kv_cache_enable_block_reuse   : whether to reuse the prefixes (never for an audio encoder-decoder)
            - kv_cache_host_memory  : the host memory where the evicted blocks are moved, in bytes, Mb or Gb (`0` : none,
                                      `None` : the default of TRT-LLM)
            - kv_cache_kwargs   : any other `KvCacheConfig` field. The named arguments win
            - kwargs    : the `LLM` arguments, the unknown ones being dropped (with a warning)

        Notes :
            - `max_seq_len` should be set for a long-context model : the default is the one of the checkpoint, for which
              the whole cache is sized
            - `avg_seq_len` (in `kv_cache_kwargs`, a hybrid model only) splits the budget between the attention blocks
              and the recurrent states. It is the length of the requests that must **run together**, not their mean : a
              pool too small for them suspends the newest ones, and one smaller than a single request stalls it
    """
    from tensorrt_llm.llmapi import KvCacheConfig

    audio_enc_dec   = is_audio_encoder_decoder(config)
    # the decoder states depend on the audio, which is not part of the key of the blocks
    if audio_enc_dec: kv_cache_enable_block_reuse = False

    cache_config    = dict(kv_cache_kwargs or {})

    named   = {'enable_block_reuse' : kv_cache_enable_block_reuse}
    if kv_cache_dtype: named['dtype'] = kv_cache_dtype
    if kv_cache_host_memory is not None:
        named['host_cache_size'] = to_bytes(kv_cache_host_memory) if kv_cache_host_memory else 0

    if kv_cache_free_gpu_memory:
        named['max_gpu_total_bytes'] = to_bytes(kv_cache_free_gpu_memory)
    elif kv_cache_free_gpu_memory_fraction:
        named['free_gpu_memory_fraction'] = kv_cache_free_gpu_memory_fraction
    elif not any(k in cache_config for k in ('free_gpu_memory_fraction', 'max_gpu_total_bytes')):
        # only without any budget : TRT-LLM takes the **minimum** of the two when both are set
        named['free_gpu_memory_fraction'] = _default_kv_cache_free_gpu_memory_fraction

    conflicts   = [k for k, v in named.items() if cache_config.get(k, v) != v]
    if conflicts:
        logger.warning('`kv_cache_kwargs` {} overridden by the named argument(s)'.format(
            {k : cache_config[k] for k in conflicts}
        ))
    cache_config.update(named)

    if cache_config['enable_block_reuse'] and is_hybrid(config):
        _set_hybrid_reuse_defaults(cache_config)
    if audio_enc_dec:
        _set_audio_enc_dec_defaults(config, cache_config, kwargs)
        if kv_cache_free_gpu_memory and cache_config.get('use_kv_cache_manager_v2', False) is not True:
            # the V1 manager sizes its pools from the fraction, and ignores the absolute budget
            cache_config['free_gpu_memory_fraction'] = _kv_budget_fraction(
                cache_config['max_gpu_total_bytes'], path
            )

    kwargs['kv_cache_config'] = KvCacheConfig(** _filter_kwargs(
        cache_config, get_field_names(KvCacheConfig), 'KvCacheConfig'
    ))

    if 'modeling_v2' in get_llm_argnames():
        # a `modeling_v2` target replaces the built-in model from its configuration alone, with its own numerics and
        # limits (e.g. text only) : never without being asked
        kwargs.setdefault('modeling_v2', 'off')

    return _filter_kwargs(kwargs, get_llm_argnames(), 'LLM')

def _set_hybrid_reuse_defaults(cache_config):
    """
        Completes the `KvCacheConfig` arguments of a hybrid model with block reuse, which TRT-LLM silently turns off
        when no snapshot of the recurrent state is taken. The entries of the caller are kept
    """
    cache_config.setdefault('use_kv_cache_manager_v2', True)
    if any(k in cache_config for k in ('mamba_state_config', 'mamba_state_cache_interval')):
        return

    use_v2 = cache_config['use_kv_cache_manager_v2'] is True
    cache_config['mamba_state_config'] = dict(_hybrid_state_config if use_v2 else _v1_hybrid_state_config)
    logger.info('Hybrid model with block reuse : recurrent-state snapshot policy {} ({} manager)'.format(
        cache_config['mamba_state_config'], 'V2' if use_v2 else 'V1'
    ))

def _set_audio_enc_dec_defaults(config, cache_config, kwargs):
    """
        Completes the `KvCacheConfig` and `LLM` arguments of an audio encoder-decoder (whisper). The entries of the
        caller are kept :
            - `cross_kv_cache_fraction` : the share of the cross-attention, from the positions held by each request
            - `max_input_len`   : the size of the cross pool (the default is smaller than the encoder output)
            - `scheduler_config`    : the python scheduler, the one TRT-LLM supports for these models
            - `disable_overlap_scheduler`   : with the overlap, a logits processor sees the generated ids one step late,
              which breaks the timestamp rules
    """
    from tensorrt_llm.llmapi import SchedulerConfig

    source, target = config.max_source_positions, config.max_target_positions
    cache_config.setdefault('cross_kv_cache_fraction', round(source / (source + target), 2))
    kwargs.setdefault('max_input_len', source)
    kwargs.setdefault('scheduler_config', SchedulerConfig(use_python_scheduler = True))
    kwargs.setdefault('disable_overlap_scheduler', True)

def _kv_budget_fraction(budget, path):
    """
        The `free_gpu_memory_fraction` equivalent to a `budget` in bytes : TRT-LLM applies it to the memory left free by
        the weights, estimated from the size of their files
    """
    from utils.keras.gpu import get_gpu_memory_infos

    files   = glob.glob(os.path.join(path, '*.safetensors')) if os.path.isdir(path) else []
    if not files and os.path.isdir(path): files = get_weight_files(path)
    weights = sum(os.path.getsize(f) for f in files)

    available = get_gpu_memory_infos()['free'] - weights
    return min(1., budget / available) if available > 0 else 1.

def to_bytes(memory):
    """ A memory budget given in Gb (below 128), in Mb (below 128 * 1024) or in bytes """
    if memory < 128:            return int(memory * 1024 ** 3)
    elif memory < 128 * 1024:   return int(memory * 1024 ** 2)
    return int(memory)

def get_llm_argnames():
    """ The names of the arguments of the `LLM`, those it forwards to its `TorchLlmArgs` included """
    global _llm_argnames
    if _llm_argnames is None:
        from tensorrt_llm import LLM

        _llm_argnames = set(inspect.signature(LLM.__init__).parameters)
        try:
            from tensorrt_llm.llmapi import TorchLlmArgs
            _llm_argnames.update(get_field_names(TorchLlmArgs))
        except ImportError:
            pass
        _llm_argnames.difference_update(('self', 'model', 'kwargs'))
    return _llm_argnames

def get_field_names(cls):
    """ The names of the fields accepted by the constructor of `cls` (a `dataclass` or a pydantic model) """
    if dataclasses.is_dataclass(cls):
        return {f.name for f in dataclasses.fields(cls) if f.init}
    return set(getattr(cls, 'model_fields', {}))

def _filter_kwargs(kwargs, argnames, name):
    dropped = [k for k in kwargs if k not in argnames]
    if dropped:
        logger.warning('Ignored (non-`{}`) arguments : {}'.format(name, dropped))
    return {k : v for k, v in kwargs.items() if k in argnames}
