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

""" The `SamplingParams` of a call, built from the arguments of the runtime """
import logging
import numpy as np

from .engine_config import get_field_names

logger = logging.getLogger(__name__)

# runtime kwargs -> `SamplingParams` fields
_rename_params  = {
    'max_new_tokens'    : 'max_tokens',
    'min_new_tokens'    : 'min_tokens',
    'random_seed'   : 'seed',
    'num_return_sequences'  : 'n',
    # one callback or a list of them. /!\ They are shared by the requests of the call : a *stateful* one is only
    # valid for a single request
    'logits_processors' : 'logits_processor'
}

# the additive mask of an excluded token : finite, as `-inf` may give a `NaN` in the penalties / logprobs
_mask_value = -1e9

_sampling_argnames  = None

def build_sampling_params(config,
                          end_ids,
                          pad_token = -1,
                          has_tokenizer     = True,
                          max_beam_width    = 1,
                          with_perf_metrics = False,
                          /,
                          *,

                          num_beams   = None,
                          stop_words  = None,
                          allowed_tokens  = None,
                          banned_tokens   = None,
                          thinking_budget = None,
                          reasoning_token_ids = None,

                          ** kwargs
                         ):
    """
        Builds the `SamplingParams` shared by the requests of a call.

        Arguments (the state of the runtime, positional only : any name may be given in `kwargs`) :
            - config    : the HF config of the model
            - end_ids   : every id ending the generation
            - pad_token : the padding id (`-1` : none)
            - has_tokenizer     : whether the engine has a tokenizer
            - max_beam_width    : the beam width of the engine
            - with_perf_metrics : whether to ask for the metrics of the engine
        Arguments (the call) :
            - num_beams : the number of sequences to return (1 by default)
            - stop_words    : the strings stopping the generation, in the engine
            - allowed_tokens / banned_tokens    : see `_build_embedding_bias`
            - thinking_budget / reasoning_token_ids : see `_build_thinking_budget_processor`
            - kwargs    : the `SamplingParams` fields, under their name or the one of `_rename_params`
    """
    from tensorrt_llm import SamplingParams

    if num_beams is None: num_beams = 1

    params  = {_rename_params.get(k, k) : v for k, v in kwargs.items()}
    if 'include_input_in_output' in params:
        params['exclude_input_from_output'] = not params.pop('include_input_in_output')

    argnames    = _get_sampling_argnames()
    dropped     = [k for k in params if k not in argnames]
    if dropped and logger.isEnabledFor(logging.DEBUG):
        logger.debug('Ignored (non-`SamplingParams`) inference kwargs : {}'.format(dropped))
    params  = {k : v for k, v in params.items() if k in argnames}

    # token ids in, token ids out
    params.update({'add_special_tokens' : False, 'detokenize' : False})
    if with_perf_metrics and 'return_perf_metrics' in argnames:
        params.setdefault('return_perf_metrics', True)

    # /!\ `stop` is only turned into token ids by the LLM API when `end_id` is **None** : the end ids are then all given
    # as `stop_token_ids`
    if stop_words:
        if not has_tokenizer:
            raise ValueError(
                '`stop_words` requires the LLM API tokenizer : load the runtime without '
                '`skip_tokenizer_init` (or enforce them through `stop_condition`)'
            )

        params['stop'] = [stop_words] if isinstance(stop_words, str) else list(stop_words)
        params.pop('end_id', None)
        if end_ids: params.setdefault('stop_token_ids', end_ids)
    elif end_ids:
        params.setdefault('end_id', end_ids[0])
        if len(end_ids) > 1: params.setdefault('stop_token_ids', end_ids[1 :])
        if pad_token != -1: params.setdefault('pad_id', pad_token)
    elif 'end_id' not in params and not has_tokenizer:
        raise ValueError(
            'No end id available : pass the `tokenizer` that encoded the prompt (or an explicit '
            '`end_id`). The checkpoint ships no tokenizer, so the LLM API cannot resolve one by itself'
        )

    if allowed_tokens is not None or banned_tokens is not None:
        params['embedding_bias'] = _build_embedding_bias(
            _get_vocab_size(config), allowed_tokens, end_ids, pad_token = pad_token, banned_tokens = banned_tokens
        )

    if thinking_budget is not None:
        params['logits_processor'] = _add_logits_processor(
            params.get('logits_processor', None),
            _build_thinking_budget_processor(thinking_budget, reasoning_token_ids)
        )

    if num_beams > max_beam_width:
        raise ValueError(
            '`num_beams = {}` exceeds the engine `max_beam_width = {}` : pass '
            '`max_beam_width = {}` when loading the runtime'.format(num_beams, max_beam_width, num_beams)
        )
    if max_beam_width > 1:
        # the pytorch backend runs every request at the width of the engine, greedy ones included : the `num_beams`
        # best sequences are returned
        params.update({'n' : num_beams, 'best_of' : max_beam_width, 'use_beam_search' : True})

    return SamplingParams(** params)

def _build_embedding_bias(vocab_size, allowed_tokens, end_ids = (), *, pad_token = -1, banned_tokens = None):
    """
        The additive `[vocab_size]` mask restricting the generation to `allowed_tokens` (`None` : every token) without
        the `banned_tokens`.

        `allowed_tokens` is a padded batch of encoded answers : its padding is dropped. The `end_ids` are always
        allowed, otherwise the model could not stop after an answer
    """
    import torch

    if allowed_tokens is None:
        bias = torch.zeros((vocab_size, ), dtype = torch.float32)
        return _ban_tokens(bias, banned_tokens, vocab_size)

    allowed     = np.unique(np.asarray(allowed_tokens).reshape(-1))
    if pad_token != -1 and pad_token not in end_ids:
        allowed = allowed[allowed != pad_token]
    allowed     = np.union1d(allowed, np.asarray(list(end_ids), dtype = allowed.dtype))
    if len(allowed) and (allowed.min() < 0 or allowed.max() >= vocab_size):
        raise ValueError('`allowed_tokens` out of the [0, {}) vocab range : [{}, {}]'.format(
            vocab_size, allowed.min(), allowed.max()
        ))

    bias    = torch.full((vocab_size, ), _mask_value, dtype = torch.float32)
    bias[torch.as_tensor(allowed, dtype = torch.long)] = 0.
    return _ban_tokens(bias, banned_tokens, vocab_size)

def _ban_tokens(bias, banned_tokens, vocab_size):
    """ Masks the `banned_tokens` ids in the `embedding_bias` `bias` (in place), returns it """
    import torch

    if banned_tokens is None: return bias
    banned = np.unique(np.asarray(banned_tokens, dtype = np.int64).reshape(-1))
    if len(banned) and (banned.min() < 0 or banned.max() >= vocab_size):
        raise ValueError('`banned_tokens` out of the [0, {}) vocab range : [{}, {}]'.format(
            vocab_size, banned.min(), banned.max()
        ))
    bias[torch.as_tensor(banned, dtype = torch.long)] = _mask_value
    return bias

def _get_vocab_size(config):
    """ The width of the logits (`text_config` : the one of a multimodal model) """
    for candidate in (config, getattr(config, 'text_config', None)):
        vocab_size = getattr(candidate, 'vocab_size', None)
        if vocab_size: return vocab_size

    raise ValueError('Unable to determine the vocab size of the model, required by `allowed_tokens` / `banned_tokens`')

def _build_thinking_budget_processor(thinking_budget, reasoning_token_ids):
    """
        The processor forcing the end of the reasoning block once `thinking_budget` tokens are spent, a block opened by
        the prompt included. `reasoning_token_ids` : its `(start, end)` ids (`SamplingParams.thinking_token_budget`
        would require a `reasoning_parser` to find them)
    """
    from tensorrt_llm.llmapi import ThinkingBudgetLogitsProcessor

    if not reasoning_token_ids or len(reasoning_token_ids) != 2:
        raise ValueError('`thinking_budget` requires the `(start, end)` `reasoning_token_ids`')

    start, end = reasoning_token_ids
    return ThinkingBudgetLogitsProcessor(
        thinking_token_budget   = int(thinking_budget),
        reasoning_start_token_ids   = [int(start)],
        reasoning_end_token_ids     = [int(end)]
    )

def _add_logits_processor(existing, processor):
    """ Chains `processor` after the `existing` `SamplingParams.logits_processor` (if any) """
    if existing is None: return processor
    if isinstance(existing, list): return existing + [processor]
    return [existing, processor]

def _get_sampling_argnames():
    global _sampling_argnames
    if _sampling_argnames is None:
        from tensorrt_llm import SamplingParams

        _sampling_argnames = get_field_names(SamplingParams)
    return _sampling_argnames
