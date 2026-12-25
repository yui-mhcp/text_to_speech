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

import os
import re
import time
import logging
import threading
import numpy as np

from loggers import Timer, timer
from utils.generic_utils import time_to_string
from ..runtime import EngineFailure, ContextLengthError
from ..utils.stop_watcher import StopWatcher
from .base import BaseLLMAPIRuntime
from .checkpoint import is_audio_encoder_decoder, missing_checkpoint_files, resolve_checkpoint
from .engine_config import build_llm_kwargs, to_bytes
from .inputs import PROJECT, install_project_inputs
from .profiling import count_cached_tokens, perf_records, steady_now, summarize_perf_metrics
from .sampling import build_sampling_params
from .stream import APIInferenceStream
from .worker import start_worker_session

logger = logging.getLogger(__name__)

# the error of a request when the event loop of the engine is dead : its worker survives and keeps accepting requests,
# that all fail
_dead_engine_messages   = ('Event loop terminated', 'Event loop shut down')

# the error of a request when its prompt does not fit in the model
_context_length_pattern = re.compile(
    r'maximum context length is (\d+) tokens.*?resulted in (\d+) tokens', re.DOTALL
)

_failure_lock   = threading.Lock()

class TensorRTLLMAPIRuntime(BaseLLMAPIRuntime):
    """
        TRT-LLM runtime based on its **LLM API** (pytorch backend), for the generation : token ids in, token ids out.

        `path` is a HF repo id or a checkpoint directory. The engine runs in a process of its own (an MPI worker), except
        with `use_single_process = True`.

        The generation controls (see `build_sampling_params`) :
            - `allowed_tokens` / `banned_tokens`    -> an additive mask on the logits (`embedding_bias`)
            - `stop_words`      -> stopped in the engine
            - `stop_condition`  -> evaluated here on the decoded text, the request being aborted on match
            - `logits_processors`   -> picklable callbacks, run by the worker
            - `thinking_budget` -> forces the end of the reasoning block

        The only encoder-decoder models supported are the **audio** ones (whisper) : the inputs are then the raw audios,
        and `tokens` the decoder prompts (see `_prepare_audio_prompts`).
    """
    # generation capabilities (see `Runtime`)
    supports_streaming  = True
    supports_guided_decoding    = True
    supports_stop_condition     = True
    supports_stop_words         = True
    supports_thinking_budget    = True
    supports_banned_tokens      = True
    supports_repetition_guard   = True

    def __init__(self, path, ** kwargs):
        super().__init__(path, ** kwargs)

        self._generation_config = None

        # the `last_*` values are per thread, as the runtime is called concurrently
        self._local = threading.local()

        # `callable(record)` called for each completed request with its profiling record (see `perf_records`)
        self.perf_recorder  = None

    @property
    def _args(self):
        """ The resolved configuration of the engine (`TorchLlmArgs`) """
        return getattr(self.engine, 'args', None)

    @property
    def last_perf_metrics(self):
        """ The metrics of the last call of this thread, if it asked for them (see `summarize_perf_metrics`) """
        return getattr(self._local, 'perf_metrics', None)

    @last_perf_metrics.setter
    def last_perf_metrics(self, value):
        self._local.perf_metrics = value

    @property
    def last_cached_tokens(self):
        """ `(cached, prompt)` token counts of each request of the last completed call of this thread """
        return getattr(self._local, 'cached_tokens', None)

    @last_cached_tokens.setter
    def last_cached_tokens(self, value):
        self._local.cached_tokens = value

    @property
    def generation_config(self):
        """ The `generation_config.json` of the checkpoint : the end ids added by a chat model are only there """
        if self._generation_config is None:
            import transformers

            try:
                self._generation_config = transformers.GenerationConfig.from_pretrained(self.checkpoint)
            except Exception as e:
                logger.info('No usable generation config for `{}` : {}'.format(self.path, e))
                self._generation_config = transformers.GenerationConfig()

        return self._generation_config

    @property
    def end_ids(self):
        """ Every id ending the generation, the one of the tokenizer first (a chat model may have several ones) """
        ids = [self.eos_token] if self.eos_token != -1 else []

        eos = getattr(self.generation_config, 'eos_token_id', None)
        if eos is not None:
            if not isinstance(eos, (list, tuple)): eos = [eos]
            ids.extend(int(token) for token in eos)

        return list(dict.fromkeys(ids))

    @property
    def is_multimodal(self):
        return hasattr(self.hf_config, 'vision_config')

    @property
    def is_audio_encoder_decoder(self):
        return is_audio_encoder_decoder(self.hf_config)

    @property
    def supports_multimodal_data(self):
        """ Whether the checkpoint has a vision tower """
        return self.is_multimodal

    @property
    def base_dtype(self):
        """ The float precision of the checkpoint """
        # `torch_dtype` : its name before `transformers` 5
        config  = self.hf_config
        dtype   = getattr(config, 'dtype', None) or getattr(config, 'torch_dtype', None)
        return str(dtype).rsplit('.', 1)[-1] if dtype is not None else 'float32'

    @property
    def max_input_length(self):
        """
            The bound a prompt is checked against (`None` : unknown) : `max_seq_len` with chunked prefill,
            `max_num_tokens` otherwise. `max_input_len` is only checked by the other backends than `pytorch`.

            `max_seq_len` bounds *prompt + generation* : the caller subtracts its generation budget
        """
        args    = self._args
        if args is None: return None

        lengths = []
        if _backend(args) != 'pytorch':
            lengths.append(getattr(args, 'max_input_len', None))
        if getattr(args, 'enable_chunked_prefill', False):
            lengths.append(getattr(args, 'max_seq_len', None))
        else:
            lengths.append(getattr(args, 'max_num_tokens', None))

        lengths = [length for length in lengths if length]
        return min(lengths) if lengths else None

    @property
    def max_seq_len(self):
        """ The bound of *prompt + generation* of a request (`None` : unknown) """
        args = self._args
        if args is None: return None
        return getattr(args, 'max_seq_len', None) or None

    @property
    def failure(self):
        """ The `EngineFailure` of a dead engine, `None` while it is up (or not known to be dead) """
        return getattr(self.engine, '_runtime_failure', None)

    @timer(name = 'TRT-LLM API inference')
    def __call__(self,
                 inputs,
                 *,

                 tokens     = None,
                 streaming  = False,
                 num_beams  = None,

                 tokenizer  = None,
                 stop_words = None,
                 stop_condition = None,
                 allowed_tokens = None,
                 banned_tokens  = None,
                 thinking_budget    = None,
                 reasoning_token_ids    = None,

                 ** kwargs
                ):
        """
            Generates the continuation of a batch of prompts.

            Arguments :
                - inputs    : the token ids (a `(batch, length)` array or lists of ids), or the raw audios
                - tokens    : the decoder prompts of the audios
                - tokenizer : the project `Tokenizer`, required by `stop_condition`
                - kwargs    : the inputs of `prepare_inputs` and the fields of `build_sampling_params`
            Return : the ids `[[ids per sequence] per request]`, or an `APIInferenceStream` when `streaming`
        """
        perf = {
            'enter' : steady_now(), 'keys' : tuple(sorted(kwargs)), 'streaming' : streaming
        } if self.perf_recorder is not None else None

        # a caller that did not call `set_tokens` / `set_tokenizer`
        if tokenizer is not None and self.eos_token in (None, -1):
            self.set_tokens(
                sos_token = tokenizer.sos_token_idx,
                eos_token = tokenizer.eos_token_idx,
                pad_token = tokenizer.blank_token_idx
            )
            self.set_tokenizer(tokenizer)

        self.last_perf_metrics  = None
        self.last_cached_tokens = None

        # a dead engine still accepts requests, each one failing with an obscure error
        if self.failure is not None: self._raise_engine_failure()

        with Timer('prepare inputs'):
            prompts = self.prepare_inputs(inputs, tokens = tokens, ** kwargs)

        if tokens is not None and kwargs.get('max_new_tokens', None) and self.is_audio_encoder_decoder:
            # the positions of the decoder bound *prompt + answer*
            budget  = self.hf_config.max_target_positions - max(
                len(tok) for tok in _normalize_batch_tokens(tokens)
            )
            kwargs['max_new_tokens'] = min(kwargs['max_new_tokens'], budget)

        with Timer('sampling params'):
            sampling_params = self.prepare_sampling_params(
                num_beams   = num_beams,
                stop_words  = stop_words,
                allowed_tokens  = allowed_tokens,
                banned_tokens   = banned_tokens,
                thinking_budget = thinking_budget,
                reasoning_token_ids = reasoning_token_ids,
                ** kwargs
            )
        stop_watcher    = StopWatcher(
            stop_condition, tokenizer, len(prompts)
        ) if stop_condition is not None else None

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug('Calling `TRT-LLM API` inference with lengths {} and {}'.format(
                [
                    len(prompt['prompt_token_ids']) if 'prompt_token_ids' in prompt else prompt['prompt']
                    for prompt in prompts
                ], sampling_params
            ))

        if streaming:
            return self._generate_stream(prompts, sampling_params, stop_watcher, perf = perf)

        t0 = time.perf_counter()
        if stop_watcher is not None:
            # the condition is evaluated during the generation : it is streamed internally
            if perf is not None: perf['streaming'] = 'internal'
            with Timer('engine generate (streamed)'):
                stream = self._generate_stream(prompts, sampling_params, stop_watcher, perf = perf)
                result = stream.consume()
            self.last_perf_metrics = stream.perf_metrics
        else:
            with Timer('engine generate'):
                if perf is not None: perf['submit'] = steady_now()
                try:
                    outputs = self.engine.generate(
                        prompts, sampling_params = sampling_params, use_tqdm = False
                    )
                except Exception as e:
                    self._raise_engine_failure(e)
                    raise
            self.last_perf_metrics = summarize_perf_metrics(outputs)
            self._on_finish(outputs, perf)
            result = [[list(seq.token_ids) for seq in out.outputs] for out in outputs]

        if logger.isEnabledFor(logging.INFO):
            t1 = time.perf_counter()
            n  = sum(sum(len(beam) for beam in beams) for beams in result)
            logger.info('[TRT-LLM API] {} tokens generated in {} ({:.3f} tokens/sec)'.format(
                n, time_to_string(t1 - t0), n / (t1 - t0)
            ))

        return result

    def _generate_stream(self, prompts, sampling_params, stop_watcher = None, *, perf = None):
        if perf is not None: perf['submit'] = steady_now()
        try:
            results = [
                self.engine.generate_async(
                    prompt, sampling_params = sampling_params, streaming = True
                ) for prompt in prompts
            ]
        except Exception as e:
            self._raise_engine_failure(e)
            raise
        return APIInferenceStream(
            results,
            stop_watcher    = stop_watcher,
            on_finish   = lambda results: self._on_finish(results, perf),
            on_error    = self._raise_engine_failure
        )

    def _on_finish(self, results, perf = None):
        """ Records the KV cache reuse of a completed call, and gives its records to the `perf_recorder` """
        self.last_cached_tokens = count_cached_tokens(results)
        if logger.isEnabledFor(logging.INFO):
            logger.info('[TRT-LLM API] KV cache : {} prompt tokens reused'.format(
                ', '.join('{} / {}'.format(cached, prompt) for cached, prompt in self.last_cached_tokens)
            ))

        if perf is None or self.perf_recorder is None: return

        done = steady_now()
        for record in perf_records(results, perf, done):
            try:
                self.perf_recorder(record)
            except Exception as e:
                logger.warning('The `perf_recorder` failed : {}'.format(e))

    def prepare_inputs(self, inputs, *, tokens = None, prompt_table = None, ** kwargs):
        """
            Returns the inputs of the LLM API, one `dict` per request.

            The multimodal items are given as they are, one entry per request (or a single one for all of them) :
                - `multi_modal_data`    : `{'image' : [...], ...}`, the raw items
                - `multi_modal_uuids`   : `{'image' : ['<stable key>', ...]}`, their keys in the KV cache (the hash of
                  their content by default)
                - `mm_processor_kwargs` : the arguments of the HF processor
        """
        if self.is_audio_encoder_decoder:
            return self._prepare_audio_prompts(inputs, tokens)

        if prompt_table is not None:
            raise NotImplementedError(
                'Pre-computed multimodal embeddings (`prompt_table`) are not supported : pass the raw items in '
                '`multi_modal_data`'
            )

        if kwargs.get('multi_modal_data', None) is not None and not self._has_tokenizer():
            # some processors detokenize the prompt : without tokenizer, the request fails in the worker
            raise ValueError(
                '`multi_modal_data` requires the LLM API tokenizer : load the runtime without '
                '`skip_tokenizer_init`'
            )

        prompts = [
            {'prompt_token_ids' : tok} for tok in _normalize_batch_tokens(inputs)
        ]

        for key in ('multi_modal_data', 'multi_modal_uuids', 'mm_processor_kwargs'):
            value = kwargs.get(key, None)
            if value is None: continue

            if not isinstance(value, list): value = [value] * len(prompts)
            assert len(value) == len(prompts), (
                'There should be exactly 1 `{}` per request, got {} for a batch of {}'.format(
                    key, len(value), len(prompts)
            ))
            for prompt, item in zip(prompts, value): prompt[key] = item

        return prompts

    def _prepare_audio_prompts(self, audios, tokens = None):
        """
            Returns the inputs of an audio encoder-decoder (whisper), one `dict` per request.

            Arguments :
                - audios    : the raw audios at the sampling rate of the model (`(batch, samples)`, `(batch, samples, 1)`
                              or a `list`), of at most one window (30 sec) each
                - tokens    : the decoder prompts (one per audio), `None` for the default of the checkpoint
                              (/!\\ english transcription without timestamps)

            The input processor only reads the decoder prompt as **text** : the ids are decoded, special tokens
            included. It must start with `<|startoftranscript|>` (no `<|startofprev|>`).
        """
        if not isinstance(audios, (list, tuple)) and len(np.shape(audios)) == 1: audios = [audios]
        audios  = [np.asarray(audio, dtype = np.float32).reshape(-1) for audio in audios]

        prompts = [''] * len(audios)
        if tokens is not None:
            tokens  = _normalize_batch_tokens(tokens)
            assert len(tokens) == len(audios), (
                'There should be exactly 1 decoder prompt per audio, got {} for {} audios'.format(
                    len(tokens), len(audios)
            ))
            prompts = [
                self.engine.tokenizer.decode(tok, skip_special_tokens = False) for tok in tokens
            ]

        rate    = self.engine.input_processor.sampling_rate
        return [
            {'prompt' : prompt, 'multi_modal_data' : {'audio' : [(audio, rate)]}}
            for prompt, audio in zip(prompts, audios)
        ]

    def prepare_sampling_params(self, ** kwargs):
        """ The `SamplingParams` of a call (see `build_sampling_params`) """
        return build_sampling_params(
            self.hf_config,
            self.end_ids,
            self.pad_token,
            self._has_tokenizer(),
            getattr(self._args, 'max_beam_width', None) or 1,
            self.perf_recorder is not None,
            ** kwargs
        )

    def _has_tokenizer(self):
        return getattr(self.engine, 'tokenizer', None) is not None

    def get_iteration_stats(self, timeout = 0.1):
        """
            Drains the statistics of the engine iterations since the previous call, a `list` of `dict` (timings, KV
            cache usage, recurrent-state snapshots). They require `enable_iter_perf_stats = True` at load time (`[]`
            otherwise), and only a bounded number of iterations is kept
        """
        if self.engine is None or not getattr(self._args, 'enable_iter_perf_stats', False):
            return []
        return list(self.engine.get_stats(timeout = timeout))

    def check_health(self):
        """ `False` for an engine known to be dead (a dead event loop is only found by the requests it fails) """
        return self.engine is not None and self._diagnose() is None

    def _diagnose(self, error = None):
        """
            Returns the `EngineFailure` of the engine if it is dead, `None` otherwise ; `error` is the error of a
            request, which may reveal it. The failure is kept on the engine, shared by its runtimes, and only notified
            by the first diagnosis
        """
        engine = self.engine
        if engine is None: return None

        failure = getattr(engine, '_runtime_failure', None)
        if failure is not None: return failure

        reason = _dead_engine_reason(engine, error)
        if reason is None: return None

        with _failure_lock:
            failure = getattr(engine, '_runtime_failure', None)
            if failure is not None: return failure
            failure = engine._runtime_failure = EngineFailure(
                'The engine `{}` is dead : {}'.format(self.path, reason)
            )

        self._notify_engine_failure(failure)
        return failure

    def _raise_engine_failure(self, error = None):
        """
            Raises an `EngineFailure` if the engine is dead, or a `ContextLengthError` if the `error` of a request is the
            rejection of its prompt
        """
        failure = self._diagnose(error)
        # a new instance per raise : each caller (thread) gets its own traceback
        if failure is not None: raise EngineFailure(str(failure)) from error

        match = _context_length_pattern.search(str(error)) if error is not None else None
        if match is not None:
            raise ContextLengthError(
                str(error), max_length = int(match.group(1)), n_tokens = int(match.group(2))
            ) from error

    @staticmethod
    def load_engine(path,
                    *,

                    use_single_process  = False,

                    use_hf_processor    = False,
                    image_cache_size    = None,

                    ** kwargs
                   ):
        """
            Instantiates the `LLM`.

            Arguments :
                - path  : HF repo id or checkpoint directory
                - use_single_process    : runs the engine in this process, without MPI worker
                - use_hf_processor  : keeps the tokenizer and the input processor of `transformers`, instead of those of
                                      the project (same inputs, slower to load : see `inputs`)
                - image_cache_size  : the budget of the preprocessed images, in bytes, Mb or Gb (`0` : no cache)
                - kwargs    : the KV cache and the `LLM` arguments (see `build_llm_kwargs`)
        """
        import transformers

        # read at the import of `tensorrt_llm`
        if use_single_process: os.environ['TLLM_WORKER_USE_SINGLE_PROCESS'] = '1'

        from tensorrt_llm import LLM

        path    = resolve_checkpoint(path)

        # a directory is the one of the caller : nothing completes it
        missing = missing_checkpoint_files(path) if os.path.isdir(path) else []
        if missing:
            raise ValueError('The checkpoint `{}` is incomplete : {} is/are missing.{}'.format(
                path, ', '.join(missing),
                '\nRun `snapshot_download(<repo id>, allow_patterns = ["*.json"])` to complete '
                'a partially downloaded snapshot.'
            ))

        config  = transformers.AutoConfig.from_pretrained(path)
        if getattr(config, 'is_encoder_decoder', False) and not is_audio_encoder_decoder(config):
            raise NotImplementedError(
                'The only encoder-decoder models supported by `TensorRTLLMAPIRuntime` are the audio ones (whisper)'
            )

        kwargs  = build_llm_kwargs(path, config, ** kwargs)
        inputs  = install_project_inputs(
            path,
            kwargs,
            use_hf_processor    = use_hf_processor,
            image_cache_size    = to_bytes(image_cache_size) if image_cache_size is not None else None
        )

        session = start_worker_session(kwargs, project_processor = inputs == PROJECT, model_dir = path)
        if session is None: return LLM(model = path, ** kwargs)

        try:
            engine = LLM(model = path, _mpi_session = session, ** kwargs)
        except BaseException:
            session.shutdown(wait = False)
            raise
        # `LLM.shutdown` leaves an external session running : it is handed over to the engine
        engine._owns_mpi_session = True
        return engine

def _dead_engine_reason(engine, error = None):
    """
        Why `engine` (a `LLM`) is dead, `None` if it is not known to be : from the `error` of a request, else from the
        health check of its executor (whose own errors are ignored)
    """
    if error is not None:
        message = str(error)
        if type(error).__name__ == 'EngineDeadError': return message or 'its worker process exited'
        if any(marker in message for marker in _dead_engine_messages): return message[:500]

    check_health = getattr(getattr(engine, '_executor', None), 'check_health', None)
    if not callable(check_health): return None

    try:
        if check_health(): return None
    except Exception as e:
        logger.warning('The health check of the engine failed : {}'.format(e))
        return None
    return str(getattr(engine._executor, '_fatal_error', None) or 'its executor is shut down')[:500]

def _backend(args):
    """ The backend of the engine `args` : `pytorch` (also the one of a `TorchLlmArgs` without this field), or another """
    backend = getattr(args, 'backend', None)
    if backend is None and type(args).__name__ == 'TorchLlmArgs': backend = 'pytorch'
    return backend

def _normalize_batch_tokens(tokens):
    """ Converts `tokens` (an array, a sequence of ids or a batch of them) to a batch of `List[int]` """
    if not isinstance(tokens, list): tokens = tokens.tolist()
    if not isinstance(tokens[0], list) and not hasattr(tokens[0], 'shape'):
        tokens = [tokens]
    return [tok if isinstance(tok, list) else np.asarray(tok).tolist() for tok in tokens]
