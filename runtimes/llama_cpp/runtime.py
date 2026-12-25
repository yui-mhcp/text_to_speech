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

import io
import time
import base64
import logging
import threading
import numpy as np

from loggers import timer
from utils.generic_utils import time_to_string
from ..runtime import Runtime, EngineFailure
from ..utils.stop_watcher import StopWatcher
from .server import connect, model_args

logger = logging.getLogger(__name__)

_default_max_seq_len    = 16384
_default_max_batch_size = 2
# the host memory (Mb) where the server keeps the prompts evicted from its slots
_default_cache_ram      = 2048

# runtime kwargs -> fields of the `/completion` request
_sampling_params    = {
    'temperature'   : 'temperature',
    'top_k'     : 'top_k',
    'top_p'     : 'top_p',
    'min_p'     : 'min_p',
    'seed'      : 'seed',
    'random_seed'   : 'seed',
    'repetition_penalty'    : 'repeat_penalty',
    'presence_penalty'      : 'presence_penalty',
    'frequency_penalty'     : 'frequency_penalty'
}
_penalties  = ('repetition_penalty', 'presence_penalty', 'frequency_penalty')
# always sent, as the server has defaults of its own (`top_k = 40`, `min_p = 0.05`...) : a request that sets none is
# greedy, without penalty
_default_sampling   = {
    'temperature'   : 0.,
    'top_k'     : 0,
    'top_p'     : 1.,
    'min_p'     : 0.,
    'repeat_penalty'    : 1.,
    'presence_penalty'  : 0.,
    'frequency_penalty' : 0.,
    'repeat_last_n'     : 0
}

# The placeholder of an image in the prompts of a model (its delimiters included : the server adds them by itself), and
# the side (in pixels) of the square covered by one of its tokens
_image_placeholders = {
    '<|vision_start|><|image_pad|><|vision_end|>'   : 32
}

# the usual end tokens of the chat models, looked for in the vocabulary (next to its `eos_token`)
_end_tokens = ('<|im_end|>', '<|endoftext|>', '<|eot_id|>', '<|end_of_text|>', '<end_of_turn>', '<|return|>')

_finish_reasons = {'eos' : 'stop', 'word' : 'stop', 'limit' : 'length'}

class LlamaCppRuntime(Runtime):
    """
        llama.cpp runtime (GGUF models, on GPU and / or CPU), through its HTTP server `llama-server` : it needs no
        deep learning framework in this process.

        `path` is either :
            - a Hugging Face repo (`user/model-GGUF:Q4_K_M`) or a `.gguf` file : the server is started by the runtime,
              and stopped with it (see `LlamaServer`)
            - the URL of a running server, whose settings are its own

        The interface is the one of `TensorRTLLMAPIRuntime` : token ids in, token ids out, the tokenizer of the
        project being the only one used for the text. The ids of a prompt are sent as they are, except a prompt with
        images, which the server only accepts as text (`_build_image_prompt`).

        The generation controls :
            - `allowed_tokens`  -> a grammar made of token ids
            - `banned_tokens`   -> a `logit_bias` of `false`
            - `min_new_tokens`  -> a generation ending too early is resumed, its end tokens banned up to the minimum
            - `stop_words` / `stop_condition`   -> evaluated here on the decoded text (`StopWatcher`)
        The beam search and the logits processors have no equivalent.
    """
    supports_streaming  = True
    supports_guided_decoding    = True
    supports_stop_condition     = True
    supports_stop_words         = True
    supports_banned_tokens      = True

    def __init__(self, path, *, image_placeholder = None, kv_cache_enable_block_reuse = True, ** kwargs):
        super().__init__(path, ** kwargs)

        self.tokenizer  = None
        self.cache_prompt   = kv_cache_enable_block_reuse
        self.image_placeholders = {image_placeholder : None} if image_placeholder else _image_placeholders

        # sticky : the failure of a dead server, raised by every next request
        self.failure    = None
        self._lock      = threading.Lock()
        # per thread, as the memory workers call the runtime concurrently with the conversation
        self._local     = threading.local()

        self.sos_token  = -1
        self.eos_token  = -1
        self.pad_token  = -1
        self._end_ids   = []

    @property
    def last_cached_tokens(self):
        """ `(cached, prompt)` token counts of each request of the last completed call of this thread """
        return getattr(self._local, 'cached_tokens', None)

    @property
    def last_perf_metrics(self):
        """ The timings given by the server for each request of the last completed call of this thread """
        return getattr(self._local, 'perf_metrics', None)

    @property
    def end_ids(self):
        """ The ids ending the generation, the one of the tokenizer first """
        return list(self._end_ids)

    @property
    def max_seq_len(self):
        """ The bound of *prompt + generation* of a request (the context of a slot) """
        return self.engine.props.get('default_generation_settings', {}).get('n_ctx', None)

    @property
    def max_input_length(self):
        return self.max_seq_len

    @property
    def max_batch_size(self):
        """ The number of requests served in parallel (the next ones wait) """
        return self.engine.props.get('total_slots', None)

    @property
    def supports_multimodal_data(self):
        """ Whether the server has a vision projector """
        return bool(self.engine.props.get('modalities', {}).get('vision', False))

    def set_tokens(self, sos_token = None, eos_token = None, pad_token = None):
        if sos_token not in (-1, None): self.sos_token = sos_token
        if pad_token not in (-1, None): self.pad_token = pad_token
        if eos_token not in (-1, None):
            self.eos_token = eos_token
            self.add_end_id(eos_token, first = True)

    def set_tokenizer(self, tokenizer):
        if tokenizer is None or self.tokenizer is not None: return
        self.tokenizer = tokenizer
        # `Tokenizer.__getitem__` would encode the text of a missing one
        for token in _end_tokens:
            if token in tokenizer: self.add_end_id(tokenizer[token])

    def add_end_id(self, token, *, first = False):
        token = int(token)
        with self._lock:
            ids = [i for i in self._end_ids if i != token]
            self._end_ids = [token] + ids if first else ids + [token]

    def check_health(self):
        return self.engine is not None and self.failure is None and self.engine.exit_reason() is None

    def on_error(self, error):
        """ Keeps the failure of a dead server (`on_engine_failure` is called once) """
        if not isinstance(error, EngineFailure): return
        with self._lock:
            if self.failure is not None: return
            self.failure = error

        self._notify_engine_failure(error)

    def release(self):
        """ Stops the server, if it has been started by the runtime """
        engine = super().release()
        if engine is not None: engine.stop()

    @timer(name = 'llama.cpp inference')
    def __call__(self,
                 inputs,
                 *,

                 streaming  = False,
                 tokenizer  = None,

                 num_beams  = None,
                 max_new_tokens = None,
                 min_new_tokens = None,

                 stop_words = None,
                 stop_condition = None,
                 allowed_tokens = None,
                 banned_tokens  = None,

                 multi_modal_data   = None,

                 ** kwargs
                ):
        """
            Generates the continuation of a batch of prompts (a padding-free `(batch, length)` array, or lists of ids).

            Return : the ids `[[ids] per request]`, or a `LlamaCppStream` when `streaming`
        """
        if self.failure is not None: raise EngineFailure(str(self.failure))

        if num_beams is not None and num_beams > 1:
            raise NotImplementedError('The `llama_cpp` runtime has no beam search (`num_beams = {}`)'.format(num_beams))
        for name in ('logits_processors', 'thinking_budget', 'prompt_table'):
            if kwargs.pop(name, None) is not None:
                raise NotImplementedError('`{}` is not supported by the `llama_cpp` runtime'.format(name))

        if tokenizer is not None and self.tokenizer is None:
            self.set_tokens(tokenizer.sos_token_idx, tokenizer.eos_token_idx, tokenizer.blank_token_idx)
            self.set_tokenizer(tokenizer)
        tokenizer = tokenizer or self.tokenizer
        if tokenizer is None: raise ValueError('The `llama_cpp` runtime requires a `tokenizer`')

        prompts = self.prepare_inputs(inputs, tokenizer, multi_modal_data)
        params  = self.prepare_sampling_params(
            allowed_tokens = allowed_tokens, banned_tokens = banned_tokens, ** kwargs
        )
        condition   = _merge_conditions(stop_words, stop_condition)

        stream = LlamaCppStream(
            self,
            [
                _Completion(
                    self, prompt, params, tokenizer,
                    max_new_tokens = max_new_tokens, min_new_tokens = min_new_tokens
                ) for prompt in prompts
            ],
            stop_watcher = StopWatcher(condition, tokenizer, len(prompts)) if condition is not None else None
        )
        if streaming: return stream

        t0 = time.perf_counter()
        result = stream.consume()
        if logger.isEnabledFor(logging.INFO):
            t1 = time.perf_counter()
            n  = sum(len(beam) for beams in result for beam in beams)
            logger.info('[llama.cpp] {} tokens generated in {} ({:.3f} tokens/sec)'.format(
                n, time_to_string(t1 - t0), n / (t1 - t0)
            ))
        return result

    def prepare_inputs(self, inputs, tokenizer, multi_modal_data = None):
        """ The `_Prompt` of each request """
        if not isinstance(inputs, list): inputs = np.asarray(inputs).tolist()
        if not inputs or not (isinstance(inputs[0], list) or hasattr(inputs[0], 'shape')): inputs = [inputs]
        inputs = [[int(token) for token in tokens] for tokens in inputs]

        if multi_modal_data is None: return [_Prompt(tokens) for tokens in inputs]

        if not isinstance(multi_modal_data, list): multi_modal_data = [multi_modal_data] * len(inputs)
        return [
            self._build_image_prompt(tokens, data, tokenizer) if data else _Prompt(tokens)
            for tokens, data in zip(inputs, multi_modal_data)
        ]

    def _build_image_prompt(self, tokens, data, tokenizer):
        """
            The prompt of a request with images : its text, each placeholder being replaced by the media marker of the
            server. The special tokens are kept in the text, which the server encodes with them. Those written by the
            user are already broken by the tokenizer (`escape_special_tokens`), and the marker is random
        """
        unknown = [k for k, items in data.items() if k != 'image' and items]
        if unknown: raise NotImplementedError('`llama_cpp` only supports images, got {}'.format(unknown))

        images = list(data.get('image', None) or [])
        if not images: return _Prompt(tokens)

        text = tokenizer.decode_ids(tokens)
        placeholder = next((p for p in self.image_placeholders if p in text), None)
        if placeholder is None or text.count(placeholder) != len(images):
            raise ValueError('{} image(s) for {} placeholder(s) in the prompt (known : {})'.format(
                len(images), text.count(placeholder) if placeholder else 0, tuple(self.image_placeholders)
            ))

        size, expected = self.image_placeholders[placeholder], None
        if size:
            expected = len(tokens) - len(images) + sum(
                (image.shape[0] // size) * (image.shape[1] // size) for image in images
            )
        return _Prompt(
            tokens,
            text    = text.replace(placeholder, self.engine.props['media_marker']),
            images  = [_encode_image(image) for image in images],
            expected_length = expected
        )

    def prepare_sampling_params(self, *, allowed_tokens = None, banned_tokens = None, ** kwargs):
        """ The fields of the `/completion` request, the prompt and its length excepted """
        params = {** _default_sampling, 'cache_prompt' : self.cache_prompt}

        ignored = []
        for key, value in kwargs.items():
            if key not in _sampling_params:
                ignored.append(key)
            elif value is not None:
                params[_sampling_params[key]] = value
        if ignored: logger.debug('Ignored inference kwargs : {}'.format(ignored))
        # a penalty covers the whole context
        if any(kwargs.get(key, None) for key in _penalties): params['repeat_last_n'] = self.max_seq_len or 0
        # 0 is the greedy decoding, whatever the other parameters
        params['temperature'] = max(0., float(params['temperature']))

        banned = set(np.asarray(banned_tokens).reshape(-1).tolist()) if banned_tokens is not None else set()
        if banned: params['logit_bias'] = _ban(banned)
        if allowed_tokens is not None:
            # a padded batch of encoded answers. The end of the generation is always allowed by the grammar, once a
            # token has been generated
            excluded = {self.pad_token, * self._end_ids, * banned}
            allowed  = sorted(set(np.asarray(allowed_tokens).reshape(-1).tolist()) - excluded)
            if not allowed: raise ValueError('`allowed_tokens` has no token to generate')
            params['grammar'] = 'root ::= <[{}]>+'.format(','.join(str(int(token)) for token in allowed))

        return params

    @staticmethod
    def load_engine(path,
                    *,

                    max_seq_len     = _default_max_seq_len,
                    max_batch_size  = _default_max_batch_size,
                    n_gpu_layers    = None,
                    cache_ram       = _default_cache_ram,
                    mmproj          = None,
                    server_args     = (),

                    api_key         = None,
                    server_path     = None,
                    startup_timeout = None,
                    request_timeout = None,

                    ** kwargs
                   ):
        """
            Connects to the server of `path` (an URL), or starts it (see the class docstring).

            Arguments (the first ones only apply to a started server) :
                - max_seq_len   : the length of *prompt + generation* of a request
                - max_batch_size    : the number of requests served in parallel, each one with its own context
                - n_gpu_layers  : the number of layers on the GPU (by default, as many as its free memory allows)
                - cache_ram     : the host memory (in Mb) for the prompts evicted from the slots
                - mmproj        : the vision projector (see `model_args`)
                - server_args   : any other argument of `llama-server`
                - api_key       : the key of a running server (`$LLAMA_API_KEY` by default)
                - server_path   : the `llama-server` binary (see `find_server`)
        """
        if kwargs: logger.debug('Ignored arguments : {}'.format(tuple(kwargs)))

        args = model_args(path, mmproj) + [
            '-c', max_seq_len * max_batch_size, '-np', max_batch_size, '--cache-ram', cache_ram
        ]
        if n_gpu_layers is not None: args += ['-ngl', n_gpu_layers]
        return connect(
            path, [* args, * server_args],
            api_key = api_key, server_path = server_path, startup_timeout = startup_timeout, timeout = request_timeout
        )

class LlamaCppStream:
    """
        The generation of a batch of requests, with the interface of `APIInferenceStream` : its iteration yields the
        **cumulated** `[[ids] per request]` at each step, `abort()` stops the requests, and `tokens` holds the last
        ids. The requests are sent at the creation of the stream.
    """
    def __init__(self, runtime, requests, *, stop_watcher = None):
        self.runtime    = runtime
        self.requests   = requests
        self.stop_watcher   = stop_watcher

        self._aborted   = False
        self._outputs   = None

        try:
            for request in requests: request.start()
        except Exception as e:
            self._fail(e)

    @property
    def tokens(self):
        return self._outputs

    @property
    def finish_reasons(self):
        """ Why each request ended (`length`, `stop`, `cancelled`), `None` while it is running """
        return [[request.finish_reason] for request in self.requests]

    @property
    def perf_metrics(self):
        return [request.timings for request in self.requests]

    def __iter__(self):
        pending = list(range(len(self.requests)))
        try:
            while pending and not self._aborted:
                progressed = False
                for i in tuple(pending):
                    request = self.requests[i]
                    if not request.step():
                        pending.remove(i)
                        continue

                    progressed = True
                    if self.stop_watcher is not None and self.stop_watcher.should_stop(i, request.tokens):
                        request.abort()
                        pending.remove(i)

                if progressed:
                    self._outputs = [[list(request.tokens)] for request in self.requests]
                    yield self._outputs
        except Exception as e:
            self._fail(e)

        # a last token may have been removed (an end token unknown until then)
        self._outputs = [[list(request.tokens)] for request in self.requests]
        if not self._aborted: self._on_finish()

    def _fail(self, error):
        self.abort()
        self.runtime.on_error(error)
        raise error

    def _on_finish(self):
        local = self.runtime._local
        local.perf_metrics  = self.perf_metrics
        local.cached_tokens = [(request.n_cached, request.n_prompt) for request in self.requests]
        logger.info('[llama.cpp] KV cache : {} prompt tokens reused'.format(
            ', '.join('{} / {}'.format(* counts) for counts in local.cached_tokens)
        ))

    def consume(self):
        for _ in self: pass
        return self._outputs

    def abort(self):
        if self._aborted: return
        self._aborted = True
        for request in self.requests: request.abort()

    def is_aborted(self):
        return self._aborted

class _Prompt:
    """ A prompt : its `tokens`, or its `text` with the `images` (base64) of its media markers """
    def __init__(self, tokens, *, text = None, images = None, expected_length = None):
        self.tokens = tokens
        self.text   = text
        self.images = images
        # the length of the prompt with its images, as counted by the model (`None` : unknown)
        self.expected_length    = expected_length

    def build(self, generated, tokenizer):
        """ The `prompt` field of the request continuing the `generated` tokens """
        if self.text is None: return self.tokens + generated
        return {
            'prompt_string'     : self.text + (tokenizer.decode_ids(generated) if generated else ''),
            'multimodal_data'   : self.images
        }

class _Completion:
    """
        A generation : one `/completion` request, or several ones when it ends before `min_new_tokens` : it is then
        resumed with its end tokens banned up to this minimum, and without this ban afterwards
    """
    def __init__(self, runtime, prompt, params, tokenizer, *, max_new_tokens = None, min_new_tokens = None):
        self.runtime    = runtime
        self.prompt     = prompt
        self.params     = params
        self.tokenizer  = tokenizer
        self.max_new_tokens = max_new_tokens
        self.min_new_tokens = min(min_new_tokens or 0, max_new_tokens or min_new_tokens or 0)
        # an answer ended by its grammar is complete (and the server refuses to ban the end tokens with a grammar)
        if 'grammar' in params: self.min_new_tokens = 0

        self.tokens     = []
        self.timings    = None
        self.n_prompt   = None
        self.n_cached   = None
        self.finish_reason  = None

        self._aborted   = False
        self._forced    = False # whether the end tokens are banned in the current request
        self._response  = None
        self._events    = None
        self._last      = None  # the last token of the current request
        self._n_predicted   = 0 # the number of tokens of the current request, as counted by the server

    def start(self, *, forced = False):
        limit = self.min_new_tokens if forced else self.max_new_tokens
        body  = {
            ** self.params,
            'prompt'    : self.prompt.build(self.tokens, self.tokenizer),
            'n_predict' : limit - len(self.tokens) if limit is not None else -1,
            'stream'    : True
        }
        if forced: body['logit_bias'] = body.get('logit_bias', []) + _ban(self.runtime.end_ids)

        self._last, self._n_predicted, self._forced = None, 0, forced
        self._response  = self.runtime.engine.open('POST', '/completion', body)
        self._events    = self._response.events()
        # aborted by another thread in the meantime
        if self._aborted: self._response.abort()

    def step(self):
        """ Waits for the next token(s) : `False` when the generation is finished """
        while self.finish_reason is None:
            event = next(self._events, None)
            if self._aborted: break
            if event is None: raise ConnectionError('The stream of `llama-server` ended before its generation')

            if event.get('stop', False):
                self._on_end(event)
            elif self._add_tokens(event):
                return True

        return False

    def _add_tokens(self, event):
        tokens  = event.get('tokens', None) or []
        if not tokens: return False

        # a token ending in the middle of a character is not sent by the server : its id is only seen as a hole in the
        # count, but the text of the next event is complete
        n_predicted = event.get('tokens_predicted', None) or self._n_predicted + len(tokens)
        n_new, self._n_predicted = n_predicted - self._n_predicted, n_predicted
        self._last  = tokens[-1]
        if n_new > len(tokens) and event.get('content', None):
            tokens = self.tokenizer.encode(
                event['content'], add_sos = False, add_eos = False, return_type = 'list'
            )

        end_ids = self.runtime.end_ids
        tokens  = [int(token) for token in tokens if token not in end_ids]
        self.tokens.extend(tokens)
        return len(tokens) > 0

    def _on_end(self, event):
        self.timings = event.get('timings', None)
        if self.n_prompt is None:
            self.n_prompt   = event.get('tokens_evaluated', None)
            self.n_cached   = (self.timings or {}).get('cache_n', None)
            self._check_length()

        reason = event.get('stop_type', None)
        if reason == 'eos' and self._last is not None and self._last not in self.runtime.end_ids:
            # an end token of the model that the tokenizer does not declare
            self.runtime.add_end_id(self._last)
            if self.tokens and self.tokens[-1] == self._last: self.tokens.pop()

        n = len(self.tokens)
        if reason == 'eos' and not self._forced and n < self.min_new_tokens:
            self.start(forced = True)
        elif reason == 'limit' and self._forced and not event.get('truncated', False) and (
                self.max_new_tokens is None or n < self.max_new_tokens):
            self.start()
        else:
            self.finish_reason = _finish_reasons.get(reason, reason)

    def _check_length(self):
        expected = self.prompt.expected_length
        if expected is None or self.n_prompt is None or expected == self.n_prompt: return
        logger.warning('The images of the prompt are not resized as expected : {} tokens, {} expected'.format(
            self.n_prompt, expected
        ))

    def abort(self):
        if self._aborted or self.finish_reason is not None: return
        self._aborted = True
        self.finish_reason = 'cancelled'
        if self._response is not None: self._response.abort()

def _ban(tokens):
    return [[int(token), False] for token in sorted(tokens)]

def _merge_conditions(stop_words, stop_condition):
    """ The `stop_condition` also matching any of the `stop_words` """
    if not stop_words: return stop_condition

    import re

    words = [stop_words] if isinstance(stop_words, str) else list(stop_words)
    if stop_condition is None: return '|'.join(re.escape(word) for word in words)

    condition = stop_condition
    if isinstance(condition, str): condition = lambda text: re.search(stop_condition, text) is not None
    return lambda text: any(word in text for word in words) or condition(text)

def _encode_image(image):
    """ The base64 PNG (lossless) of a `(H, W, 3)` `np.uint8` image """
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.asarray(image)).save(buffer, format = 'PNG', compress_level = 1)
    return base64.b64encode(buffer.getvalue()).decode('ascii')
