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

import logging
import threading

from tensorrt_llm.llmapi.tokenizer import TokenizerBase

logger = logging.getLogger(__name__)

class RuntimeTokenizer(TokenizerBase):
    """
        The `TokenizerBase` given to the LLM API (`LLM(tokenizer = ...)`), backed by the project
        `Tokenizer` of the model rather than by the `transformers` tokenizer of the checkpoint.

        The `LLM` needs its tokenizer at construction, while the model's own `Tokenizer` is only
        known by the caller : the adapter is created **unbound** by `load_engine`, then bound to
        the model's tokenizer (`bind`, see `BaseLLMAPIRuntime.set_tokenizer`). Nothing reads
        it in between : the `LLM` only stores it, and the input processor only uses it per request.

        The parent process only needs a handful of operations from it, all served by the project
        `Tokenizer` once bound :
            - `encode` : the `stop` strings of the `SamplingParams` (`SamplingParams._setup`), the
              text prompts of the input processor
            - `eos_token_id` / `pad_token_id` : the default `end_id` / `pad_id`
            - `decode` (without `skip_special_tokens`) : the decoder prompts of an audio model
        Anything else, and any call with an option the project `Tokenizer` has no equivalent for
        (`truncation`, `skip_special_tokens`, ...), is delegated to the `transformers` tokenizer,
        loaded on its first use only (`tokenizer`, the attribute name the LLM API expects). An
        unbound adapter therefore behaves exactly like the default LLM API tokenizer, its loading
        cost aside.

        `pad_token_id` : a checkpoint without pad token gets the end-of-sequence one as project
        `pad_token`, where `transformers` returns `None`. Both lead to the same `pad_id`, as
        `SamplingParams._setup` falls back to `end_id` for a `None` one.

        Never shipped to the worker : the `LLM` arguments holding it are pickled to the MPI worker,
        which has no use for a tokenizer (the LLM API already strips it from the worker kwargs, for
        the same reason). It is pickled as `None`, the value an `LLM` built without `tokenizer`
        would send. `copy` / `deepcopy` return the instance itself.
    """
    def __init__(self, model_dir, tokenizer = None, *, trust_remote_code = True, use_fast = True):
        # `PreTrainedTokenizerBase.__init__` is skipped on purpose : it expects the configuration
        # of a `transformers` tokenizer, which is exactly what this class avoids loading
        self._model_dir = model_dir
        self._trust_remote_code = trust_remote_code
        self._use_fast  = use_fast

        self._project   = None
        self._hf_tokenizer  = None
        self._hf_lock   = threading.Lock()

        if tokenizer is not None: self.bind(tokenizer)

    def bind(self, tokenizer):
        """ Binds the project `Tokenizer` serving the requests (the one encoding the prompts) """
        self._project = tokenizer

    @property
    def is_bound(self):
        return self._project is not None

    @property
    def tokenizer(self):
        """ The `transformers` tokenizer of the checkpoint, loaded on first use """
        if self._hf_tokenizer is None:
            with self._hf_lock:
                if self._hf_tokenizer is None:
                    from tensorrt_llm.tokenizer import load_hf_tokenizer

                    logger.info('Loading the `transformers` tokenizer of `{}`'.format(self._model_dir))
                    self._hf_tokenizer = load_hf_tokenizer(
                        self._model_dir,
                        trust_remote_code   = self._trust_remote_code,
                        use_fast    = self._use_fast
                    ).tokenizer
        return self._hf_tokenizer

    @property
    def name_or_path(self):
        return self._model_dir

    @property
    def eos_token_id(self):
        if self._project is None: return self.tokenizer.eos_token_id
        return _token_id(self._project.eos_token_idx)

    @property
    def pad_token_id(self):
        if self._project is None: return self.tokenizer.pad_token_id
        return _token_id(self._project.blank_token_idx)

    @property
    def vocab_size(self):
        return len(self)

    def __len__(self):
        if self._project is None: return len(self.tokenizer)
        return len(self._project)

    def encode(self, text, *args, add_special_tokens = True, **kwargs):
        if self._project is None or args or kwargs or not isinstance(text, str):
            return self.tokenizer.encode(text, *args, add_special_tokens = add_special_tokens, **kwargs)

        # `None` : the project default, i.e. the special tokens the `transformers` post-processor
        # adds (see `Tokenizer.from_transformers_pretrained`)
        add = None if add_special_tokens else False
        return self._project.encode(text, add_sos = add, add_eos = add, return_type = 'list')

    def decode(self, token_ids, *args, skip_special_tokens = False, **kwargs):
        if self._project is None or args or kwargs or skip_special_tokens:
            return self.tokenizer.decode(
                token_ids, *args, skip_special_tokens = skip_special_tokens, **kwargs
            )
        return self._project.decode_ids(_to_list(token_ids))

    def __call__(self, text, *args, **kwargs):
        add_special_tokens  = kwargs.pop('add_special_tokens', True)
        return_tensors  = kwargs.pop('return_tensors', None)
        if self._project is None or args or kwargs or not isinstance(text, str):
            return self.tokenizer(
                text, *args, add_special_tokens = add_special_tokens, return_tensors = return_tensors,
                **kwargs
            )

        from transformers import BatchEncoding

        ids     = self.encode(text, add_special_tokens = add_special_tokens)
        data    = {'input_ids' : ids, 'attention_mask' : [1] * len(ids)}
        # a tensor output is batched, like the `transformers` one
        if return_tensors is not None: data = {k : [v] for k, v in data.items()}
        return BatchEncoding(data, tensor_type = return_tensors)

    def num_special_tokens_to_add(self, pair = False):
        if self._project is None or pair: return self.tokenizer.num_special_tokens_to_add(pair)
        return len(self.encode(''))

    def convert_tokens_to_ids(self, tokens, *args, **kwargs):
        if self._project is not None and not args and not kwargs:
            if isinstance(tokens, str) and tokens in self._project:
                return self._project[tokens]
            elif isinstance(tokens, (list, tuple)) and all(tok in self._project for tok in tokens):
                return [self._project[tok] for tok in tokens]
        return self.tokenizer.convert_tokens_to_ids(tokens, *args, **kwargs)

    def convert_ids_to_tokens(self, ids, *args, **kwargs):
        return self.tokenizer.convert_ids_to_tokens(ids, *args, **kwargs)

    def batch_encode_plus(self, texts, *args, **kwargs):
        # `transformers` 5 removed `batch_encode_plus` : `__call__` has the same signature
        return self.tokenizer(texts, *args, **kwargs)

    def get_vocab(self):
        return self.tokenizer.get_vocab()

    @property
    def all_special_ids(self):
        return self.tokenizer.all_special_ids

    @property
    def all_special_tokens(self):
        return self.tokenizer.all_special_tokens

    def get_chat_template(self, chat_template = None, tools = None):
        return self.tokenizer.get_chat_template(chat_template, tools)

    def apply_chat_template(self, conversation, *args, **kwargs):
        return self.tokenizer.apply_chat_template(conversation, *args, **kwargs)

    def __reduce__(self):
        return (type(None), ())

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __repr__(self):
        return '{}(model_dir = {}, bound = {})'.format(
            self.__class__.__name__, self._model_dir, self.is_bound
        )

def _token_id(idx):
    """ The project tokenizers return `-1` for a missing special token, `transformers` `None` """
    return None if idx is None or idx < 0 else int(idx)

def _to_list(token_ids):
    if hasattr(token_ids, 'tolist'): token_ids = token_ids.tolist()
    return [int(t) for t in token_ids]
