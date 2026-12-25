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
import numpy as np

from loggers import timer
from ..runtime import Runtime, ContextLengthError
from .server import connect, model_args

logger = logging.getLogger(__name__)

_default_max_seq_len    = 8192
_default_max_batch_size = 8

class LlamaCppEmbeddingRuntime(Runtime):
    """
        llama.cpp runtime for the **embedding** models (e.g. BGE-M3), through a `llama-server --embedding` : `path` and
        the server are those of `LlamaCppRuntime`, which serves the generation.

        A server either generates or embeds : a language model and its embedder are two servers.
        The pooling is the one declared by the GGUF file, and the embeddings are L2-normalized.
        Selected by `build_runtime('llama_cpp', path, encode_only = True)`.
    """
    def __init__(self, path, ** kwargs):
        super().__init__(path, ** kwargs)

        self.pad_token  = -1

    @property
    def max_input_length(self):
        return self.engine.props.get('default_generation_settings', {}).get('n_ctx', None)

    def set_tokens(self, sos_token = None, eos_token = None, pad_token = None):
        if pad_token not in (-1, None): self.pad_token = pad_token

    def check_health(self):
        return self.engine is not None and self.engine.exit_reason() is None

    def release(self):
        """ Stops the server, if it has been started by the runtime """
        engine = super().release()
        if engine is not None: engine.stop()

    @timer(name = 'llama.cpp embedding')
    def __call__(self, inputs, ** _):
        """
            Embeds a batch of token sequences : a `(batch, length)` array padded with `pad_token`, or a list of lists.

            Return : the embeddings, a `(batch, embedding_dim)` `np.float32` array
        """
        sequences = self._unpad(inputs)
        max_length, longest = self.max_input_length, max(len(tokens) for tokens in sequences)
        if max_length and longest > max_length:
            raise ContextLengthError(
                'The text to embed is too long ({} tokens, {} max)'.format(longest, max_length),
                n_tokens = longest, max_length = max_length
            )

        outputs = self.engine.request('POST', '/embeddings', {'input' : sequences})
        outputs = sorted(outputs, key = lambda output: output['index'])
        # one (pooled) vector per sequence
        return np.array([output['embedding'][0] for output in outputs], dtype = np.float32)

    def _unpad(self, inputs):
        if isinstance(inputs, list) and inputs and isinstance(inputs[0], (list, tuple)):
            return [[int(token) for token in tokens] for tokens in inputs]

        inputs = np.asarray(inputs)
        if inputs.ndim == 1: inputs = inputs[None]

        sequences = inputs.tolist()
        for tokens in sequences:
            while len(tokens) > 1 and tokens[-1] == self.pad_token: tokens.pop()
        return sequences

    @staticmethod
    def load_engine(path,
                    *,

                    max_seq_len     = _default_max_seq_len,
                    max_batch_size  = _default_max_batch_size,
                    n_gpu_layers    = None,
                    server_args     = (),

                    api_key         = None,
                    server_path     = None,
                    startup_timeout = None,
                    request_timeout = None,

                    ** kwargs
                   ):
        """
            Connects to the server of `path` (an URL), or starts it : see `LlamaCppRuntime.load_engine`.
            A text is embedded in a single physical batch, hence its size (`-ub`) of `max_seq_len`
        """
        if kwargs: logger.debug('Ignored arguments : {}'.format(tuple(kwargs)))

        args = model_args(path) + [
            '--embedding', '-c', max_seq_len * max_batch_size, '-np', max_batch_size,
            '-b', max_seq_len, '-ub', max_seq_len
        ]
        if n_gpu_layers is not None: args += ['-ngl', n_gpu_layers]
        return connect(
            path, [* args, * server_args],
            api_key = api_key, server_path = server_path, startup_timeout = startup_timeout, timeout = request_timeout
        )
