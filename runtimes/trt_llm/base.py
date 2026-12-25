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

# first : it sets the environment variables read by `tensorrt_llm` at its import
from . import environment
from ..runtime import Runtime
from .checkpoint import resolve_checkpoint

logger = logging.getLogger(__name__)

class BaseLLMAPIRuntime(Runtime):
    """ What the runtimes built on the `LLM` of TRT-LLM share : its checkpoint, its tokenizer and its shutdown """
    def __init__(self, path, ** kwargs):
        super().__init__(path, ** kwargs)

        self._checkpoint    = None
        self._hf_config     = None

        self.sos_token  = -1
        self.eos_token  = -1
        self.pad_token  = -1

    @property
    def checkpoint(self):
        """ The checkpoint directory loaded by the `LLM` (`path` is `None` for a runtime built around an engine) """
        if self._checkpoint is None:
            self._checkpoint = resolve_checkpoint(getattr(self.engine, '_hf_model_dir', None) or self.path)
        return self._checkpoint

    @property
    def hf_config(self):
        """ The `transformers` config of the checkpoint """
        if self._hf_config is None:
            import transformers

            self._hf_config = transformers.AutoConfig.from_pretrained(self.checkpoint)
        return self._hf_config

    def set_tokens(self, sos_token = None, eos_token = None, pad_token = None):
        if sos_token not in (-1, None): self.sos_token = sos_token
        if eos_token not in (-1, None): self.eos_token = eos_token
        if pad_token not in (-1, None): self.pad_token = pad_token

    def set_tokenizer(self, tokenizer):
        """
            Binds the `Tokenizer` of the model to the `RuntimeTokenizer` of the engine (see `inputs`). Nothing is done
            when the engine has a `transformers` one, or is already bound : it may be shared by several models
        """
        engine_tokenizer = getattr(self.engine, 'tokenizer', None)
        if tokenizer is None or not hasattr(engine_tokenizer, 'bind'): return
        if not engine_tokenizer.is_bound: engine_tokenizer.bind(tokenizer)

    def release(self):
        """ Shuts the engine down : its worker process (and its VRAM) outlives the last reference to the `LLM` """
        engine = super().release()
        if engine is None: return

        if hasattr(engine, 'shutdown'):
            engine.shutdown()
            logger.info('Engine `{}` has been released'.format(self.path))
