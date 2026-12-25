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

from .runtime import Runtime, EngineFailure, ContextLengthError
from .hf_runtime import HFRuntime
from .keras_runtime import KerasRuntime
from .onnx_runtime import ONNXRuntime
from .tensorrt_runtime import TensorRTRuntime
from .saved_model_runtime import SavedModelRuntime

def build_runtime(runtime, path = None, * args, ** kwargs):
    if runtime not in _runtimes:
        raise ValueError('Unsupported runtime !\n  Accepted : {}\n  Got : {}'.format(
            tuple(_runtimes.keys()), runtime
        ))

    return _runtimes[runtime](path, * args, ** kwargs)

def _build_trt_llm_api_runtime(path = None, * args, encode_only = None, ** kwargs):
    """
        Lazy factory for the LLM API runtimes : importing their modules sets environment variables
        (see `trt_llm.environment`) the other runtimes should not get.

        An encoder-only checkpoint (embedding model) is served by `TensorRTLLMEncoderRuntime`
        (`LLM(encode_only = True)`), anything else by `TensorRTLLMAPIRuntime` (generation).
        `encode_only` forces the choice ; by default it is inferred from the already instantiated
        `engine`, else from the checkpoint architecture.
    """
    from .trt_llm.api_runtime import TensorRTLLMAPIRuntime
    from .trt_llm.checkpoint import is_encoder_checkpoint
    from .trt_llm.encoder_runtime import TensorRTLLMEncoderRuntime

    if encode_only is None:
        engine = kwargs.get('engine', None)
        if engine is not None:
            encode_only = bool(getattr(engine, '_encode_only', False))
        else:
            encode_only = path is not None and is_encoder_checkpoint(path)

    if encode_only:
        return TensorRTLLMEncoderRuntime(path, * args, ** kwargs)
    return TensorRTLLMAPIRuntime(path, * args, ** kwargs)

def _build_llama_cpp_runtime(path = None, * args, encode_only = False, ** kwargs):
    """ The llama.cpp runtime of a language model, or of an embedding model (`encode_only`) """
    if encode_only:
        from .llama_cpp.embedding_runtime import LlamaCppEmbeddingRuntime
        return LlamaCppEmbeddingRuntime(path, * args, ** kwargs)

    from .llama_cpp.runtime import LlamaCppRuntime
    return LlamaCppRuntime(path, * args, ** kwargs)

_runtimes    = {
    'hf'    : HFRuntime,
    'keras' : KerasRuntime,
    'onnx'  : ONNXRuntime,
    'trt'   : TensorRTRuntime,
    # TRT-LLM through its `LLM API` (pytorch backend)
    'trt_llm_api'   : _build_trt_llm_api_runtime,
    # GGUF models through `llama-server` (llama.cpp), without deep learning framework
    'llama_cpp' : _build_llama_cpp_runtime,
    'saved_model'   : SavedModelRuntime
}