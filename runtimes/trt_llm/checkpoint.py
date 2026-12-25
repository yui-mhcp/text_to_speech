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

""" The HF checkpoints served by TRT-LLM : their resolution, their validation, and the kind of model they hold """
import os
import glob
import json
import logging

from utils.file_utils import load_json
from utils.generic_utils import resolve_hf_snapshot

logger = logging.getLogger(__name__)

_weight_patterns    = ('*.safetensors', '*.bin', '*.pth', '*.pt')

# any one of them is enough for the `LLM` to build its tokenizer
_tokenizer_files    = ('tokenizer.json', 'tokenizer_config.json', 'tokenizer.model', 'vocab.json')

# any one of them is enough for `AutoProcessor` to build the image processor of a VLM
_processor_files    = ('preprocessor_config.json', 'processor_config.json')

# the weight name suffixes of a quantized checkpoint (modelopt / compressed-tensors)
_quantized_suffixes = ('weight_scale', 'input_scale', 'weight_scale_inv', 'weight_scale_2')

def resolve_checkpoint(path):
    """
        The local snapshot of the HF repo id `path` when it is cached **and complete** (`missing_checkpoint_files`),
        else `path` unchanged : a directory, or a repo id whose missing files are downloaded by the LLM API
    """
    return resolve_hf_snapshot(path, validate = missing_checkpoint_files)

def missing_checkpoint_files(path):
    """
        What the checkpoint directory `path` lacks to be loaded (`[]` : complete). These are the files whose absence is
        not reported by TRT-LLM at load time : without tokenizer the requests fail later on, and without its
        quantization config a quantized checkpoint is silently misread (fluent-looking garbage)
    """
    missing = []

    if not get_weight_files(path): missing.append('the model weights')

    config_file = os.path.join(path, 'config.json')
    if not os.path.exists(config_file): return missing + ['config.json']

    if not _has_any(path, _tokenizer_files):
        missing.append('a tokenizer file ({})'.format(' / '.join(_tokenizer_files)))

    config = load_json(config_file)
    if 'vision_config' in config and not _has_any(path, _processor_files):
        missing.append('a processor file ({}), required by the vision tower'.format(' / '.join(_processor_files)))

    # TRT-LLM reads the quantization from either of them
    if 'quantization_config' not in config and not os.path.exists(os.path.join(path, 'hf_quant_config.json')):
        if any(name.endswith(_quantized_suffixes) for name in _get_weight_names(path)):
            missing.append(
                'hf_quant_config.json (the weights carry quantization scales, so the checkpoint '
                'is quantized : without it the weights would be silently misread)'
            )

    return missing

def get_weight_files(path):
    return [f for pattern in _weight_patterns for f in glob.glob(os.path.join(path, pattern))]

def is_encoder_checkpoint(path):
    """
        Whether the checkpoint `path` (HF repo id or directory) is an encoder-only model for TRT-LLM, i.e. one served
        by `LLM.encode` rather than `LLM.generate`
    """
    path = str(resolve_checkpoint(path))
    config_file = os.path.join(path, 'config.json')
    if not os.path.exists(config_file):
        if os.path.isdir(path): return False
        # a repo id not fully cached : its config alone is enough to decide
        try:
            from huggingface_hub import hf_hub_download

            config_file = hf_hub_download(path, 'config.json')
        except Exception as e:
            logger.info('Unable to fetch the config of `{}` : {}'.format(path, e))
            return False

    architectures = load_json(config_file).get('architectures', None)
    if not architectures: return False

    from tensorrt_llm._torch.model_config import ModelConfig

    return not ModelConfig.is_generation_model(architectures)

def is_audio_encoder_decoder(config):
    """ Whether the HF `config` describes an audio encoder-decoder (whisper) """
    return getattr(config, 'model_type', None) == 'whisper'

def is_hybrid(config):
    """
        Whether the HF `config` describes a hybrid decoder, i.e. one keeping a recurrent state next to its attention KV
        cache (qwen3-next / 3.5 / 3.8, nemotron-h, kimi-linear). The multimodal wrappers nest it in `text_config`.

        The `is_hybrid_linear` of TRT-LLM expects a config normalized by its model loader : it is `False` on the one of
        a checkpoint
    """
    for candidate in (config, getattr(config, 'text_config', None)):
        if candidate is None: continue
        layer_types = getattr(candidate, 'layer_types', None) or ()
        if any(t in ('linear_attention', 'mamba') for t in layer_types): return True
        if getattr(candidate, 'full_attention_interval', None): return True
        if getattr(candidate, 'hybrid_override_pattern', None): return True
        if getattr(candidate, 'linear_attn_config', None) is not None: return True
    return False

def _has_any(path, filenames):
    return any(os.path.exists(os.path.join(path, f)) for f in filenames)

def _get_weight_names(path):
    """ The names of the tensors of a checkpoint, read from its metadata (no weight is loaded) """
    index   = os.path.join(path, 'model.safetensors.index.json')
    if os.path.exists(index): return list(load_json(index).get('weight_map', {}))

    files   = sorted(glob.glob(os.path.join(path, '*.safetensors')))
    if not files: return []

    # the header of a safetensors file is a json prefixed by its length (8 bytes, little endian)
    try:
        with open(files[0], 'rb') as f:
            length = int.from_bytes(f.read(8), 'little')
            header = json.loads(f.read(length).decode('utf-8'))
    except Exception as e:
        logger.warning('Unable to read the safetensors header of `{}` : {}'.format(files[0], e))
        return []

    return [name for name in header if name != '__metadata__']
