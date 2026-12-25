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
    LLM API input processor of the Qwen-VL family (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5 / 3.8),
    without the `transformers` tokenizer nor processor.

    The TRT-LLM processor of these models (`Qwen2VLInputProcessorBase` and its Qwen2.5 / Qwen3
    bases) loads `AutoTokenizer` + `AutoProcessor` in **both** processes (~2.3 s each : the parent
    for the requests, the MPI worker for the profiling geometry), and has no token-id fast path :
    a request carrying images is detokenized, re-tokenized by the HF processor, and every image of
    the prompt is preprocessed again. `QwenVLInputProcessorMixin` replaces exactly that :
        - the prompt token ids are expanded directly (`call_with_token_ids`) : each image
          placeholder becomes `t * h * w / merge_size ** 2` placeholders, as the HF processor does
        - the images are preprocessed by `preprocess_image`, the very operations of the HF image
          processor (`Qwen2VLImageProcessor`, torchvision backend) : bit-identical `pixel_values`
        - the preprocessed images are cached (LRU bounded in bytes, keyed by their content), so the
          images of the history are not preprocessed again at every turn
        - the processor attributes read by the inherited TRT-LLM methods (pixel bounds of the
          profiling, encoder budget, ...) come from the checkpoint's processor config files
          (`_ProcessorConfig`), the HF processor being loaded only for what they do not cover
    Anything else (videos, `mm_processor_kwargs`, images not given as `(H, W, 3)` `uint8` arrays)
    takes the stock TRT-LLM path, the HF processor being then loaded on its first use : the
    behavior is identical, only the cost of that path remains.

    Only the processor **classes** listed in `inputs._PROCESSOR_MIXINS` are replaced
    (exact match : the models subclassing them with their own logic, e.g. Cosmos3 / Exaone4.5, keep
    theirs), and only for a checkpoint whose image processor this module reproduces (see
    `unsupported_reason`).
"""
import os
import math
import logging
import threading

import numpy as np
import torch

from tensorrt_llm.inputs.registry import BaseMultimodalInputProcessor, MULTIMODAL_PLACEHOLDER_REGISTRY

from utils.file_utils import load_json
from utils.threading import SizedLRUCache

logger = logging.getLogger(__name__)

# the HF image processors whose preprocessing `preprocess_image` reproduces (same class, torchvision
# backend in `transformers` 5 ; `...Fast` is its legacy name)
_SUPPORTED_IMAGE_PROCESSORS  = ('Qwen2VLImageProcessor', 'Qwen2VLImageProcessorFast')
# the keys `preprocess_image` reads, which must be in the checkpoint config : their HF class defaults
# (CLIP mean / std, patch size 14) are not those of every Qwen-VL generation
_REQUIRED_IMAGE_KEYS = ('size', 'patch_size', 'merge_size', 'temporal_patch_size', 'image_mean', 'image_std')
# PIL resampling code of the HF default (`resample`)
_BICUBIC    = 3

_DEFAULT_IMAGE_CACHE_SIZE   = 1 << 30

def read_processor_configs(model_dir):
    """
        Returns `{'image_processor' : dict | None, 'video_processor' : dict | None}`, the configs of
        the HF sub-processors of the checkpoint `model_dir`, without loading them : the entries of
        `processor_config.json` overridden by the dedicated `preprocessor_config.json` /
        `video_preprocessor_config.json`, the files the HF loader reads first.
    """
    nested  = load_json(os.path.join(model_dir, 'processor_config.json'))
    configs = {}
    for name, filename in (
        ('image_processor', 'preprocessor_config.json'),
        ('video_processor', 'video_preprocessor_config.json')
    ):
        config = dict(nested.get(name, None) or {})
        config.update(load_json(os.path.join(model_dir, filename)))
        configs[name] = config or None
    return configs

def preprocess_image(image, config):
    """
        Preprocesses an image like the HF `Qwen2VLImageProcessor` (torchvision backend) does.

        Arguments :
            - image     : `(H, W, 3)` `np.uint8` RGB array (see `is_supported_image`)
            - config    : the image processor config (see `read_processor_configs`)
        Return :
            - pixel_values  : `float32` `[t * h * w, 3 * temporal_patch_size * patch_size ** 2]`
            - grid      : `(t, h, w)`, the patch grid

        The same functions, in the same order and on the same memory layout : `smart_resize`, a
        bicubic antialiased `tvF.resize` of the contiguous `(1, 3, H, W)` `uint8` tensor (on CPU,
        torchvision resizes it natively in `uint8`, which a float resize does not reproduce), the
        rescale fused in the normalization (`mean / rescale_factor`), then the temporal repeat and
        the patch flattening.
    """
    from torchvision.transforms.v2 import functional as tvF
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    patch_size  = config['patch_size']
    merge_size  = config['merge_size']
    temporal_patch_size = config['temporal_patch_size']
    rescale_factor  = config.get('rescale_factor', 1. / 255.)

    x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).contiguous()[None]

    height, width   = x.shape[-2:]
    height, width   = smart_resize(
        height,
        width,
        factor  = patch_size * merge_size,
        min_pixels  = config['size']['shortest_edge'],
        max_pixels  = config['size']['longest_edge']
    )
    x = tvF.resize(x, [height, width], interpolation = tvF.InterpolationMode.BICUBIC, antialias = True)

    mean    = torch.tensor(config['image_mean']) * (1. / rescale_factor)
    std     = torch.tensor(config['image_std']) * (1. / rescale_factor)
    x = tvF.normalize(x.to(dtype = torch.float32), mean, std)

    x = x.unsqueeze(1)
    if x.shape[1] % temporal_patch_size != 0:
        x = torch.cat([x, x[:, -1:].repeat(1, temporal_patch_size - 1, 1, 1, 1)], dim = 1)

    channels    = x.shape[2]
    grid_t  = x.shape[1] // temporal_patch_size
    grid_h, grid_w  = height // patch_size, width // patch_size
    x = x.view(
        1, grid_t, temporal_patch_size, channels,
        grid_h // merge_size, merge_size, patch_size,
        grid_w // merge_size, merge_size, patch_size
    ).permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
    pixel_values = x.reshape(
        grid_t * grid_h * grid_w, channels * temporal_patch_size * patch_size * patch_size
    )
    return pixel_values, (grid_t, grid_h, grid_w)

def is_supported_image(image):
    """
        Whether `preprocess_image` handles `image` exactly as the HF processor would : a `(H, W, 3)`
        `uint8` numpy array, the format of the project loaders (`MultimodalMixin`) and of the LLM API
        media loading for Qwen. The HF processor reads a leading dimension of 1 or 3 as the channels,
        hence the exclusion of such (degenerate) heights.
    """
    return (
        isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.ndim == 3
        and image.shape[2] == 3 and image.shape[0] not in (1, 3)
    )

class QwenVLInputProcessorMixin:
    """
        Mixed into the TRT-LLM Qwen-VL processor class (see the module docstring) : the inherited
        methods (mRoPE, token counts, profiling geometry, disaggregation) are kept as is, only the
        `transformers`-dependent parts are replaced.

        The class attribute `image_cache_size` (bytes, `0` to disable) is set at installation
        (`install_input_processor`) : TRT-LLM instantiates the class itself.
    """
    supports_token_id_mm_expansion  = True
    # the prefix tokenization cache of the base wraps a `transformers` tokenizer, and only serves
    # text prompts (the runtime sends token ids)
    supports_tokenization_cache = False

    # the TRT-LLM methods this mixin builds on : a version without them keeps its stock processor
    required_hooks  = (
        'call_with_text_prompt', 'call_with_token_ids', 'get_mrope_config', 'spatial_merge_unit',
        '_vision_pixel_bounds', '_init_tokenization_cache', '_detokenize_to_text_prompt'
    )

    image_cache_size    = _DEFAULT_IMAGE_CACHE_SIZE

    @classmethod
    def unsupported_reason(cls, model_dir, config):
        """ Why the checkpoint `model_dir` (`config` : its `config.json`) cannot be served, `None` if it can """
        image_config = read_processor_configs(model_dir)['image_processor']
        if image_config is None:
            return 'no image processor config'

        kind = image_config.get('image_processor_type', None)
        if kind not in _SUPPORTED_IMAGE_PROCESSORS:
            return 'unsupported image processor `{}`'.format(kind)

        missing = [k for k in _REQUIRED_IMAGE_KEYS if k not in image_config]
        if missing:
            return 'image processor config without {}'.format(missing)

        size = image_config['size']
        if not isinstance(size, dict) or not size.get('shortest_edge') or not size.get('longest_edge'):
            return 'image processor `size` without pixel bounds : {}'.format(size)

        if image_config.get('resample', _BICUBIC) != _BICUBIC:
            return 'non-bicubic resampling ({})'.format(image_config['resample'])

        disabled = [
            k for k in ('do_resize', 'do_rescale', 'do_normalize') if not image_config.get(k, True)
        ]
        if disabled:
            return 'disabled preprocessing step(s) {}'.format(disabled)

        vision_config = config.get('vision_config', {}) or {}
        for key, vision_key in (('patch_size', 'patch_size'), ('merge_size', 'spatial_merge_size')):
            if vision_config.get(vision_key, image_config[key]) != image_config[key]:
                return '`{}` differs between the processor and the vision config'.format(key)

        if config.get('image_token_id', None) is None:
            return 'no `image_token_id` in the model config'
        return None

    def __init__(self, model_path, config, tokenizer, trust_remote_code = True, **kwargs):
        # the attributes the TRT-LLM `__init__` chain sets, without its `AutoTokenizer` /
        # `AutoProcessor` loading (the base initializer is called directly for that reason)
        BaseMultimodalInputProcessor.__init__(
            self,
            model_path  = model_path,
            config  = config,
            tokenizer   = tokenizer,
            trust_remote_code   = trust_remote_code,
            **kwargs
        )
        self._model_path    = model_path
        self._dtype         = self._resolve_dtype(config)
        # disabled (see `supports_tokenization_cache`), set like the stock processor does
        self._init_tokenization_cache(False, tokenizer)
        self.temporal_patch_size    = getattr(config.vision_config, 'temporal_patch_size', 1)

        configs = read_processor_configs(model_path)
        self._image_config  = configs['image_processor']
        self._processor     = _ProcessorConfig(
            configs, model_path = model_path, use_fast = self.use_fast,
            trust_remote_code = trust_remote_code
        )
        self._tokenizer_lock    = threading.Lock()
        self._image_cache   = SizedLRUCache(
            self.image_cache_size, sizeof = lambda value: _nbytes(value[0])
        )

    def _resolve_dtype(self, config):
        """ The dtype of the `pixel_values`, as the TRT-LLM base defines it """
        from tensorrt_llm._torch.models.modeling_qwen3vl import Qwen3VLInputProcessorBase

        if isinstance(self, Qwen3VLInputProcessorBase):
            # Qwen3-VL keeps `torch_dtype` only on `text_config` under transformers 5
            return config.text_config.dtype
        return config.torch_dtype

    @property
    def tokenizer(self):
        """
            The tokenizer given by the LLM API (`RuntimeTokenizer` in the parent process). The MPI
            worker gets none and never tokenizes : like the stock processor, the `transformers`
            one is then loaded, but only on first use
        """
        if self._tokenizer is None:
            with self._tokenizer_lock:
                if self._tokenizer is None:
                    from transformers import AutoTokenizer

                    self._tokenizer = AutoTokenizer.from_pretrained(self._model_path)
        return self._tokenizer

    @property
    def processor(self):
        return self._processor

    @property
    def image_cache(self):
        return self._image_cache

    def get_mm_special_token_ids(self):
        """
            The stock method reads `processor.mm_special_token_ids`, which no Qwen-VL HF processor
            defines : an image is a single run of placeholders, its `<|vision_start|>` /
            `<|vision_end|>` framing being ordinary prompt tokens. Answered here, it does not load
            the HF processor at the first request
        """
        return None

    def get_text_with_mm_placeholders(self, mm_counts):
        model_type  = self._registered_model_type
        separator   = MULTIMODAL_PLACEHOLDER_REGISTRY.get_placeholders_separator(model_type)
        return separator.join(
            MULTIMODAL_PLACEHOLDER_REGISTRY.get_placeholder(model_type, modality)
            for modality, count in mm_counts.items() for _ in range(count)
        )

    def expand_prompt_token_ids_for_mm(self,
                                       prompt_token_ids,
                                       num_mm_tokens_per_placeholder,
                                       *,
                                       hf_processor_mm_kwargs = None,
                                       mm_data = None
                                      ):
        """ Repeats the i-th image placeholder `num_mm_tokens_per_placeholder[i]` times """
        token   = self.config.image_token_id
        positions   = [i for i, t in enumerate(prompt_token_ids) if t == token]
        if len(positions) != len(num_mm_tokens_per_placeholder):
            raise ValueError('There is {} image placeholder(s) (id {}) in the prompt for {} image(s)'.format(
                len(positions), token, len(num_mm_tokens_per_placeholder)
            ))

        expanded, start = [], 0
        for position, count in zip(positions, num_mm_tokens_per_placeholder):
            expanded.extend(prompt_token_ids[start : position])
            expanded.extend([token] * count)
            start = position + 1
        expanded.extend(prompt_token_ids[start :])
        return expanded, None

    @torch.inference_mode()
    def call_with_text_prompt(self, inputs, sampling_params):
        mm_data = inputs.get('multi_modal_data', None) or {}
        if mm_data and not self._is_supported(mm_data, inputs.get('mm_processor_kwargs', None)):
            return super().call_with_text_prompt(inputs, sampling_params)

        # the stock processor tokenizes with the special tokens, whatever `sampling_params` says
        prompt_token_ids = self.tokenizer.encode(inputs['prompt'])
        if not mm_data: return prompt_token_ids, None
        return self._process_images(prompt_token_ids, mm_data['image'])

    @torch.inference_mode()
    def call_with_token_ids(self, inputs, sampling_params):
        mm_data = inputs['multi_modal_data']
        if not self._is_supported(mm_data, inputs.get('mm_processor_kwargs', None)):
            # the stock path of a processor without the token-id fast path
            return super().call_with_text_prompt(
                self._detokenize_to_text_prompt(inputs, sampling_params), sampling_params
            )
        return self._process_images(list(inputs['prompt_token_ids']), mm_data['image'])

    def _is_supported(self, mm_data, mm_processor_kwargs):
        if mm_processor_kwargs or set(mm_data) != {'image'}: return False
        images = mm_data['image']
        if not isinstance(images, list): images = [images]
        return bool(images) and all(is_supported_image(image) for image in images)

    def _process_images(self, prompt_token_ids, images):
        """ The `(token ids, extra processed inputs)` of the stock `call_with_text_prompt` """
        if not isinstance(images, list): images = [images]

        keys    = [_image_key(image) for image in images]
        entries = [
            self._image_cache.get_or_compute(key, lambda image = image: self._preprocess_image(image))
            for key, image in zip(keys, images)
        ]
        merge_unit  = self.spatial_merge_unit
        expanded, _ = self.expand_prompt_token_ids_for_mm(
            prompt_token_ids, [math.prod(grid) // merge_unit for _, grid in entries]
        )

        if len(entries) == 1:
            pixel_values = entries[0][0]
        else:
            # the images of the history come back at every turn, in the same order : the batch is
            # cached as well, which also spares its copy to shared memory (`MultimodalParams.to_handle`)
            pixel_values = self._image_cache.get_or_compute(
                ('batch', ) + tuple(keys), lambda: (torch.cat([pv for pv, _ in entries]), None)
            )[0]
        image_grid_thw  = torch.tensor([grid for _, grid in entries], dtype = torch.long)

        input_ids   = torch.tensor(expanded, dtype = torch.long)[None]
        mrope_config    = self.get_mrope_config(
            input_ids, image_grid_thw, None, torch.ones_like(input_ids), None
        )
        return expanded, {
            'multimodal_data'   : {
                'image' : {'pixel_values' : pixel_values, 'image_grid_thw' : image_grid_thw},
                'mrope_config'  : mrope_config
            }
        }

    def _preprocess_image(self, image):
        pixel_values, grid = preprocess_image(image, self._image_config)
        return pixel_values.to(self.dtype), grid

class _ProcessorConfig:
    """
        Stands for the HF processor (`self.processor`) of the TRT-LLM methods : its sub-processors
        expose the attributes of their config file (`size`, `max_frames`, ...), which is all the
        profiling geometry and the token counts read. Any other attribute, and any call, loads the
        HF processor (once) and is delegated to it : `AutoProcessor` is never loaded unless a
        request leaves the fast path.
    """
    def __init__(self, configs, *, model_path, use_fast, trust_remote_code):
        self._model_path    = model_path
        self._load_kwargs   = {'use_fast' : use_fast, 'trust_remote_code' : trust_remote_code}
        self._hf    = None
        self._lock  = threading.Lock()

        for name, config in configs.items():
            # without config file, the sub-processor is the HF one (class defaults)
            if config is not None:
                setattr(self, name, _SubProcessorConfig(config, lambda name = name: getattr(self.hf, name)))

    @property
    def is_loaded(self):
        return self._hf is not None

    @property
    def hf(self):
        if self._hf is None:
            with self._lock:
                if self._hf is None:
                    from transformers import AutoProcessor
                    from tensorrt_llm._torch.models.modeling_qwen2vl import \
                        _install_processor_output_validation_filter

                    logger.info('Loading the HF processor of `{}`'.format(self._model_path))
                    _install_processor_output_validation_filter()
                    self._hf = AutoProcessor.from_pretrained(self._model_path, **self._load_kwargs)
        return self._hf

    def __getattr__(self, name):
        if name.startswith('_'): raise AttributeError(name)
        return getattr(self.hf, name)

    def __call__(self, *args, **kwargs):
        return self.hf(*args, **kwargs)

class _SubProcessorConfig:
    """ The entries of a sub-processor config, its HF instance (`load()`) answering for the others """
    def __init__(self, config, load):
        self._config    = config
        self._load      = load

    def __getattr__(self, name):
        if name.startswith('_'): raise AttributeError(name)
        if name in self._config: return self._config[name]
        return getattr(self._load(), name)

# above it, a multi-threaded BLAKE3 is faster (0.16 ms instead of 0.9 ms for 1440x1080, 0.6 ms
# instead of 6.5 ms for 12 Mpx), below it the threads cost more than they save
_PARALLEL_HASH_BYTES    = 1 << 20

def _image_key(image):
    """ Content key of an image : its shape and the BLAKE3 digest of its pixels """
    from blake3 import blake3

    image   = np.ascontiguousarray(image)
    threads = blake3.AUTO if image.nbytes > _PARALLEL_HASH_BYTES else 1
    return (image.shape, blake3(memoryview(image).cast('B'), max_threads = threads).digest())

def _nbytes(tensor):
    return tensor.numel() * tensor.element_size()
