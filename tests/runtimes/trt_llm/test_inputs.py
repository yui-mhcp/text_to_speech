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

""" The project inputs of the TRT-LLM LLM API (`runtimes.trt_llm.inputs`) : the
`RuntimeTokenizer` adapter, the Qwen-VL image preprocessing (bit-exactness against the HF image
processor), the processor installation and its wiring in `TensorRTLLMAPIRuntime`. No checkpoint is
needed (the equivalence on a real one is `benchmarks/tests/test_trtllm_qwen_vl_inputs.py`). """

import copy
import json
import pickle

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('tensorrt_llm')
torch = pytest.importorskip('torch')

from runtimes.trt_llm.inputs import (
    DEFAULT, PROJECT, STOCK, RuntimeTokenizer, install_input_processor, install_project_inputs, qwen_vl
)
from runtimes.trt_llm.api_runtime import TensorRTLLMAPIRuntime


class FakeProjectTokenizer:
    """ The subset of the project `Tokenizer` API the adapter relies on """
    vocab = {'<eos>' : 0, 'a' : 1, 'b' : 2, '<bos>' : 3}

    eos_token_idx   = 0
    blank_token_idx = 0

    def __init__(self, add_sos = False):
        self.add_sos = add_sos

    def encode(self, text, *, add_sos = None, add_eos = None, return_type = 'np'):
        assert return_type == 'list'
        ids = [self.vocab[c] for c in text]
        if (self.add_sos if add_sos is None else add_sos): ids = [3] + ids
        return ids

    def decode_ids(self, ids):
        inverse = {v : k for k, v in self.vocab.items()}
        return ''.join(inverse[i] for i in ids)

    def __len__(self):
        return len(self.vocab)

    def __contains__(self, token):
        return token in self.vocab

    def __getitem__(self, token):
        return self.vocab[token]

class FakeHFTokenizer:
    """ Records the calls delegated to the `transformers` tokenizer """
    eos_token_id, pad_token_id = 10, None

    def __init__(self):
        self.calls = []

    def encode(self, text, *args, **kwargs):
        self.calls.append(('encode', text, kwargs))
        return [42]

    def decode(self, ids, *args, **kwargs):
        self.calls.append(('decode', ids, kwargs))
        return 'hf'

    def __len__(self):
        return 100

@pytest.fixture
def hf():
    return FakeHFTokenizer()

def _adapter(hf, project = None):
    tokenizer = RuntimeTokenizer('/model', project)
    tokenizer._hf_tokenizer = hf
    return tokenizer


# `RuntimeTokenizer`

def test_unbound_adapter_delegates_to_transformers(hf):
    tokenizer = _adapter(hf)
    assert not tokenizer.is_bound
    assert tokenizer.encode('ab') == [42]
    assert (tokenizer.eos_token_id, tokenizer.pad_token_id, len(tokenizer)) == (10, None, 100)

def test_bound_adapter_uses_the_project_tokenizer(hf):
    tokenizer = _adapter(hf, FakeProjectTokenizer(add_sos = True))
    assert tokenizer.encode('ab') == [3, 1, 2]
    assert tokenizer.encode('ab', add_special_tokens = False) == [1, 2]
    assert tokenizer.decode([1, 2]) == 'ab'
    assert tokenizer.decode(np.array([2, 1])) == 'ba'
    assert (tokenizer.eos_token_id, tokenizer.pad_token_id, len(tokenizer)) == (0, 0, 4)
    assert tokenizer.num_special_tokens_to_add() == 1
    assert tokenizer.convert_tokens_to_ids('b') == 2
    assert tokenizer.convert_tokens_to_ids(['a', 'b']) == [1, 2]
    assert hf.calls == []

def test_options_without_project_equivalent_are_delegated(hf):
    tokenizer = _adapter(hf, FakeProjectTokenizer())
    assert tokenizer.encode('ab', truncation = True, max_length = 1) == [42]
    assert tokenizer.decode([1], skip_special_tokens = True) == 'hf'
    assert [call[0] for call in hf.calls] == ['encode', 'decode']

def test_missing_special_tokens_are_none(hf):
    project = FakeProjectTokenizer()
    project.eos_token_idx = -1
    assert _adapter(hf, project).eos_token_id is None

def test_call_returns_a_batched_encoding(hf):
    encoded = _adapter(hf, FakeProjectTokenizer())('ab', return_tensors = 'pt')
    assert encoded.input_ids.tolist() == [[1, 2]]
    assert encoded['attention_mask'].tolist() == [[1, 1]]
    assert _adapter(hf, FakeProjectTokenizer())('ab')['input_ids'] == [1, 2]

def test_adapter_is_pickled_as_none_and_never_copied(hf):
    tokenizer = _adapter(hf, FakeProjectTokenizer())
    # the `LLM` arguments holding it are pickled to the MPI worker, which has no use for it
    assert pickle.loads(pickle.dumps({'tokenizer' : tokenizer})) == {'tokenizer' : None}
    assert copy.copy(tokenizer) is tokenizer and copy.deepcopy(tokenizer) is tokenizer

def test_bind_late(hf):
    tokenizer = _adapter(hf)
    tokenizer.bind(FakeProjectTokenizer())
    assert tokenizer.is_bound and tokenizer.encode('a') == [1]


# Qwen-VL preprocessing

def _image(rng, height, width):
    return (rng.random((height, width, 3)) * 255).astype(np.uint8)

@pytest.mark.parametrize('height, width', [(1080, 1440), (333, 777), (512, 512), (64, 1000), (28, 28)])
def test_preprocess_image_is_bit_exact_with_the_hf_image_processor(height, width):
    from transformers.models import qwen2_vl

    # the torchvision backend, the one TRT-LLM loads (`use_fast = True`) : `...Fast` in
    # `transformers` 4, where `Qwen2VLImageProcessor` is the PIL / numpy one
    processor_cls = getattr(qwen2_vl, 'Qwen2VLImageProcessorFast', None) or qwen2_vl.Qwen2VLImageProcessor
    hf_processor = processor_cls()      # the Qwen2-VL defaults : patch 14, CLIP mean / std
    config  = {
        'size' : dict(hf_processor.size), 'patch_size' : hf_processor.patch_size,
        'merge_size' : hf_processor.merge_size, 'temporal_patch_size' : hf_processor.temporal_patch_size,
        'image_mean' : list(hf_processor.image_mean), 'image_std' : list(hf_processor.image_std)
    }
    image   = _image(np.random.default_rng(height * width), height, width)
    expected    = hf_processor(images = [image], return_tensors = 'pt')

    pixel_values, grid = qwen_vl.preprocess_image(image, config)
    assert torch.equal(pixel_values, expected['pixel_values'])
    assert list(grid) == expected['image_grid_thw'][0].tolist()

def test_supported_images():
    assert qwen_vl.is_supported_image(np.zeros((10, 20, 3), np.uint8))
    assert not qwen_vl.is_supported_image(np.zeros((10, 20, 3), np.float32))
    assert not qwen_vl.is_supported_image(np.zeros((10, 20, 4), np.uint8))
    assert not qwen_vl.is_supported_image(np.zeros((10, 20), np.uint8))
    # read as channels-first by the HF processor
    assert not qwen_vl.is_supported_image(np.zeros((3, 20, 3), np.uint8))
    assert not qwen_vl.is_supported_image(torch.zeros((3, 20, 20)))

def test_expand_prompt_token_ids():
    processor = SimpleNamespace(config = SimpleNamespace(image_token_id = 9))
    expand = qwen_vl.QwenVLInputProcessorMixin.expand_prompt_token_ids_for_mm
    assert expand(processor, [1, 9, 2, 9], [3, 2]) == ([1, 9, 9, 9, 2, 9, 9], None)
    with pytest.raises(ValueError):
        expand(processor, [1, 9, 2], [3, 2])


# processor configs and installation

_IMAGE_CONFIG   = {
    'image_processor_type' : 'Qwen2VLImageProcessorFast', 'size' : {'shortest_edge' : 65536, 'longest_edge' : 16777216},
    'patch_size' : 16, 'merge_size' : 2, 'temporal_patch_size' : 2, 'image_mean' : [0.5] * 3, 'image_std' : [0.5] * 3
}
_QWEN3_5_CONFIG = {
    'architectures' : ['Qwen3_5ForConditionalGeneration'], 'model_type' : 'qwen3_5', 'image_token_id' : 248056,
    'vision_config' : {'patch_size' : 16, 'spatial_merge_size' : 2}
}

def _checkpoint(tmp_path, config, **files):
    with open(tmp_path / 'config.json', 'w') as f: json.dump(config, f)
    for name, content in files.items():
        with open(tmp_path / '{}.json'.format(name), 'w') as f: json.dump(content, f)
    return str(tmp_path)

def test_processor_configs_dedicated_files_override_the_nested_ones(tmp_path):
    model_dir = _checkpoint(
        tmp_path, {},
        processor_config = {'image_processor' : {'a' : 1, 'b' : 1}, 'video_processor' : {'max_frames' : 768}},
        preprocessor_config = {'b' : 2}
    )
    configs = qwen_vl.read_processor_configs(model_dir)
    assert configs == {'image_processor' : {'a' : 1, 'b' : 2}, 'video_processor' : {'max_frames' : 768}}

@pytest.mark.parametrize('override, removed, reason', [
    ({}, None, None),
    ({'image_processor_type' : 'SiglipImageProcessor'}, None, 'unsupported image processor'),
    ({'resample' : 2}, None, 'non-bicubic'),
    ({'do_normalize' : False}, None, 'disabled'),
    ({'patch_size' : 14}, None, 'differs'),
    # its HF class default (the CLIP mean) is not the one of every Qwen-VL generation
    ({}, 'image_mean', 'without')
])
def test_unsupported_reason(tmp_path, override, removed, reason):
    image_config = {k : v for k, v in {** _IMAGE_CONFIG, ** override}.items() if k != removed}
    model_dir = _checkpoint(tmp_path, _QWEN3_5_CONFIG, preprocessor_config = image_config)
    result = qwen_vl.QwenVLInputProcessorMixin.unsupported_reason(model_dir, _QWEN3_5_CONFIG)
    assert (result is None) if reason is None else (reason in result)

@pytest.fixture
def registry():
    from tensorrt_llm.inputs.registry import INPUT_PROCESSOR_REGISTRY
    return INPUT_PROCESSOR_REGISTRY._input_processors_cls_by_model_type

def test_install_and_restore_the_qwen_vl_processor(tmp_path, registry):
    from tensorrt_llm._torch.models.modeling_qwen3vl import Qwen3VLInputProcessorBase
    from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class

    model_dir   = _checkpoint(tmp_path, _QWEN3_5_CONFIG, preprocessor_config = _IMAGE_CONFIG)
    model_cls   = get_registered_model_class('Qwen3_5ForConditionalGeneration')
    if any(not hasattr(Qwen3VLInputProcessorBase, h) for h in qwen_vl.QwenVLInputProcessorMixin.required_hooks):
        pytest.skip('this TRT-LLM version keeps the stock processor')
    try:
        assert install_input_processor(model_dir, image_cache_size = 123) == PROJECT
        cls = registry[model_cls]
        assert issubclass(cls, Qwen3VLInputProcessorBase) and cls is not Qwen3VLInputProcessorBase
        assert (cls._registered_model_type, cls.image_cache_size) == ('qwen3_5', 123)
        assert cls.supports_token_id_mm_expansion and cls.support_mm_disagg
        # idempotent : the same class is registered again
        assert install_input_processor(model_dir) == PROJECT and registry[model_cls] is cls
    finally:
        assert install_input_processor(model_dir, enable = False) == STOCK
    assert registry[model_cls] is Qwen3VLInputProcessorBase

def test_install_keeps_the_stock_processor_of_an_unsupported_checkpoint(tmp_path, registry):
    from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class

    model_dir = _checkpoint(tmp_path, _QWEN3_5_CONFIG, preprocessor_config = {** _IMAGE_CONFIG, 'resample' : 2})
    stock = registry[get_registered_model_class('Qwen3_5ForConditionalGeneration')]
    assert install_input_processor(model_dir) == STOCK
    assert registry[get_registered_model_class('Qwen3_5ForConditionalGeneration')] is stock

def test_install_for_a_text_only_model(tmp_path):
    model_dir = _checkpoint(tmp_path, {'architectures' : ['Qwen3ForCausalLM'], 'model_type' : 'qwen3'})
    assert install_input_processor(model_dir) == DEFAULT
    assert install_input_processor(_checkpoint(tmp_path, {})) == STOCK


# runtime wiring

@pytest.mark.parametrize('status, kwargs, replaced', [
    (PROJECT, {}, True),
    (DEFAULT, {}, True),
    (STOCK, {}, False),
    (PROJECT, {'skip_tokenizer_init' : True}, False),
    (PROJECT, {'tokenizer' : 'other'}, False)
])
def test_the_llm_gets_a_runtime_tokenizer_only_when_nothing_needs_transformers(
        tmp_path, monkeypatch, status, kwargs, replaced):
    import runtimes.trt_llm.inputs as inputs

    calls = []
    monkeypatch.setattr(inputs, 'install_input_processor', lambda path, **kw: calls.append(kw) or status)
    kwargs = dict(kwargs)
    assert install_project_inputs(str(tmp_path), kwargs, image_cache_size = 2) == status
    assert isinstance(kwargs.get('tokenizer', None), RuntimeTokenizer) == replaced
    assert calls == [{'enable' : True, 'image_cache_size' : 2}]

def test_hf_processor_mode_keeps_everything_stock(tmp_path, monkeypatch):
    import runtimes.trt_llm.inputs as inputs

    monkeypatch.setattr(inputs, 'install_input_processor', lambda path, enable, **kw: STOCK if not enable else PROJECT)
    kwargs = {}
    assert install_project_inputs(str(tmp_path), kwargs, use_hf_processor = True) == STOCK
    assert kwargs == {}
    assert install_project_inputs('org/not-a-local-dir', {}) is None

def test_set_tokenizer_binds_the_runtime_tokenizer_once(hf):
    engine_tokenizer = _adapter(hf)
    runtime = SimpleNamespace(engine = SimpleNamespace(tokenizer = engine_tokenizer))
    first, second = FakeProjectTokenizer(), FakeProjectTokenizer()
    TensorRTLLMAPIRuntime.set_tokenizer(runtime, first)
    TensorRTLLMAPIRuntime.set_tokenizer(runtime, second)
    assert engine_tokenizer._project is first
    # a `transformers` tokenizer (no `bind`) is left untouched
    TensorRTLLMAPIRuntime.set_tokenizer(SimpleNamespace(engine = SimpleNamespace(tokenizer = hf)), first)


# encoder runtime (`LLM(encode_only = True)`)

def test_the_encoder_llm_gets_a_runtime_tokenizer(tmp_path, monkeypatch):
    import tensorrt_llm

    from runtimes.trt_llm.encoder_runtime import TensorRTLLMEncoderRuntime

    captured = {}
    monkeypatch.setattr(tensorrt_llm, 'LLM', lambda **kwargs: captured.update(kwargs) or SimpleNamespace(**kwargs))
    model_dir = _checkpoint(tmp_path, {'architectures' : ['XLMRobertaModel'], 'model_type' : 'xlm-roberta'})

    engine = TensorRTLLMEncoderRuntime.load_engine(model_dir)
    assert captured['encode_only'] and isinstance(captured['tokenizer'], RuntimeTokenizer)
    assert not captured['tokenizer'].is_bound and captured['tokenizer']._hf_tokenizer is None

    project = FakeProjectTokenizer()
    TensorRTLLMEncoderRuntime.set_tokenizer(SimpleNamespace(engine = engine), project)
    assert captured['tokenizer']._project is project

    # the caller's own tokenizer settings are kept
    captured.clear()
    TensorRTLLMEncoderRuntime.load_engine(model_dir, skip_tokenizer_init = True)
    assert 'tokenizer' not in captured and captured['skip_tokenizer_init']
