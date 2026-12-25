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

""" `build_llm_kwargs` : the arguments of the `LLM` from those of the runtime (no engine) """

from types import SimpleNamespace

import pytest

pytest.importorskip('tensorrt_llm')

from runtimes.trt_llm.engine_config import build_llm_kwargs, to_bytes

TEXT    = SimpleNamespace(model_type = 'qwen3')
HYBRID  = SimpleNamespace(text_config = SimpleNamespace(layer_types = ['linear_attention', 'full_attention']))


def test_to_bytes():
    assert [to_bytes(x) for x in (2, 512, 10 ** 9)] == [2 * 1024 ** 3, 512 * 1024 ** 2, 10 ** 9]

def test_the_absolute_budget_replaces_the_fraction():
    config = build_llm_kwargs('m', TEXT, kv_cache_free_gpu_memory = 2)['kv_cache_config']
    assert config.max_gpu_total_bytes == 2 * 1024 ** 3
    # given through `kv_cache_kwargs`, no fraction is added to it either
    default = type(config)().free_gpu_memory_fraction
    config  = build_llm_kwargs('m', TEXT, kv_cache_kwargs = {'max_gpu_total_bytes' : 1000})['kv_cache_config']
    assert (config.max_gpu_total_bytes, config.free_gpu_memory_fraction) == (1000, default)

def test_the_named_arguments_win():
    config = build_llm_kwargs(
        'm', TEXT, kv_cache_enable_block_reuse = False, kv_cache_kwargs = {'enable_block_reuse' : True}
    )['kv_cache_config']
    assert not config.enable_block_reuse

def test_a_hybrid_model_takes_snapshots_only_with_block_reuse():
    config = build_llm_kwargs('m', HYBRID)['kv_cache_config']
    assert config.use_kv_cache_manager_v2 is True
    assert config.mamba_state_config.periodic_snapshot_interval
    assert config.mamba_state_config.additional_snapshot_offsets_from_end == [0]

def test_the_unknown_arguments_are_dropped():
    kwargs = build_llm_kwargs('m', TEXT, max_seq_len = 128, unknown = 1)
    assert kwargs['max_seq_len'] == 128 and 'unknown' not in kwargs

def test_whisper_never_reuses_blocks():
    whisper = SimpleNamespace(model_type = 'whisper', max_source_positions = 1500, max_target_positions = 448)
    kwargs  = build_llm_kwargs('m', whisper)
    assert not kwargs['kv_cache_config'].enable_block_reuse
    assert kwargs['max_input_len'] == 1500 and kwargs['disable_overlap_scheduler']
