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

""" The startup caches of TRT-LLM (no `tensorrt_llm` import) """

import os

from importlib import metadata

from runtimes.trt_llm import environment


_CACHE_VARIABLES = (
    'TORCHINDUCTOR_CACHE_DIR', 'TLLM_AUTOTUNER_CACHE_PATH', 'TLLM_KV_CACHE_CAPACITY_CACHE_PATH', 'TLLM_WEIGHT_SNAPSHOT_DIR'
)

def test_every_startup_cache_lives_in_the_directory_of_the_version(tmp_path, monkeypatch):
    """ the weight snapshots included : a snapshot replaces those of its checkpoint in its own directory """
    for name in ('HOME', 'USERPROFILE'): monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setattr(environment, 'get_module_version', lambda name: '9.9.9rc1+abc')
    for name in _CACHE_VARIABLES: monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv('TLLM_AUTOTUNER_CACHE_PATH', '/explicit/cache.json')

    environment.set_cache_defaults()
    cache = os.path.join(str(tmp_path), '.cache', 'tensorrt_llm', '9.9.9rc1+abc')
    assert environment.get_cache_dir() == cache
    assert os.environ['TLLM_WEIGHT_SNAPSHOT_DIR'] == os.path.join(cache, 'weight_snapshots')
    assert os.environ['TORCHINDUCTOR_CACHE_DIR'] == os.path.join(cache, 'inductor')
    assert os.environ['TLLM_KV_CACHE_CAPACITY_CACHE_PATH'].startswith(cache + os.sep)
    # an explicit value wins
    assert os.environ['TLLM_AUTOTUNER_CACHE_PATH'] == '/explicit/cache.json'

def test_no_cache_defaults_without_tensorrt_llm(monkeypatch):
    def missing(name): raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(environment, 'get_module_version', missing)
    for name in _CACHE_VARIABLES: monkeypatch.delenv(name, raising = False)
    environment.set_cache_defaults()
    assert environment.get_cache_dir() is None
    assert not any(name in os.environ for name in _CACHE_VARIABLES)
