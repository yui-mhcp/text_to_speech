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

""" `HFRuntime.load_engine` : a fully cached repo id is loaded from its local snapshot (no hub request),
anything else is left to `transformers`. """

import json

import pytest

transformers = pytest.importorskip('transformers')

from runtimes import hf_runtime
from runtimes.hf_runtime import HFRuntime


def _snapshot(tmp_path, *, config = True, weights = 'pytorch_model.bin'):
    if config: (tmp_path / 'config.json').write_text(json.dumps({'architectures' : ['XLMRobertaModel']}))
    if weights: (tmp_path / weights).write_bytes(b'')
    return str(tmp_path)

@pytest.mark.parametrize('config, weights, missing', [
    (True, 'pytorch_model.bin', []),
    (True, 'model.safetensors', []),
    (False, 'model.safetensors', ['config.json']),
    (True, None, ['the model weights'])
])
def test_missing_files(tmp_path, config, weights, missing):
    assert hf_runtime._missing_files(_snapshot(tmp_path, config = config, weights = weights)) == missing

@pytest.mark.torch
@pytest.mark.parametrize('cached', [True, False])
def test_a_cached_repo_is_loaded_from_its_snapshot(tmp_path, monkeypatch, cached):
    import utils.generic_utils as generic_utils

    snapshot = _snapshot(tmp_path)
    resolved, loaded = [], []

    def resolve(name, *, validate = None, **kwargs):
        resolved.append(name)
        return snapshot if cached and not validate(snapshot) else name

    monkeypatch.setattr(generic_utils, 'resolve_hf_snapshot', resolve)
    monkeypatch.setattr(transformers.AutoModel, 'from_pretrained', lambda path, **kwargs: loaded.append((path, kwargs)))

    HFRuntime.load_engine('BAAI/bge-m3')
    assert resolved == ['BAAI/bge-m3']
    assert loaded == [(snapshot if cached else 'BAAI/bge-m3', {'device_map' : 'cuda', 'dtype' : 'float16'})]
