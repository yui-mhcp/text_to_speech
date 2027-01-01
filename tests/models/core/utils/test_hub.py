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

""" Pure-``pytest`` tests for :mod:`models.core.utils.hub` (never the network : `snapshot_download` is replaced).

The package `conftest` already redirects `get_saving_dir` to a temp dir (autouse `isolated_saving_dir`).
"""

import os
import json

import pytest

import models

from models.core.utils import hub
from models.core.utils.hub import download_pretrained, ensure_pretrained, is_downloadable
from models.core.utils.saving import get_model_dir, get_model_config, get_saving_dir, is_model_name

from tests.models.core._helpers import DummyModel

huggingface_hub = pytest.importorskip('huggingface_hub')

_CONFIG = {
    'class_name' : 'DummyModel',
    'config'     : {'runtime' : 'fake', 'mel_fn' : 'pretrained_models/demo/saving/mel_fn.json', 'lang' : 'fr'}
}

def _write_model(directory, config = _CONFIG):
    os.makedirs(os.path.join(directory, 'saving'), exist_ok = True)
    with open(os.path.join(directory, 'config.json'), 'w') as file:
        json.dump(config, file)


@pytest.fixture
def downloads(monkeypatch):
    """ Publishes the model `demo`, and returns the calls to `snapshot_download` """
    calls = []
    def snapshot_download(repo_id, *, revision, local_dir):
        calls.append((repo_id, revision))
        _write_model(local_dir)
        os.makedirs(os.path.join(local_dir, '.cache', 'huggingface'))
        return local_dir

    monkeypatch.setattr(hub, '_hub_models', {'demo' : ('org/demo', 'v1.0')})
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', snapshot_download)
    return calls


# --- the registry ------------------------------------------------------------------

def test_the_published_models_are_pinned_to_a_tag():
    for name, (repo_id, revision) in hub._hub_models.items():
        assert repo_id.endswith('/' + name)
        assert revision.startswith('v')

def test_is_downloadable(downloads):
    assert is_downloadable('demo')
    assert not is_downloadable('other')
    assert not is_downloadable(None)
    assert not is_downloadable({'name' : 'demo'})


# --- download ----------------------------------------------------------------------

def test_download_installs_the_model(downloads):
    assert download_pretrained('demo') == get_model_dir('demo')
    assert downloads == [('org/demo', 'v1.0')]
    assert is_model_name('demo')
    # neither the temporary directory, nor the metadata of the download
    assert os.listdir(get_saving_dir()) == ['demo']
    assert sorted(os.listdir(get_model_dir('demo'))) == ['config.json', 'saving']

def test_download_relocates_the_paths_of_the_config(downloads):
    download_pretrained('demo')
    assert get_model_config('demo') == {
        'runtime' : 'fake', 'mel_fn' : os.path.join(get_model_dir('demo'), 'saving/mel_fn.json'), 'lang' : 'fr'
    }

def test_a_local_model_is_never_downloaded(downloads):
    _write_model(get_model_dir('demo'))
    assert ensure_pretrained('demo')
    assert download_pretrained('demo') == get_model_dir('demo')
    assert downloads == []

def test_an_unpublished_model_is_never_downloaded(downloads):
    assert not ensure_pretrained('other')
    with pytest.raises(ValueError):
        download_pretrained('other')
    assert downloads == []

def test_an_interrupted_download_leaves_nothing(downloads, monkeypatch):
    def interrupted(repo_id, *, revision, local_dir):
        _write_model(local_dir)
        raise ConnectionError('interrupted')
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', interrupted)

    with pytest.raises(ConnectionError):
        ensure_pretrained('demo')
    assert not is_model_name('demo')
    assert os.listdir(get_saving_dir()) == []

def test_the_files_of_the_user_are_never_overwritten(downloads):
    os.makedirs(get_model_dir('demo'))
    with open(get_model_dir('demo', 'notes.txt'), 'w') as file: file.write('mine')

    with pytest.raises(FileExistsError):
        ensure_pretrained('demo')
    assert downloads == []
    assert os.listdir(get_model_dir('demo')) == ['notes.txt']

def test_an_empty_directory_is_replaced(downloads):
    os.makedirs(get_model_dir('demo'))
    assert ensure_pretrained('demo')
    assert is_model_name('demo')

def test_a_concurrent_download_is_kept(downloads, monkeypatch):
    def concurrent(repo_id, *, revision, local_dir):
        _write_model(local_dir)
        _write_model(get_model_dir('demo'), {'class_name' : 'DummyModel', 'config' : {'lang' : 'en'}})
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', concurrent)

    download_pretrained('demo')
    assert get_model_config('demo') == {'lang' : 'en'}
    assert os.listdir(get_saving_dir()) == ['demo']


# --- `get_pretrained` --------------------------------------------------------------

def test_get_pretrained_downloads_at_the_first_use(downloads, monkeypatch):
    monkeypatch.setattr(models, 'DummyModel', DummyModel, raising = False)

    model = models.get_pretrained('demo')
    assert isinstance(model, DummyModel)
    assert models.get_pretrained('demo') is model
    assert len(downloads) == 1

def test_get_pretrained_of_an_unknown_model(downloads):
    with pytest.raises(ValueError):
        models.get_pretrained('other')
    assert downloads == []
