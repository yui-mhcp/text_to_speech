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

import os
import shutil
import logging
import tempfile

from utils import dump_json, load_json
from .saving import get_model_dir, get_saving_dir, is_model_name

__all__ = ['is_downloadable', 'download_pretrained', 'ensure_pretrained']

logger = logging.getLogger(__name__)

# The models published on the Hugging Face hub : `{name : (repo id, revision)}`. The revision is a tag, so that an update
# of the weights never changes the models of an older version of the code.
_hub_models = {
    'pretrained_tacotron2'  : ('yui-mhcp/pretrained_tacotron2', 'v1.0'),
    'sv2tts_siwis_v3'       : ('yui-mhcp/sv2tts_siwis_v3', 'v1.0'),
    'WaveGlow'              : ('yui-mhcp/WaveGlow', 'v1.0'),
    'audio_encoder_256_mel_lstm'    : ('yui-mhcp/audio_encoder_256_mel_lstm', 'v1.0'),
    'east'                  : ('yui-mhcp/east', 'v1.0'),
    'crnn_en'               : ('yui-mhcp/crnn_en', 'v1.0'),
    'yolo_faces'            : ('yui-mhcp/yolo_faces', 'v1.0')
}

# the root of the paths saved in the published configurations (e.g. `mel_fn`)
_published_root = 'pretrained_models'

def is_downloadable(name):
    """ Whether the model `name` is published on the hub """
    return isinstance(name, str) and name in _hub_models

def ensure_pretrained(name):
    """ Downloads the model `name` if it is published and not available locally. Returns whether it is available. """
    if not isinstance(name, str): return False
    if is_model_name(name):       return True
    if not is_downloadable(name): return False

    download_pretrained(name)
    return True

def download_pretrained(name):
    """
        Downloads the published model `name` in the saving directory, and returns its directory

        The files are first downloaded in a temporary directory, renamed once complete : an interrupted download never
        leaves a partial model behind. An existing directory without `config.json` is not a model, but it is never
        overwritten (it may hold user files) : it raises a `FileExistsError`.
    """
    if not is_downloadable(name):
        raise ValueError('The model `{}` is not published (available : {})'.format(name, tuple(_hub_models)))

    directory = get_model_dir(name)
    if is_model_name(name): return directory
    _check_available(directory)

    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise ImportError(
            'The model `{}` has to be downloaded : please run `pip install huggingface_hub`'.format(name)
        ) from e

    repo_id, revision = _hub_models[name]
    logger.info('Downloading `{}` from https://huggingface.co/{} ({})'.format(name, repo_id, revision))

    os.makedirs(get_saving_dir(), exist_ok = True)
    # in the saving directory : the final `os.rename` stays on the same file system
    tmp_dir = tempfile.mkdtemp(prefix = '.download-', dir = get_saving_dir())
    try:
        # `mkdtemp` creates a private directory (0700) : the model gets a sub-directory with the default permissions
        tmp_model = os.path.join(tmp_dir, name)
        snapshot_download(repo_id, revision = revision, local_dir = tmp_model)
        # the download metadata of `huggingface_hub`
        shutil.rmtree(os.path.join(tmp_model, '.cache'), ignore_errors = True)

        _relocate_config(os.path.join(tmp_model, 'config.json'), name)

        # another process may have downloaded the model in the meantime
        if not is_model_name(name):
            _check_available(directory)
            # Windows never renames onto a directory, even an empty one
            if os.path.isdir(directory): os.rmdir(directory)
            os.rename(tmp_model, directory)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors = True)

    return directory

def _check_available(directory):
    if os.path.isdir(directory) and os.listdir(directory):
        raise FileExistsError(
            '`{}` exists but has no `config.json` : move or remove it to download the model'.format(directory)
        )

def _relocate_config(config_file, name):
    """ Moves the paths of the published configuration from `pretrained_models/{name}` to the saving directory """
    infos   = load_json(config_file)
    prefix  = '{}/{}/'.format(_published_root, name)
    root    = get_model_dir(name)

    infos['config'] = {
        k : os.path.join(root, v[len(prefix) :]) if isinstance(v, str) and v.startswith(prefix) else v
        for k, v in infos['config'].items()
    }
    dump_json(config_file, infos, indent = 4)
