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
    The environment variables of TRT-LLM, set when this module is imported : it has to be before any import of
    `tensorrt_llm` / `mpi4py`, which read them at their own import (in this process and in the worker of the engine).
    An explicit value always wins.
"""
import os
import logging

from importlib import metadata

from utils.generic_utils import get_module_version

def get_cache_dir():
    """ The cache directory of the installed TRT-LLM version (`None` without `tensorrt_llm`) """
    try:
        version = get_module_version('tensorrt_llm')
    except metadata.PackageNotFoundError:
        return None
    return os.path.join(os.path.expanduser('~'), '.cache', 'tensorrt_llm', version)

def set_mpi_defaults():
    """
        Pins Open MPI to the loopback, which it excludes by default : the worker of the engine lives on this machine,
        and may not be reachable otherwise (« Unable to find reachable pairing between local and remote interfaces »)
    """
    for name in ('OMPI_MCA_btl_tcp_if_include', 'OMPI_MCA_oob_tcp_if_include'):
        os.environ.setdefault(name, 'lo')

def set_cache_defaults():
    """
        Makes the startup caches of TRT-LLM persistent, in the directory of the installed version :
            - `TORCHINDUCTOR_CACHE_DIR` : the `torch.compile`'d helpers
            - `TLLM_AUTOTUNER_CACHE_PATH`   : the tactics chosen by the autotuner
            - `TLLM_KV_CACHE_CAPACITY_CACHE_PATH`   : the KV cache budget, which skips its estimation pass
            - `TLLM_WEIGHT_SNAPSHOT_DIR`    : the loaded weights (~ the size of the checkpoint)
        The last two are only read by the TRT-LLM fork of the project.

        /!\\ The snapshots must not be shared between versions : each one would delete those of the other
    """
    cache = get_cache_dir()
    if cache is None: return

    for name, path in (
        ('TORCHINDUCTOR_CACHE_DIR',     os.path.join(cache, 'inductor')),
        ('TLLM_AUTOTUNER_CACHE_PATH',   os.path.join(cache, 'autotuner', 'cache.json')),
        ('TLLM_KV_CACHE_CAPACITY_CACHE_PATH', os.path.join(cache, 'kv_cache_capacity', 'cache.json')),
        ('TLLM_WEIGHT_SNAPSHOT_DIR',    os.path.join(cache, 'weight_snapshots'))
    ):
        os.environ.setdefault(name, path)

set_mpi_defaults()
# the warnings explain the errors (KV cache too small, stalled scheduler...), and a healthy service logs none
os.environ.setdefault('TLLM_LOG_LEVEL', 'warning')
set_cache_defaults()

logging.getLogger('tensorrt_llm').setLevel(logging.ERROR)
