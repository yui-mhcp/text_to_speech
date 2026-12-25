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

""" The code run by the pre-spawned MPI worker, and when it is spawned (no `tensorrt_llm` import) """

import os

import pytest
import utils

from runtimes.trt_llm.worker import prewarm_code, start_worker_session

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(utils.__file__)))


def test_the_worker_imports_the_project():
    """ The project root is on the path of the pre-spawned worker, with or without the project input processor : the
        project objects pickled to it (a logits processor) are importable there """
    for model_dir in (None, '/a/model'):
        code = prewarm_code(model_dir)
        compile(code, 'worker', 'exec')
        assert 'sys.path.insert(0, {!r})'.format(ROOT) in code
        assert ('install_input_processor' in code) == (model_dir is not None)

def test_the_worker_installs_the_processor_of_the_running_project():
    code = prewarm_code('/ckpt')
    assert 'from runtimes.trt_llm.inputs import install_input_processor' in code
    assert "install_input_processor('/ckpt')" in code

@pytest.mark.parametrize('kwargs', [
    {'tensor_parallel_size' : 2}, {'orchestrator_type' : 'ray'}, {'gather_generation_logits' : True}
])
def test_no_worker_when_the_llm_would_not_spawn_one(monkeypatch, kwargs):
    monkeypatch.setenv('TLLM_WORKER_USE_SINGLE_PROCESS', '0')
    assert start_worker_session(kwargs) is None

def test_no_worker_in_single_process(monkeypatch):
    monkeypatch.setenv('TLLM_WORKER_USE_SINGLE_PROCESS', '1')
    assert start_worker_session({}) is None
