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

""" The MPI worker of a single-GPU engine, spawned ahead of the `LLM` """
import os

# imported by the worker while this process builds the `LLM`
_prewarm_imports = (
    'import tensorrt_llm.executor.worker, tensorrt_llm._torch.pyexecutor.model_loader, '
    'tensorrt_llm._torch.pyexecutor.py_executor_creator'
)

# the objects of the project pickled to the worker are imported from the project root. It goes **first** :
# `tensorrt_llm` adds a directory of cutlass to the path, which has a `utils` package of its own
_project_path   = """
import sys
if {root!r} in sys.path: sys.path.remove({root!r})
sys.path.insert(0, {root!r})
"""

# a failure keeps the stock processor, which only costs its loading time
_install_processor  = """
try:
    from {module} import install_input_processor
    install_input_processor({model_dir!r})
except Exception as e:
    print('[TensorRTLLMAPIRuntime] the worker keeps the stock input processor : {{}}'.format(e), file = sys.stderr)
"""

def start_worker_session(kwargs, *, project_processor = False, model_dir = None):
    """
        Spawns the MPI worker of the engine, which imports its modules in parallel with the setup of the `LLM`.

        Arguments :
            - kwargs    : the `LLM` arguments
            - project_processor : whether the worker installs the project input processor of `model_dir` too
        Return : the `MpiPoolSession` to give to the `LLM` (`_mpi_session`), `None` when it would not spawn a worker by
        itself (multi-GPU, in-process worker, logits gathering, launch by `mpirun`, ray)
    """
    if os.environ.get('TLLM_WORKER_USE_SINGLE_PROCESS', '0') == '1': return None
    if any((kwargs.get(name, None) or 1) != 1 for name in (
        'tensor_parallel_size', 'pipeline_parallel_size', 'context_parallel_size'
    )):
        return None
    if kwargs.get('orchestrator_type', None) == 'ray' or kwargs.get('gather_generation_logits', False):
        return None

    from tensorrt_llm.executor.utils import get_spawn_proxy_process_env
    from tensorrt_llm.llmapi.mpi_session import MpiPoolSession, external_mpi_comm_available

    if get_spawn_proxy_process_env() or external_mpi_comm_available(1): return None

    session = MpiPoolSession(n_workers = 1)
    # the first task of its queue : the `LLM` submits its own one behind it
    session.submit(exec, prewarm_code(model_dir if project_processor else None), {})
    return session

def prewarm_code(model_dir = None):
    """ The code run by the worker : its imports, its path, and the project input processor of `model_dir` (if given) """
    # the directory holding the top-level package of this module
    root = os.path.dirname(os.path.abspath(__file__))
    for _ in __package__.split('.'): root = os.path.dirname(root)

    code = _prewarm_imports + '\n' + _project_path.format(root = root)
    if model_dir is None: return code
    return code + _install_processor.format(module = __package__ + '.inputs', model_dir = model_dir)
