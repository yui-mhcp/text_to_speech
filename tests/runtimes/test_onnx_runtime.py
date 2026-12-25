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

""" `export_torch` : a torch function exported to ONNX (on CPU, evaluated by the reference implementation of `onnx`) """

import numpy as np
import pytest

onnx    = pytest.importorskip('onnx')
torch   = pytest.importorskip('torch')
pytest.importorskip('onnxscript')

from onnx.reference import ReferenceEvaluator

from utils.keras import TensorSpec
from runtimes.onnx_runtime import export_torch
from runtimes.tensorrt_runtime import TensorRTRuntime


def _similarity(x : TensorSpec(shape = (None, 4), dtype = 'float32'), y : TensorSpec(shape = (None, 4), dtype = 'float32')):
    return x @ y.T + 1.

def _evaluate(path, ** inputs):
    return ReferenceEvaluator(onnx.load(path)).run(None, inputs)[0]

def test_export_a_function_with_dynamic_dimensions(tmp_path):
    path = str(tmp_path / 'model.onnx')
    assert export_torch(_similarity, path) == path

    x, y = np.random.rand(3, 4).astype('float32'), np.random.rand(5, 4).astype('float32')
    np.testing.assert_allclose(_evaluate(path, x = x, y = y), x @ y.T + 1., rtol = 1e-5)

def test_export_a_module(tmp_path):
    module, x = torch.nn.Linear(4, 2), np.ones((3, 4), 'float32')
    path = export_torch(module, str(tmp_path / 'model.onnx'), signature = {'input' : TensorSpec(shape = (None, 4), dtype = 'float32')})
    np.testing.assert_allclose(_evaluate(path, input = x), module(torch.from_numpy(x)).detach().numpy(), rtol = 1e-5)

def test_tensorrt_is_built_from_the_exported_file(tmp_path, monkeypatch):
    built = []
    monkeypatch.setattr(TensorRTRuntime, 'from_onnx', classmethod(lambda cls, onnx_path, path, ** _: built.append((onnx_path, path))))

    TensorRTRuntime.from_torch(_similarity, str(tmp_path / 'model.engine'))
    assert built == [(str(tmp_path / 'model.onnx'), str(tmp_path / 'model.engine'))] and (tmp_path / 'model.onnx').exists()
