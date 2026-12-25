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

import logging

from loggers import timer
from utils.keras import ops
from utils.generic_utils import get_annotations
from .runtime import Runtime
from .saved_model_runtime import _redirection_wrapper, _get_tf_spec

logger  = logging.getLogger(__name__)

class ONNXRuntime(Runtime):
    def __init__(self, path, *, prepare = None, ** kwargs):
        super().__init__(path, ** kwargs)
        
        self.prepare    = prepare
        
        self.argnames   = [inp.name for inp in self.engine.get_inputs()]
        self.dtypes     = {
            inp.name : inp.type[:-1].split('(')[1]
            for inp in self.engine.get_inputs()
        }

    @property
    def base_dtype(self):
        """ Precision of the session, taken from its first floating-point input. """
        for name in self.argnames:
            if 'float' in self.dtypes[name]: return self.dtypes[name]
        return 'float32'

    @timer(name = 'ONNX runtime inference')
    def __call__(self, * args, recompile = False, ** kwargs):
        kwargs.update({name : arg for name, arg in zip(self.argnames, args)})
        
        inputs = kwargs
        if self.prepare is not None:
            inputs = self.prepare(** inputs)

        inputs = {
            k : ops.convert_to_numpy(v, self.dtypes[k]) for k, v in inputs.items() if k in self.dtypes
        }
        outputs = self.engine.run(None, inputs)
        return outputs[0] if len(outputs) == 1 else outputs
    
    @staticmethod
    def load_engine(path, ** _):
        import onnxruntime as ort
        
        return ort.InferenceSession(path, providers = ['CUDAExecutionProvider'])

    @classmethod
    def from_tensorflow(cls, function, path, *, signature = None, opset = 18, ** kwargs):
        import tf2onnx
        import tensorflow as tf
        
        if not signature:
            signature = get_annotations(function)
        
        names, spec = list(zip(* signature.items()))
        tf2onnx.convert.from_function(
            tf.function(_redirection_wrapper(function, names)),
            input_signature = _get_tf_spec(spec),
            opset = opset,
            output_path = path
        )
        return cls(path)

    @classmethod
    def from_torch(cls, function, path, ** kwargs):
        return cls(export_torch(function, path, ** kwargs))

def export_torch(function, path, *, signature = None, opset = 18, ** _):
    """
        Exports a torch `function` (or `nn.Module`) to the ONNX file `path`, and returns this path.

        `signature` : the `{name : TensorSpec}` of its inputs (its annotations by default), a `None` dimension being
        dynamic
    """
    import torch

    if not signature: signature = get_annotations(function)
    names = tuple(signature)

    class ExportedFunction(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.function = function

        def forward(self, * args):
            return self.function(** dict(zip(names, args)))

    torch.onnx.export(
        ExportedFunction(),
        tuple(_tensor_from_spec(spec) for spec in signature.values()),
        path,
        input_names     = names,
        output_names    = ['output'],
        opset_version   = opset,
        # a single entry : the `* args` of `forward`
        dynamic_shapes  = (tuple(
            {i : torch.export.Dim.DYNAMIC for i, dim in enumerate(spec.shape) if dim is None}
            for spec in signature.values()
        ), )
    )
    return path

def _tensor_from_spec(spec):
    import torch
    
    assert spec.shape is not None, 'The shape must be defined !'
    # not 1 for a dynamic dimension : the exporter would consider it as static
    shape = tuple(2 if dim is None else dim for dim in spec.shape)
    return torch.zeros(shape, dtype = getattr(torch, spec.dtype or 'float32'))
