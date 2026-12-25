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
import glob
import inspect

from functools import cached_property

from loggers import timer
from utils.keras import ops
from .runtime import Runtime

class HFRuntime(Runtime):
    @property
    def base_dtype(self):
        """ Precision the `transformers` model was loaded with (torch dtype -> str name). """
        dtype = getattr(self.engine, 'dtype', None)
        return str(dtype).rsplit('.', 1)[-1] if dtype is not None else 'float32'

    @property
    def embedding_dim(self):
        return self.engine.config.hidden_size
    
    @cached_property
    def argnames(self):
        return inspect.signature(self.engine.forward).parameters.keys()
    
    @timer(name = 'Transformers runtime inference')
    def __call__(self, * args, ** kwargs):
        import torch
        
        if 'kwargs' not in self.argnames:
            kwargs = {k : v for k, v in kwargs.items() if k in self.argnames}
        
        with torch.no_grad():
            args = [
                ops.convert_to_torch_tensor(arg, 'int32').to(device = self.engine.device)
                for arg in args
            ]
            if len(args) == 1 and len(args[0]) > 1 and 'attention_mask' not in kwargs:
                kwargs['attention_mask'] = args[0] != self.engine.config.pad_token_id
            
            out = self.engine(* args, ** kwargs)
            if self.engine.config.architectures[0] == 'XLMRobertaModel':
                out = out[0][:, 0]
                out = out / torch.functional.norm(out, dim = -1, keepdim = True)
            
        return out
    
    @staticmethod
    def load_engine(path, *, dtype = 'float16', ** _):
        """
            Loads the `transformers` model of `path` (HF repo id or checkpoint directory). A repo id
            already fully cached is loaded from its local snapshot : given the repo id itself,
            `from_pretrained` checks its files against the hub at every load (a dozen requests for
            BGE-M3, plus a background safetensors-conversion lookup when the repo only has `.bin`
            weights), and depends on the hub being reachable
        """
        from transformers import AutoModel
        
        return AutoModel.from_pretrained(_resolve_snapshot(path), device_map = 'cuda', dtype = dtype)

# any one of them : the weights of a `transformers` checkpoint
_weight_patterns    = ('*.safetensors', '*.bin')

def _resolve_snapshot(path):
    """ The local snapshot of the repo id `path` when it is fully cached, else `path` unchanged """
    from utils.generic_utils import resolve_hf_snapshot

    return resolve_hf_snapshot(path, validate = _missing_files)

def _missing_files(directory):
    """ What the snapshot `directory` lacks to be loaded (`[]` : complete) """
    missing = [] if os.path.exists(os.path.join(directory, 'config.json')) else ['config.json']
    if not any(glob.glob(os.path.join(directory, pattern)) for pattern in _weight_patterns):
        missing.append('the model weights')
    return missing