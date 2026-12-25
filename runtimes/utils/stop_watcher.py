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

import re

class StopWatcher:
    """
        Host-side enforcement of a `stop_condition` : a regex (`str`) or a callable on the decoded text, which has no
        counterpart in the engines. The runtime calls `should_stop` with the *cumulated* ids of a request (without its
        prompt) at each step, and aborts the request on match : the incremental decoding stays in this process, with
        the project `Tokenizer`, for one generation step of latency.

        The decoding state is per request (`decode_stream` is stateful and must never be shared).
    """
    def __init__(self, condition, tokenizer, batch_size):
        if tokenizer is None:
            raise ValueError('`stop_condition` requires a `tokenizer` to decode the generation')

        if isinstance(condition, str):
            _regex    = condition
            condition = lambda text: re.search(_regex, text) is not None

        self.condition  = condition
        self.tokenizer  = tokenizer

        self._states    = [None] * batch_size

    def should_stop(self, index, tokens):
        text, _, self._states[index] = self.tokenizer.decode_stream(tokens, self._states[index])
        return bool(self.condition(text))
