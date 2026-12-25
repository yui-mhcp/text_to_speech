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

""" `build_sampling_params` : the runtime arguments given to the `SamplingParams` of TRT-LLM (no engine) """

from types import SimpleNamespace

import pytest

pytest.importorskip('tensorrt_llm')

from runtimes.trt_llm.sampling import build_sampling_params

CONFIG = SimpleNamespace(vocab_size = 10)


def test_the_end_ids_are_split():
    params = build_sampling_params(CONFIG, [2, 3], 0, max_new_tokens = 5, min_new_tokens = 2)
    assert (params.end_id, params.stop_token_ids, params.pad_id) == (2, [3], 0)
    assert (params.max_tokens, params.min_tokens, params.detokenize) == (5, 2, False)

def test_the_stop_words_leave_the_end_id_unset():
    params = build_sampling_params(CONFIG, [2, 3], 0, stop_words = 'a')
    assert params.end_id is None and params.stop == ['a'] and params.stop_token_ids == [2, 3]
    with pytest.raises(ValueError): build_sampling_params(CONFIG, [2], 0, False, stop_words = 'a')

def test_no_way_to_stop():
    with pytest.raises(ValueError): build_sampling_params(CONFIG, [], -1, False)

def test_the_allowed_tokens_keep_the_end_ids_and_drop_the_padding():
    bias = build_sampling_params(CONFIG, [2], 0, allowed_tokens = [[4, 5], [6, 0]], banned_tokens = [5]).embedding_bias
    assert [i for i, value in enumerate(bias.tolist()) if value == 0.] == [2, 4, 6]
    with pytest.raises(ValueError): build_sampling_params(CONFIG, [2], 0, allowed_tokens = [10])

def test_the_beams_are_bounded_by_the_engine():
    params = build_sampling_params(CONFIG, [2], 0, True, 4, num_beams = 2)
    assert (params.n, params.best_of, params.use_beam_search) == (2, 4, True)
    with pytest.raises(ValueError): build_sampling_params(CONFIG, [2], 0, num_beams = 2)

def test_the_names_of_the_state_are_free_for_the_caller():
    params = build_sampling_params(CONFIG, [2], 0, return_perf_metrics = True, config = 'any', max_beam_width = 3)
    assert params.return_perf_metrics
    assert build_sampling_params(CONFIG, [2], 0, True, 1, True).return_perf_metrics
