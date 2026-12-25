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

""" `TensorRTLLMAPIRuntime.max_input_length` : the prompt bound the LLM API actually enforces, per
backend (no `tensorrt_llm` import, the engine arguments are stubbed), its audio prompts and its errors. """

from types import SimpleNamespace

import pytest

from runtimes.trt_llm.api_runtime import TensorRTLLMAPIRuntime, _backend


def _max_input_length(** args):
    runtime = SimpleNamespace(_args = SimpleNamespace(** args))
    return TensorRTLLMAPIRuntime.max_input_length.fget(runtime)


class TorchLlmArgs(SimpleNamespace):
    """ Stands for the `TorchLlmArgs` of a version without the `backend` field """


def test_pytorch_backend_ignores_the_unchecked_max_input_len():
    # the TRT-LLM default `max_input_len = 1024` is never checked by the pytorch backend : it must
    # not cap the prompt budget (it used to, silently)
    assert _max_input_length(backend = 'pytorch', max_input_len = 1024, max_num_tokens = 4096) == 4096

def test_chunked_prefill_lifts_the_max_num_tokens_bound():
    # the prompt is prefilled in chunks : only `max_seq_len` bounds it
    assert _max_input_length(
        backend = 'pytorch', max_input_len = 1024, max_num_tokens = 4096, max_seq_len = 12288, enable_chunked_prefill = True
    ) == 12288
    assert _max_input_length(backend = 'pytorch', max_input_len = 1024, max_num_tokens = 4096, enable_chunked_prefill = True) is None

def test_max_seq_len():
    assert TensorRTLLMAPIRuntime.max_seq_len.fget(SimpleNamespace(_args = SimpleNamespace(max_seq_len = 12288))) == 12288
    assert TensorRTLLMAPIRuntime.max_seq_len.fget(SimpleNamespace(_args = SimpleNamespace())) is None
    assert TensorRTLLMAPIRuntime.max_seq_len.fget(SimpleNamespace(_args = None)) is None

@pytest.mark.parametrize('backend', [None, '_autodeploy'])
def test_other_backends_keep_max_input_len(backend):
    """ The legacy TRT engines (`TrtLlmArgs`, no `backend`) and `_autodeploy` check `max_input_len` """
    assert _max_input_length(backend = backend, max_input_len = 1024, max_num_tokens = 4096) == 1024
    assert _max_input_length(backend = backend, max_input_len = 8192, max_num_tokens = 4096) == 4096
    assert _max_input_length(
        backend = backend, max_input_len = 1024, max_num_tokens = 4096, max_seq_len = 12288, enable_chunked_prefill = True
    ) == 1024

def test_backend_resolution():
    assert _backend(SimpleNamespace(backend = 'pytorch')) == 'pytorch'
    assert _backend(TorchLlmArgs(backend = None)) == 'pytorch'
    assert _backend(SimpleNamespace()) is None

def test_no_engine():
    assert TensorRTLLMAPIRuntime.max_input_length.fget(SimpleNamespace(_args = None)) is None

def test_min_new_tokens_is_the_min_tokens_of_the_llm_api():
    from runtimes.trt_llm.sampling import _rename_params
    assert _rename_params['min_new_tokens'] == 'min_tokens' and _rename_params['max_new_tokens'] == 'max_tokens'

def test_logits_processors_is_the_logits_processor_of_the_llm_api():
    from runtimes.trt_llm.sampling import _rename_params
    assert _rename_params['logits_processors'] == 'logits_processor'

def test_audio_encoder_decoder_detection():
    from runtimes.trt_llm.checkpoint import is_audio_encoder_decoder
    assert is_audio_encoder_decoder(SimpleNamespace(model_type = 'whisper', is_encoder_decoder = True))
    assert not is_audio_encoder_decoder(SimpleNamespace(model_type = 't5', is_encoder_decoder = True))
    assert not is_audio_encoder_decoder(SimpleNamespace())

def _audio_runtime():
    """ A whisper-like engine : the decoded prompt spells the ids, at 16 kHz """
    return SimpleNamespace(engine = SimpleNamespace(
        tokenizer   = SimpleNamespace(decode = lambda ids, skip_special_tokens = True: ''.join(
            '<|{}|>'.format(i) for i in ids
        )),
        input_processor = SimpleNamespace(sampling_rate = 16000)
    ))

def test_audio_prompts_carry_the_raw_audio_and_the_text_decoder_prompt():
    import numpy as np

    audios  = np.ones((2, 100, 1), dtype = 'float64')
    prompts = TensorRTLLMAPIRuntime._prepare_audio_prompts(_audio_runtime(), audios, [[1, 2, 3], [1, 4, 3]])

    assert [p['prompt'] for p in prompts] == ['<|1|><|2|><|3|>', '<|1|><|4|><|3|>']
    for prompt in prompts:
        (audio, rate), = prompt['multi_modal_data']['audio']
        assert rate == 16000 and audio.shape == (100, ) and audio.dtype == np.float32

def test_audio_prompts_default_to_the_checkpoint_prompt():
    import numpy as np

    prompts = TensorRTLLMAPIRuntime._prepare_audio_prompts(_audio_runtime(), np.zeros((50, ), 'float32'))
    assert len(prompts) == 1 and prompts[0]['prompt'] == ''

def test_audio_prompts_need_one_decoder_prompt_per_audio():
    import numpy as np

    with pytest.raises(AssertionError):
        TensorRTLLMAPIRuntime._prepare_audio_prompts(_audio_runtime(), np.zeros((2, 50)), [[1, 2]])

def test_kv_budget_fraction_discounts_the_weights(tmp_path, monkeypatch):
    from utils.keras import gpu
    from runtimes.trt_llm.engine_config import _kv_budget_fraction

    (tmp_path / 'model.safetensors').write_bytes(b'\0' * 1000)
    # a legacy copy of the weights next to the safetensors is not loaded : it must not be discounted
    (tmp_path / 'original_model.pt').write_bytes(b'\0' * 5000)
    monkeypatch.setattr(gpu, 'get_gpu_memory_infos', lambda gpu = 0: {'free' : 11000})

    assert _kv_budget_fraction(2500, str(tmp_path)) == 0.25
    assert _kv_budget_fraction(50000, str(tmp_path)) == 1.


# ---------------------------------------------------------------------------------------------
#  Dead engine : `EngineFailure` instead of the error of each request
# ---------------------------------------------------------------------------------------------

class EngineDeadError(RuntimeError):
    """ Stands for `tensorrt_llm.executor.utils.EngineDeadError` (matched by name : no import) """

_LOOP_ERROR = RuntimeError('Event loop terminated with error: V2 scheduler deadlock: 0 generation and 2 context')

def _engine(healthy = True, fatal = None):
    return SimpleNamespace(_executor = SimpleNamespace(check_health = lambda: healthy, _fatal_error = fatal))

def _runtime(engine = None, on_engine_failure = None):
    import threading

    runtime = object.__new__(TensorRTLLMAPIRuntime)
    runtime.path, runtime.engine = 'model', engine if engine is not None else _engine()
    runtime.perf_recorder, runtime._local = None, threading.local()
    if on_engine_failure is not None: runtime.on_engine_failure = on_engine_failure
    return runtime

@pytest.mark.parametrize('engine, error, dead', [
    (_engine(), _LOOP_ERROR, True),
    (_engine(), RuntimeError('Event loop shut down before a response was received for request 3.'), True),
    (_engine(), EngineDeadError('MPI worker rank 0 (pid 12) exited unexpectedly'), True),
    # the error of a request : the engine is up
    (_engine(), ValueError('The prompt is too long'), False),
    (_engine(), None, False),
    # the executor knows : any error (or none) reveals it
    (_engine(healthy = False, fatal = RuntimeError('worker died')), ValueError('whatever'), True),
    (_engine(healthy = False), None, True),
    # nothing to ask
    (SimpleNamespace(), ValueError('whatever'), False)
])
def test_dead_engine_reason(engine, error, dead):
    from runtimes.trt_llm.api_runtime import _dead_engine_reason

    assert (_dead_engine_reason(engine, error) is not None) == dead

def test_a_failing_health_check_is_not_a_dead_engine():
    from runtimes.trt_llm.api_runtime import _dead_engine_reason

    def check_health(): raise OSError('queue closed')
    assert _dead_engine_reason(SimpleNamespace(_executor = SimpleNamespace(check_health = check_health))) is None

def test_engine_failure_is_sticky_and_notified_once():
    from runtimes import EngineFailure

    notified = []
    runtime  = _runtime(on_engine_failure = lambda runtime, failure: notified.append((runtime, failure)))
    assert runtime.failure is None and runtime.check_health()

    with pytest.raises(EngineFailure, match = 'V2 scheduler deadlock') as raised:
        runtime._raise_engine_failure(_LOOP_ERROR)
    assert raised.value.__cause__ is _LOOP_ERROR

    assert isinstance(runtime.failure, EngineFailure) and not runtime.check_health()
    assert notified == [(runtime, runtime.failure)]

    # the next requests, whatever their own error, and the other runtimes of the engine
    with pytest.raises(EngineFailure): runtime._raise_engine_failure(ValueError('submit request failed'))
    with pytest.raises(EngineFailure): _runtime(runtime.engine)._raise_engine_failure()
    assert len(notified) == 1

def test_the_error_of_a_request_is_not_an_engine_failure():
    runtime = _runtime(on_engine_failure = lambda * args: pytest.fail('the engine is up'))
    runtime._raise_engine_failure(ValueError('The prompt is too long'))
    assert runtime.failure is None and runtime.check_health()

def test_a_failing_notification_does_not_hide_the_failure():
    from runtimes import EngineFailure

    def on_engine_failure(runtime, failure): raise OSError('no way out')
    with pytest.raises(EngineFailure):
        _runtime(on_engine_failure = on_engine_failure)._raise_engine_failure(_LOOP_ERROR)

def test_a_dead_engine_fails_its_requests_up_front():
    from runtimes import EngineFailure

    engine  = _engine()
    engine._runtime_failure = EngineFailure('The engine `model` is dead : deadlock')
    with pytest.raises(EngineFailure, match = 'deadlock'):
        _runtime(engine)([[1, 2, 3]])

class _FailingResult:
    """ A streamed request of the LLM API failing at its first step """
    finished = False

    def __init__(self, error): self.error = error
    def __next__(self): raise self.error
    def abort(self): pass

def test_stream_errors_go_through_on_error():
    from runtimes import EngineFailure
    from runtimes.trt_llm.stream import APIInferenceStream

    runtime = _runtime()
    with pytest.raises(EngineFailure):
        APIInferenceStream([_FailingResult(_LOOP_ERROR)], on_error = runtime._raise_engine_failure).consume()

    # the error of the request itself is raised as it is, with or without `on_error`
    error = ValueError('The prompt is too long')
    for kwargs in ({}, {'on_error' : _runtime()._raise_engine_failure}):
        with pytest.raises(ValueError) as raised:
            APIInferenceStream([_FailingResult(error)], ** kwargs).consume()
        assert raised.value is error



# ---------------------------------------------------------------------------------------------
#  A prompt longer than the model : `ContextLengthError` (the engine stays up)
# ---------------------------------------------------------------------------------------------

_LENGTH_ERROR = ValueError(
    "This model's maximum context length is 12288 tokens. However, your messages resulted in 12569 tokens. "
    "Please reduce the length of the messages."
)

def test_a_prompt_too_long_is_a_context_length_error():
    from runtimes import ContextLengthError

    runtime = _runtime(on_engine_failure = lambda * args: pytest.fail('the engine is up'))
    with pytest.raises(ContextLengthError) as raised:
        runtime._raise_engine_failure(_LENGTH_ERROR)
    assert raised.value.n_tokens == 12569 and raised.value.max_length == 12288
    assert raised.value.__cause__ is _LENGTH_ERROR and runtime.check_health()

def test_a_streamed_prompt_too_long_is_a_context_length_error():
    from runtimes import ContextLengthError
    from runtimes.trt_llm.stream import APIInferenceStream

    with pytest.raises(ContextLengthError):
        APIInferenceStream([_FailingResult(_LENGTH_ERROR)], on_error = _runtime()._raise_engine_failure).consume()

def test_finish_reasons_of_a_stream():
    from runtimes.trt_llm.stream import APIInferenceStream

    results = [
        SimpleNamespace(outputs = [SimpleNamespace(finish_reason = 'length')]),
        SimpleNamespace(outputs = [SimpleNamespace(finish_reason = None)]),
        SimpleNamespace()
    ]
    assert APIInferenceStream(results).finish_reasons == [['length'], [None], []]
