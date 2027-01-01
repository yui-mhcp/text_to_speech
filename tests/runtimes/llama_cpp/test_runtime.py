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

""" The llama.cpp runtimes against a fake `llama-server` (see `_fake_llama_server`) : no model, no GPU """

import os
import sys
import time
import threading
import subprocess
import numpy as np
import pytest

from utils.text import Tokenizer
from runtimes import Runtime, EngineFailure, ContextLengthError, build_runtime
from runtimes.llama_cpp import server as server_module
from runtimes.llama_cpp.server import SERVER_VARIABLE, LlamaServer, find_server, model_args
from runtimes.utils.stop_watcher import StopWatcher

from . import _fake_llama_server as fake
from ._fake_llama_server import EOS, MARKER, FakeLlamaServer

ROOT    = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
IMAGE   = ('<|vision_start|>', '<|image_pad|>', '<|vision_end|>')

@pytest.fixture
def tokenizer():
    return Tokenizer(
        ['<eos>', * 'abcdefghij', ' ', 'é', '🍊'], level = 'char', cleaners = [], eos_token = '<eos>', pad_token = '<eos>',
        additional_tokens = list(IMAGE)
    )

@pytest.fixture(autouse = True)
def _clean_engines():
    before = dict(Runtime._engines)
    yield
    for engine in Runtime._engines.values():
        if hasattr(engine, 'stop'): engine.stop()
    Runtime._engines.clear()
    Runtime._engines.update(before)

@pytest.fixture
def serve(tokenizer):
    """ `serve(replies)` : the runtime of a fake server, and this server """
    servers = []
    def _serve(replies = (), ** kwargs):
        server = FakeLlamaServer(replies, ** kwargs).__enter__()
        servers.append(server)
        runtime = build_runtime('llama_cpp', server.url)
        runtime.set_tokens(eos_token = tokenizer.eos_token_idx, pad_token = tokenizer.blank_token_idx)
        runtime.set_tokenizer(tokenizer)
        return runtime, server
    yield _serve
    for server in servers: server.__exit__()

@pytest.fixture
def binary(tmp_path, monkeypatch):
    """ The fake server as a `llama-server` binary (a shell script) """
    if sys.platform == 'win32': pytest.skip('needs a shell script')
    path = tmp_path / 'llama-server'
    path.write_text('#!/bin/sh\nexec {} {} "$@"\n'.format(sys.executable, fake.__file__))
    path.chmod(0o755)
    monkeypatch.setenv(SERVER_VARIABLE, str(path))
    monkeypatch.setenv('FAKE_LLAMA_PID', str(tmp_path / 'pid'))
    return tmp_path / 'pid'

def reply(tokenizer, text, end = True):
    tokens = [(tokenizer[c], c.encode()) for c in text]
    return tokens + [(EOS, b'')] if end else tokens

def ids(tokenizer, text):
    return [tokenizer[c] for c in text]

def is_alive(pid):
    try:
        with open('/proc/{}/stat'.format(pid)) as f: return f.read().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False

def wait_dead(pid, timeout = 8.):
    end = time.time() + timeout
    while is_alive(pid) and time.time() < end: time.sleep(0.05)
    return not is_alive(pid)

""" Generation """

def test_generation(serve, tokenizer):
    runtime, server = serve([reply(tokenizer, 'abc')])

    assert runtime(np.array([[1, 2, 3]])) == [[ids(tokenizer, 'abc')]]
    assert server.bodies[0]['prompt'] == [1, 2, 3]
    assert server.bodies[0]['n_predict'] == -1
    assert runtime.last_cached_tokens == [(1, 3)]
    assert (runtime.max_seq_len, runtime.max_input_length, runtime.max_batch_size) == (128, 128, 2)

def test_the_default_sampling_is_greedy_and_explicit(serve, tokenizer):
    runtime, server = serve([reply(tokenizer, 'a')])
    runtime([[1]])
    runtime([[1]], temperature = 0.7, top_k = 20, repetition_penalty = 1.1, top_p = None)

    default, custom = server.bodies
    assert (default['temperature'], default['top_k'], default['top_p'], default['min_p']) == (0., 0, 1., 0.)
    assert (custom['temperature'], custom['top_k'], custom['repeat_penalty'], custom['top_p']) == (0.7, 20, 1.1, 1.)
    # the penalties cover the whole context (the server refuses a negative value)
    assert (default['repeat_last_n'], custom['repeat_last_n']) == (0, 128)

def test_streaming_yields_cumulated_ids(serve, tokenizer):
    runtime, _ = serve([reply(tokenizer, 'abc')])
    stream = runtime([[1]], streaming = True)

    assert list(stream) == [[[ids(tokenizer, 'abc'[: i])]] for i in (1, 2, 3)]
    assert stream.tokens == [[ids(tokenizer, 'abc')]]
    assert stream.finish_reasons == [['stop']]

def test_the_token_of_a_partial_character_is_recovered(serve, tokenizer):
    # the character is generated in two tokens : the first id is never sent
    data = '🍊'.encode()
    runtime, _ = serve([[(1, b'a'), (100, data[: 2]), (101, data[2 :]), (2, b'b'), (EOS, b'')]])
    assert tokenizer.decode_ids(runtime([[1]])[0][0]) == 'a🍊b'

def test_batch(serve, tokenizer):
    runtime, server = serve([reply(tokenizer, 'abcd')])
    assert runtime([[1], [2, 3]]) == [[ids(tokenizer, 'abcd')]] * 2
    assert sorted(body['prompt'] for body in server.bodies) == [[1], [2, 3]]

def test_max_new_tokens(serve, tokenizer):
    runtime, _ = serve([reply(tokenizer, 'abcd')])
    stream = runtime([[1]], streaming = True, max_new_tokens = 2)
    assert stream.consume() == [[ids(tokenizer, 'ab')]]
    assert stream.finish_reasons == [['length']]

@pytest.mark.parametrize('max_new_tokens, expected', [(None, 'abcd'), (10, 'abcd'), (3, 'abc'), (2, 'ab')])
def test_a_generation_ending_too_early_is_resumed(serve, tokenizer, max_new_tokens, expected):
    runtime, server = serve([reply(tokenizer, 'a'), reply(tokenizer, 'bx'.replace('x', 'j')), reply(tokenizer, 'cd')])
    out = runtime([[9]], min_new_tokens = 2, max_new_tokens = max_new_tokens)

    assert out == [[ids(tokenizer, expected)]]
    first, forced = server.bodies[: 2]
    assert 'logit_bias' not in first
    assert forced['prompt'] == [9, tokenizer['a']] and forced['n_predict'] == 1
    assert [EOS, False] in forced['logit_bias']
    if expected != 'ab': assert 'logit_bias' not in server.bodies[2]

def test_an_undeclared_end_token_is_learned(serve, tokenizer):
    runtime, server = serve([reply(tokenizer, 'ab')])
    runtime._end_ids = []
    assert runtime([[1]]) == [[ids(tokenizer, 'ab')]]
    assert runtime.end_ids == [EOS]

def test_allowed_and_banned_tokens(serve, tokenizer):
    runtime, server = serve([reply(tokenizer, 'a')])
    runtime([[1]], allowed_tokens = np.array([[3, 4], [5, EOS]], dtype = 'int32'), banned_tokens = [4])
    assert server.bodies[0]['grammar'] == 'root ::= <[3,5]>+'
    assert server.bodies[0]['logit_bias'] == [[4, False]]

def test_a_constrained_answer_is_not_resumed(serve, tokenizer):
    runtime, server = serve([reply(tokenizer, 'a')])
    assert runtime([[1]], allowed_tokens = [[1]], min_new_tokens = 2) == [[ids(tokenizer, 'a')]]
    assert len(server.bodies) == 1

@pytest.mark.parametrize('kwargs', [
    {'stop_condition' : 'bc'}, {'stop_condition' : lambda text: 'bc' in text}, {'stop_words' : ['bc', 'j']},
    {'stop_words' : 'bc', 'stop_condition' : 'j'}
])
def test_stop_condition(serve, tokenizer, kwargs):
    runtime, server = serve([reply(tokenizer, 'abcdef')])
    server.gate = threading.Event()
    threading.Timer(0.1, server.gate.set).start()
    stream = runtime([[1]], streaming = True, ** kwargs)
    assert stream.consume() == [[ids(tokenizer, 'abc')]]
    assert stream.finish_reasons == [['cancelled']]

def test_abort_from_another_thread_stops_the_generation(serve, tokenizer):
    runtime, server = serve([reply(tokenizer, 'abcdef')])
    server.gate = threading.Event()     # the second token never comes
    stream = runtime([[1]], streaming = True)

    threading.Timer(0.2, stream.abort).start()
    assert stream.consume() == [[ids(tokenizer, 'a')]]
    assert stream.is_aborted() and server.disconnected.wait(5)

@pytest.mark.parametrize('kwargs', [
    {'num_beams' : 2}, {'thinking_budget' : 10}, {'logits_processors' : [print]}
])
def test_unsupported_features(serve, tokenizer, kwargs):
    runtime, server = serve([reply(tokenizer, 'a')])
    with pytest.raises(NotImplementedError): runtime([[1]], ** kwargs)
    assert not server.bodies

""" Images """

def test_images_are_sent_with_the_text_of_the_prompt(serve, tokenizer):
    from io import BytesIO
    from base64 import b64decode
    from PIL import Image

    runtime, server = serve([reply(tokenizer, 'ok'.replace('ok', 'ab'))])
    image   = np.random.randint(0, 255, (64, 96, 3), dtype = np.uint8)
    prompt  = tokenizer.encode('a' + ''.join(IMAGE) + 'b', add_sos_and_eos = False, return_type = 'list')
    assert runtime.supports_multimodal_data
    assert runtime([prompt], multi_modal_data = {'image' : [image]}) == [[ids(tokenizer, 'ab')]]

    sent = server.bodies[0]['prompt']
    assert sent['prompt_string'] == 'a' + MARKER + 'b'
    assert np.array_equal(np.array(Image.open(BytesIO(b64decode(sent['multimodal_data'][0])))), image)
    # 2 * 3 tokens for the image
    request, = runtime.prepare_inputs([prompt], tokenizer, {'image' : [image]})
    assert request.expected_length == len(prompt) - 1 + 6

def test_each_image_needs_its_placeholder(serve, tokenizer):
    runtime, _ = serve([reply(tokenizer, 'a')])
    with pytest.raises(ValueError): runtime([[1, 2]], multi_modal_data = {'image' : [np.zeros((32, 32, 3), 'uint8')]})

def test_no_vision_projector(serve):
    assert not serve(vision = False)[0].supports_multimodal_data

""" Errors """

def test_a_prompt_too_long_is_a_context_length_error(serve, tokenizer):
    runtime, _ = serve([reply(tokenizer, 'a')], n_ctx = 4)
    with pytest.raises(ContextLengthError) as error: runtime([[1] * 6])
    assert (error.value.n_tokens, error.value.max_length) == (6, 4)
    assert runtime([[1]]) == [[ids(tokenizer, 'a')]]

def test_a_server_reached_by_its_url_may_come_back(serve, tokenizer):
    runtime, server = serve([reply(tokenizer, 'a')])
    server.__exit__()
    with pytest.raises(ConnectionError): runtime([[1]])
    assert runtime.failure is None

""" Server """

def test_model_args():
    assert model_args('user/model-GGUF:Q4_K_M') == ['-hf', 'user/model-GGUF:Q4_K_M']
    assert model_args('/tmp/model.gguf', mmproj = '/tmp/mmproj.gguf') == ['-m', '/tmp/model.gguf', '--mmproj', '/tmp/mmproj.gguf']
    assert model_args('user/model', mmproj = False) == ['-hf', 'user/model', '--no-mmproj']

def test_missing_binary(monkeypatch):
    monkeypatch.setenv(SERVER_VARIABLE, '/nowhere/llama-server')
    with pytest.raises(FileNotFoundError, match = SERVER_VARIABLE): find_server()

@pytest.mark.skipif(sys.platform != 'linux', reason = 'needs /proc')
def test_the_server_is_started_and_stopped_by_the_runtime(binary, tokenizer):
    runtime = build_runtime('llama_cpp', 'user/model', max_seq_len = 64)
    pid = int(binary.read_text())
    assert runtime.engine.is_owned and runtime.check_health() and is_alive(pid)
    assert runtime([[1]], tokenizer = tokenizer) == [[[5]]]

    runtime.release()
    assert wait_dead(pid) and not Runtime._engines

def test_a_failed_start_shows_the_logs_of_the_server(binary):
    with pytest.raises(RuntimeError, match = 'no such model'):
        build_runtime('llama_cpp', 'user/model', server_args = ['broken'])

def test_a_dead_server_is_an_engine_failure(binary, tokenizer):
    runtime, failures = build_runtime('llama_cpp', 'user/model'), []
    runtime.on_engine_failure = lambda _, failure: failures.append(failure)
    for _ in range(2):
        with pytest.raises(EngineFailure): runtime([[666]], tokenizer = tokenizer)
    assert len(failures) == 1 and not runtime.check_health()

@pytest.mark.skipif(sys.platform != 'linux', reason = 'needs /proc')
def test_the_server_does_not_outlive_its_owner(binary):
    # `os._exit` : what the sub-process of a model does on an engine failure
    subprocess.run([sys.executable, '-c', (
        'import os\nfrom runtimes import build_runtime\n'
        'build_runtime("llama_cpp", "user/model")\nos._exit(1)'
    )], cwd = ROOT, timeout = 60)
    assert wait_dead(int(binary.read_text()))

""" The progress of a start """

def download(* files):
    """ The event of the `(done, total)` of each file """
    return {'event' : 'download_progress', 'data' : {'progress' : {
        'http://hub/{}.gguf'.format(i) : {'done' : done, 'total' : total} for i, (done, total) in enumerate(files)
    }}}

def load(stage, value):
    return {'event' : 'status_change', 'data' : {
        'status' : 'loading', 'progress' : {'stages' : ['text_model', 'mmproj_model'], 'current' : stage, 'value' : value}
    }}

@pytest.fixture
def reported(monkeypatch):
    reports = []
    monkeypatch.setattr(Runtime, 'on_progress', lambda * progress: reports.append(progress))
    return reports

LOADING = [
    download((0, 60), (10, 40)), download((30, 60), (40, 40)), {'event' : 'download_finished'},
    {'event' : 'status_change', 'data' : {'status' : 'loading'}}, load('text_model', 0.5), load('mmproj_model', 0.5)
]

def test_the_progress_of_the_download_then_of_the_loading_is_reported(reported, monkeypatch):
    monkeypatch.setattr(server_module, 'PROGRESS_INTERVAL', 0.)
    with FakeLlamaServer(loading = LOADING) as server:
        LlamaServer(server.url).wait_ready(10)
        # nobody listens to a server once it is ready
        assert server.disconnected.wait(5)
    assert reported == [
        ('download', 10, 100), ('download', 70, 100), ('load', 0.25, 1), ('load', 0.75, 1)
    ]

def test_the_reports_are_spaced_out_within_a_stage(reported):
    with FakeLlamaServer(loading = LOADING) as server: LlamaServer(server.url).wait_ready(10)
    assert reported == [('download', 10, 100), ('load', 0.25, 1)]

@pytest.mark.parametrize('kwargs', (
    {'loading' : [], 'tells_progress' : False}, {'loading' : [download(), {'event' : 'other', 'data' : {'progress' : {'a' : 1}}}]}
), ids = ('an older server', 'unknown events'))
def test_a_start_without_known_progress(reported, kwargs):
    with FakeLlamaServer(** kwargs) as server: LlamaServer(server.url).wait_ready(10)
    assert not reported

def test_nothing_is_asked_when_nobody_listens():
    with FakeLlamaServer(loading = LOADING) as server:
        assert LlamaServer(server.url)._follow_progress() is False

""" Embeddings """

@pytest.fixture
def embedder():
    with FakeLlamaServer(n_ctx = 6) as server:
        runtime = build_runtime('llama_cpp', server.url, encode_only = True)
        runtime.set_tokens(pad_token = 0)
        yield runtime, server

def test_embeddings_are_ordered_and_unpadded(embedder):
    runtime, server = embedder
    out = runtime(np.array([[7, 2, 0, 0], [8, 2, 3, 4]]))
    assert server.bodies[0]['input'] == [[7, 2], [8, 2, 3, 4]]
    assert out.dtype == np.float32 and out.tolist() == [[2., 7.], [4., 8.]]

def test_a_text_too_long_to_embed(embedder):
    with pytest.raises(ContextLengthError): embedder[0]([[1] * 7])

def test_stop_watcher_needs_a_tokenizer():
    with pytest.raises(ValueError): StopWatcher('a', None, 1)

def test_a_ctrl_c_never_reaches_the_server(monkeypatch):
    from runtimes.llama_cpp import server

    monkeypatch.setattr(server.os, 'name', 'posix')
    options = server._detached()
    monkeypatch.undo()
    assert options == {'start_new_session' : True}

    monkeypatch.setattr(server.subprocess, 'CREATE_NEW_PROCESS_GROUP', 512, raising = False)
    monkeypatch.setattr(server.os, 'name', 'nt')
    options = server._detached()
    monkeypatch.undo()
    assert options == {'creationflags' : 512}
