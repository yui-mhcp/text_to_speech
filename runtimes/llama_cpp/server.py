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
import sys
import json
import time
import shutil
import socket
import logging
import secrets
import threading
import subprocess
import collections
import http.client

from urllib.parse import urlsplit

from loggers import timer
from ..runtime import DOWNLOAD, LOAD, Runtime, EngineFailure, ContextLengthError

logger = logging.getLogger(__name__)

# the variable giving the path of the `llama-server` binary (else looked for in the `PATH`)
SERVER_VARIABLE     = 'LLAMA_SERVER'
# the variable `llama-server` itself reads its API key from
API_KEY_VARIABLE    = 'LLAMA_API_KEY'

# the events of the server while it downloads then loads its model (the recent versions only)
PROGRESS_PATH       = '/models/sse'
# at most one report per interval (in seconds) : the server sends an event per MB
PROGRESS_INTERVAL   = 0.5

_supervisor = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'supervisor.py')

class LlamaServer:
    """
        The client of a `llama-server` (the HTTP server of llama.cpp), and its process when it is started here
        (`LlamaServer.start`). It only needs the standard library.

        A started server belongs to this process : it listens on a free local port with a random API key, and its
        supervisor (`supervisor.py`) stops it as soon as this process exits, whatever the way.
        A server reached by its URL (`LlamaServer(url)`) is never stopped.
    """
    def __init__(self, url, *, api_key = None, process = None, timeout = None):
        parts = urlsplit(url)
        if parts.scheme not in ('http', 'https') or not parts.hostname:
            raise ValueError('Invalid `llama-server` URL : {}'.format(url))

        self.url    = url.rstrip('/')
        self.timeout    = timeout
        self.process    = process
        # the last lines of the server : what explains a failed start
        self.logs   = collections.deque(maxlen = 60)

        self._host  = parts.hostname
        self._port  = parts.port
        self._path  = parts.path.rstrip('/')
        self._secure    = parts.scheme == 'https'
        self._api_key   = api_key
        self._props     = None

        if process is not None:
            threading.Thread(target = self._read_logs, name = 'llama-server logs', daemon = True).start()

    @property
    def is_owned(self):
        """ Whether the server has been started by this process """
        return self.process is not None

    @property
    def props(self):
        """ The properties of the server (`GET /props`) : its context, slots, modalities, media marker... """
        if self._props is None: self._props = self.request('GET', '/props')
        return self._props

    def __repr__(self):
        return '<LlamaServer url={} owned={}>'.format(self.url, self.is_owned)

    def _read_logs(self):
        for line in self.process.stdout:
            line = line.decode('utf-8', errors = 'replace').rstrip()
            if not line: continue
            self.logs.append(line)
            logger.debug('[llama-server] {}'.format(line))

    def exit_reason(self, timeout = 0.):
        """
            Why the server started here is dead, `None` while it is up (or when it is not ours : it may come back).
            `timeout` : how long to wait for its exit, the connection being lost before the process is gone
        """
        if self.process is None: return None
        try:
            code = self.process.wait(timeout) if timeout else self.process.poll()
        except subprocess.TimeoutExpired:
            return None
        if code is None: return None
        return 'its process exited (code {})'.format(code)

    def open(self, method, path, body = None):
        """ Sends a request, and returns its `LlamaResponse` without waiting for the answer """
        cls  = http.client.HTTPSConnection if self._secure else http.client.HTTPConnection
        conn = cls(self._host, self._port, timeout = self.timeout)

        headers = {'Connection' : 'close'}
        if self._api_key:       headers['Authorization'] = 'Bearer {}'.format(self._api_key)
        if body is not None:
            body = json.dumps(body).encode('utf-8')
            headers['Content-Type'] = 'application/json'

        try:
            conn.request(method, self._path + path, body = body, headers = headers)
        except OSError as e:
            conn.close()
            self.raise_failure(e)
        return LlamaResponse(self, conn)

    def request(self, method, path, body = None):
        """ The (json) answer of a request """
        response = self.open(method, path, body)
        try:
            return response.json()
        finally:
            response.close()

    def raise_failure(self, error):
        """ Raises an `EngineFailure` if the server is dead, a `ConnectionError` otherwise (it cannot be reached) """
        reason = self.exit_reason(timeout = 2.)
        if reason is not None:
            raise EngineFailure('`llama-server` is dead : {}'.format(reason)) from error
        raise ConnectionError('`llama-server` cannot be reached at {} : {}'.format(self.url, error)) from error

    def wait_ready(self, timeout = None):
        """ Waits for the model to be loaded (a server answers `503` meanwhile), its progress told to `Runtime.on_progress` """
        deadline = time.monotonic() + timeout if timeout else None
        progress = None
        try:
            while True:
                reason = self.exit_reason()
                if reason is not None:
                    time.sleep(0.1) # its last lines are being read
                    raise RuntimeError('`llama-server` failed to start : {}\n  {}'.format(reason, '\n  '.join(self.logs)))

                error = None
                try:
                    self.request('GET', '/health')
                    return self
                except EngineFailure:
                    continue
                except LlamaServerError as e:
                    if e.status != 503: raise
                    error = e
                    # it answers, but its model is not ready
                    if progress is None: progress = self._follow_progress()
                except ConnectionError as e:
                    if not self.is_owned: raise
                    error = e

                if deadline is not None and time.monotonic() > deadline:
                    self.stop()
                    raise TimeoutError('`llama-server` is not ready after {} s : {}'.format(timeout, error))
                time.sleep(0.2)
        finally:
            if progress: progress.abort()

    def _follow_progress(self):
        """ Reports the progress of the server from another thread, until the `LlamaResponse` returned is aborted
            (`False` when there is nothing to follow : the progress is only shown, it never fails a start) """
        if Runtime.on_progress is None: return False
        try:
            response = self.open('GET', PROGRESS_PATH)
        except (EngineFailure, ConnectionError):
            return False
        threading.Thread(
            target = _report_events, args = (response, Runtime.on_progress), name = 'llama-server progress', daemon = True
        ).start()
        return response

    def stop(self, timeout = 15.):
        """ Stops the server if it has been started here """
        process, self.process = self.process, None
        if process is None or process.poll() is not None: return

        # the supervisor stops the server when its `stdin` is closed
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    @classmethod
    @timer(name = 'llama-server start')
    def start(cls, args, *, binary = None, startup_timeout = None, timeout = None):
        """
            Starts a `llama-server` with the command line `args`, and waits for its model to be loaded (downloaded
            first if needed, hence no `startup_timeout` by default)
        """
        binary  = find_server(binary)
        port    = _free_port()
        api_key = secrets.token_urlsafe(24)
        command = [binary, * map(str, args), '--host', '127.0.0.1', '--port', str(port)]

        logger.info('Starting `{}` (the first start of a Hugging Face model downloads it)'.format(' '.join(command)))
        process = subprocess.Popen(
            [sys.executable, _supervisor, * command],
            stdin   = subprocess.PIPE,
            stdout  = subprocess.PIPE,
            stderr  = subprocess.STDOUT,
            # through the environment : a command line is readable by the other users of the machine
            env     = {** os.environ, API_KEY_VARIABLE : api_key},
            # a Ctrl+C in the terminal is for this process, which stops the server by itself
            ** _detached()
        )
        server  = cls('http://127.0.0.1:{}'.format(port), api_key = api_key, process = process, timeout = timeout)
        try:
            return server.wait_ready(startup_timeout)
        except BaseException:
            server.stop()
            raise

class LlamaServerError(RuntimeError):
    """ A request refused by the server (`status` : the HTTP code, `kind` : the type of error it gives) """
    def __init__(self, message, *, status = None, kind = None):
        super().__init__(message)
        self.status = status
        self.kind   = kind

class LlamaResponse:
    """ The answer to a request, read as a whole (`json`) or event by event (`events`), and aborted from any thread """
    def __init__(self, server, conn):
        self.server = server
        self.aborted    = False

        self._conn  = conn
        # the response takes the socket over from its connection : `abort` needs it
        self._sock  = conn.sock
        self._response  = None

    def _open(self):
        if self._response is None:
            self._response = self._conn.getresponse()
            if self._response.status != 200:
                raise _build_error(self._response.read(), self._response.status)
        return self._response

    def json(self):
        try:
            return json.loads(self._open().read())
        except (OSError, http.client.HTTPException) as e:
            self.server.raise_failure(e)

    def events(self):
        """ Yields the (json) server-sent events. The iteration simply ends when the request is aborted """
        try:
            for line in self._open():
                if not line.startswith(b'data:'): continue

                event = json.loads(line[5 :])
                if 'error' in event: raise _build_error(event)
                yield event
        # `ValueError` / `AttributeError` : the file of the socket closed by `abort` while it is read
        except (OSError, http.client.HTTPException, ValueError, AttributeError) as e:
            if self.aborted: return
            if isinstance(e, (OSError, http.client.HTTPException)): self.server.raise_failure(e)
            raise
        finally:
            self.close()

    def abort(self):
        """ Closes the connection, on which the server stops the generation """
        if self.aborted: return
        self.aborted = True
        try:
            # `shutdown` (not only `close`) : it wakes up the thread blocked on the socket
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def close(self):
        if self._response is not None: self._response.close()
        self._conn.close()

def find_server(binary = None):
    """ The path of the `llama-server` binary : `binary`, else `$LLAMA_SERVER`, else the one of the `PATH` """
    name = binary or os.environ.get(SERVER_VARIABLE, None) or 'llama-server'
    path = shutil.which(os.path.expanduser(name))
    if path is None:
        raise FileNotFoundError(
            '`{}` not found : install llama.cpp (https://github.com/ggml-org/llama.cpp/releases), then add '
            '`llama-server` to the `PATH` or set `{}` to its path. The `path` of the model may also be the URL of '
            'a running server'.format(name, SERVER_VARIABLE)
        )
    return path

def is_url(path):
    return isinstance(path, str) and path.startswith(('http://', 'https://'))

def model_args(path, mmproj = None):
    """
        The arguments giving the model to `llama-server` : a local `.gguf` file, or a Hugging Face repo
        (`user/model[:quantization]`, downloaded in its cache with its vision projector, if any).
        `mmproj` : the file of the vision projector (a local model), `False` to not load it
    """
    path = os.path.expanduser(str(path))
    args = ['-m', path] if path.endswith('.gguf') or os.path.isfile(path) else ['-hf', path]
    if mmproj:              args += ['--mmproj', os.path.expanduser(str(mmproj))]
    elif mmproj is False:   args += ['--no-mmproj']
    return args

def connect(path, args, *, api_key = None, server_path = None, startup_timeout = None, timeout = None):
    """ The `LlamaServer` of `path` : the one running at this URL, else a new one started with `args` """
    if is_url(path):
        api_key = api_key or os.environ.get(API_KEY_VARIABLE, None)
        return LlamaServer(path, api_key = api_key, timeout = timeout).wait_ready(startup_timeout)
    return LlamaServer.start(args, binary = server_path, startup_timeout = startup_timeout, timeout = timeout)

def _report_events(response, on_progress):
    """ Tells `on_progress` the events of `PROGRESS_PATH`, at most one per `PROGRESS_INTERVAL` within a stage """
    stage, reported = None, 0.
    try:
        for event in response.events():
            progress = _progress_of(event)
            if progress is None: continue

            now = time.monotonic()
            if progress[0] == stage and now - reported < PROGRESS_INTERVAL: continue
            stage, reported = progress[0], now
            on_progress(* progress)
    except Exception as e:
        # an older server does not know this path
        logger.debug('No progress from `llama-server` : {}'.format(e))

def _progress_of(event):
    """ The `(stage, done, total)` of an event of the server (the files downloaded, else the parts of the model loaded),
        `None` when it tells none """
    progress = (event.get('data', None) or {}).get('progress', None)
    if not progress: return None

    if event.get('event', None) == 'download_progress':
        files = progress.values()
        total = sum(file['total'] for file in files)
        return (DOWNLOAD, sum(file['done'] for file in files), total) if total else None

    stages = progress['stages']
    return LOAD, (stages.index(progress['current']) + progress['value']) / len(stages), 1

def _build_error(data, status = None):
    """ The exception of an error answer (`{'error' : {...}}`) """
    if isinstance(data, bytes):
        try:
            data = json.loads(data)
        except ValueError:
            data = {'error' : {'message' : data.decode('utf-8', errors = 'replace')[:500]}}

    error = data.get('error', data) if isinstance(data, dict) else {'message' : str(data)}
    if not isinstance(error, dict): error = {'message' : str(error)}

    message, kind = error.get('message', 'unknown error'), error.get('type', None)
    if kind == 'exceed_context_size_error':
        return ContextLengthError(
            message, n_tokens = error.get('n_prompt_tokens', None), max_length = error.get('n_ctx', None)
        )
    return LlamaServerError(
        '`llama-server` refused the request : {}'.format(message), status = status or error.get('code', None), kind = kind
    )

def _detached():
    """ The `Popen` arguments keeping the Ctrl+C of the terminal away from a process (Windows ignores the sessions) """
    if os.name == 'nt': return {'creationflags' : subprocess.CREATE_NEW_PROCESS_GROUP}
    return {'start_new_session' : True}

def _free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]
