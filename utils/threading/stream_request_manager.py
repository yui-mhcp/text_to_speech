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

import queue
import asyncio
import inspect
import logging

from threading import Lock, Event
from multiprocessing import Pipe

from .process import run_in_thread

logger = logging.getLogger(__name__)

def _finish_buffer(request, request_id):
    """ End the buffer of `request` : its pending items are dropped, its consumer (waiting or not) reads its end """
    def finish():
        try:
            while True: buffer.get_nowait()
        except (queue.Empty, asyncio.QueueEmpty):
            pass
        buffer.put_nowait({'id' : request_id, 'type' : 'status', 'content' : 'finished'})

    buffer = request['buffer']
    if 'loop' in request:   request['loop'].call_soon_threadsafe(finish)
    else:                   finish()

def _is_finished(item):
    """ Whether `item` is the 'finished' status, the last message of a request """
    return item.get('type') == 'status' and item.get('content') == 'finished'

def StreamRequestManager():
    """
        This function returns a parent and a child streaming manager, to control streaming generation between processes.
        
        In the normal use case, it can simply act like a `Queue` by forwarding results from the child to the parent process, while handling multiple streams in parallel, and correctly mapping each result (from child process) to the expected stream (in the parent process).
        
        In a more complex usage, the parent process can send messages to the child process, and vice-versa, to control the stream (e.g., stop / finalize it).

        The items of a request are `{id, type, content}` : `output` (a step of the generation, then `END_OF_REQUEST`), `status` (`finished`), and `event` (what the request is doing, out of its outputs : `ChildRequestManager.notify`).
    """
    parent_pipe, child_pipe = Pipe()
    return ParentRequestManager(parent_pipe), ChildRequestManager(child_pipe)

class RequestManager:
    def __init__(self, pipe):
        self.pipe   = pipe
        
        self.built  = False
        self.mutex  = None
        self.mutex_pipe = None
    
    def build(self):
        if self.built: return
        
        self.built = True
        
        self.mutex  = Lock()
        self.mutex_pipe = Lock()
    
    def send(self, message):
        """ Send `message` in the pipe (expected a `dict` with "id", "type" and "content" entries) """
        with self.mutex_pipe:
            self.pipe.send(message)

    def send_action(self, request_id, action):
        self.send({'id' : request_id, 'type' : 'action', 'content' : action})

    def send_result(self, request_id, output):
        self.send({'id' : request_id, 'type' : 'output', 'content' : output})

    def send_status(self, request_id, status):
        self.send({'id' : request_id, 'type' : 'status', 'content' : status})


class ParentRequestManager(RequestManager):
    """
        This class handles stream results comming from the child process, and maps them to the correct buffer. 
    """
    def __init__(self, pipe):
        super().__init__(pipe)

        self._stopped   = False
        self._aborted   = set()
        self._requests  = {}
        self._request_idx   = 0

        self.build()
        self.start_messages_handler()

    def stop(self):
        self._stopped = True

    def abort_request(self, request_id):
        # the entry is dropped right away (late items are skipped in `put`) : for its consumer, the request is
        # finished (see `_get_request`), a consumer waiting for its next item being woken up
        self._aborted.add(request_id)
        request = self._requests.pop(request_id, None)
        if request is not None: _finish_buffer(request, request_id)
        try:
            self.send_action(request_id, 'stop')
        except OSError:
            # the child process is over, and its requests with it
            logger.info('Request {} was already over'.format(request_id))
    
    def finalize_request(self, request_id):
        self.send_action(request_id, 'finalize')

    def is_active(self, request_id):
        return request_id in self._requests
    
    def put(self, request_id, item):
        """ Put `item` to the buffer of request `request_id` """
        request = self._requests.get(request_id, None)
        if request is None:
            if request_id in self._aborted or _is_finished(item):
                # late items : from an aborted request (already in the pipe when the abort was
                # sent), or the 'finished' status that follows `END_OF_REQUEST` when the consumer
                # stopped at the latter (the entry is dropped by `handle_item`) before the
                # messages handler put the status
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug('Skip late message for ended request {}'.format(request_id))
            else:
                logger.error('Request {} is not running, but got message {}.'.format(
                    request_id, item
                ))
            return
        elif logger.isEnabledFor(logging.DEBUG):
            logger.debug('Put item to buffer {}'.format(request_id))
        
        if 'loop' in request:
            asyncio.run_coroutine_threadsafe(request['buffer'].put(item), request['loop'])
        else:
            request['buffer'].put(item)

    def init_request(self, request_id = None, *, loop = None):
        """
            Init a new streaming buffer with the given id
            If `loop` is provided, it will use `asyncio`.
            
            Example:
            - Example without `asyncio`:
            ```python
            request_id = stream_manager.init_request()
            item = stream_manager.get(request_id) # block current thread until an item is available
            while stream_manager.is_active(request_id):
                # do some computation on each item
                item = stream_manager.get(request_id) # block current thread until an item is available
            ```
            
            - Example with `asncio`:
            ```python
            request_id = stream_manager.init_request(loop = asyncio.get_event_loop())
            item = await stream_manager.aget(request_id) # wait until an item is available
            while stream_manager.is_active(request_id):
                # do some computation on each item
                item = await stream_manager.aget(request_id) # wait until an item is available
            ```
            
            Note: the `is_running` returns `False` only after consuming the final item.
            Another way to check the end of stream is to check :
                `if item['status'] == 'status' and item['content'] == 'finished': break`

        """
        if request_id is None:
            with self.mutex:
                request_id = self._request_idx
                self._request_idx += 1
        
        if request_id in self._requests:
            raise RuntimeError('Request {} is already running'.format(request_id))

        self._aborted.discard(request_id)
        if loop is None:
            self._requests[request_id] = {'buffer' : queue.Queue()}
        else:
            self._requests[request_id] = {'buffer' : asyncio.Queue(), 'loop' : loop}
        
        self.send_action(request_id, 'init')

        return request_id
    
    def handle_item(self, request_id, item):
        # `END_OF_REQUEST` (`inspect._empty`) and the 'finished' status both mark the end of
        # the request : consumers may stop reading at either one, so the entry is dropped on
        # the first of the two that gets consumed
        if _is_finished(item) or (item['type'] == 'output' and item['content'] is inspect._empty):
            self._requests.pop(request_id, None)

        return item

    def _get_request(self, request_id):
        """ The entry of the request `request_id` : finished if it was aborted, a `KeyError` if it is unknown """
        request = self._requests.get(request_id, None)
        if request is not None: return request
        if request_id not in self._aborted: raise KeyError(request_id)

        request = {'buffer' : queue.Queue()}
        _finish_buffer(request, request_id)
        return request

    def get(self, request_id, ** kwargs):
        request = self._get_request(request_id)
        
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug('Start waiting on buffer {}'.format(request_id))

        if 'loop' in request:
            item = asyncio.run_coroutine_threadsafe(
                request['buffer'].get(), request['loop']
            ).result(** kwargs)
        else:
            item = request['buffer'].get(** kwargs)

        return self.handle_item(request_id, item)
    
    def get_nowait(self, request_id):
        try:
            return self.handle_item(request_id, self._get_request(request_id)['buffer'].get_nowait())
        except (queue.Empty, asyncio.QueueEmpty):
            raise queue.Empty
    
    async def aget(self, request_id):
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug('Start waiting from buffer {}'.format(request_id))

        request = self._get_request(request_id)
        item = await request['buffer'].get() if 'loop' in request else request['buffer'].get_nowait()
        
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug('Get item from buffer {}'.format(request_id))

        return self.handle_item(request_id, item)
    
    @run_in_thread(daemon = True)
    def start_messages_handler(self):
        try:
            while not self._stopped:
                msg = self.pipe.recv()
                self.put(msg['id'], msg)
        except (EOFError, OSError):
            # the child process is over (Windows, and a process killed, reset the pipe)
            pass
    
class ChildRequestManager(RequestManager):
    def __init__(self, pipe):
        super().__init__(pipe)
        
        self._stopped   = set()
        self._requests  = {}
    
    def build(self):
        if self.built: return

        super().build()
        
        self.check_for_message()
    
    def __call__(self, item, request_id = None):
        """ Send a stream event from the child to the parent process """
        if isinstance(item, tuple) and len(item) == 2:
            item = {'id' : item[0], 'type' : 'output', 'content' : item[1]}
        elif not isinstance(item, dict) or request_id is not None:
            item = {'id' : request_id, 'type' : 'output', 'content' : item}

        if self.is_stopped(item['id']):
            # aborted request : the parent dropped its buffer, so late items (e.g., the
            # trailing `END_OF_STREAM`) are not forwarded
            return False
        elif item['id'] not in self._requests:
            logger.error('The request {} seems to not have been initialized ! Make sure to send a status "init" message (in the parent process) before starting it.'.format(item['id']))

        self.send(item)

        return self.is_active(item['id'])

    def notify(self, event, request_id = None):
        """ Send an `event` of the request to the parent process (an item of type 'event', out of its outputs) :
            `False` when the request is stopped (the event is dropped) """
        if self.is_stopped(request_id): return False
        self.send({'id' : request_id, 'type' : 'event', 'content' : event})
        return True

    def is_active(self, request_id):
        return not self.is_stopped(request_id)

    def is_stopped(self, request_id):
        with self.mutex:
            return request_id in self._stopped

    # `RequestController` (models.nlu.request_controller) polls `is_aborted` between the pipeline
    # steps (cf its docstring) : without this alias, a 'stop' action received during a long
    # pre-generation phase (prompt preparation, image encoding) would only be observed at
    # the first streaming step
    is_aborted = is_stopped
    
    def is_finalized(self, request_id):
        """ Returns whether the 'finalize' action has been received for this (still active) request """
        with self.mutex:
            return (
                request_id in self._requests
                and self._requests[request_id].is_set()
                and request_id not in self._stopped
            )
    
    def finalize(self, request_id):
        self._send_end(request_id)
        self._pop(request_id)

    def wait_finalize(self, request_id):
        """ Wait until the request is stopped or finalized, and return `True` if the request was finalized, and `False` if it was stopped """
        self._requests[request_id].wait()
        return not self.is_stopped(request_id)
    
    def pop(self, request_id):
        """
            The request ended without completing (see `RequestController.abort`) : aborted by the
            parent, or failed in this process (e.g. an error of the runtime). In the latter case
            the parent is still waiting for it, and is told the request is over — otherwise its
            consumer would wait forever. Returns whether the request was not stopped by the parent
        """
        if not self.is_stopped(request_id): self._send_end(request_id)
        return self._pop(request_id)

    def _send_end(self, request_id):
        """ The end of the request : `END_OF_REQUEST` (`inspect._empty`), then the 'finished' status """
        self(inspect._empty, request_id = request_id)
        self({'id' : request_id, 'type' : 'status', 'content' : 'finished'})

    def _pop(self, request_id):
        with self.mutex:
            self._requests.pop(request_id)
            return request_id not in self._stopped
            
    @run_in_thread(daemon = True)
    def check_for_message(self):
        while True:
            msg = self.pipe.recv()
            if msg['type'] == 'action':
                with self.mutex:
                    if msg['content'] == 'init':
                        self._requests[msg['id']] = Event()
                        logger.info('Request {} initialized'.format(msg['id']))
                    elif msg['id'] not in self._requests:
                        logger.error('The request id {} has been finalized, and should not receive new messages, but got {}'.format(msg['id'], msg))
                    elif msg['content'] == 'stop':
                        self._stopped.add(msg['id'])
                        self._requests[msg['id']].set()
                        logger.info('Request {} is requested to stop'.format(msg['id']))
                    elif msg['content'] == 'finalize':
                        self._requests[msg['id']].set()
                        logger.info('Request {} is finalized'.format(msg['id']))