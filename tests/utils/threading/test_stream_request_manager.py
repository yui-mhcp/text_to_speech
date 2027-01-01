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

""" Tests for `utils.threading.stream_request_manager` (`ChildRequestManager`, `ParentRequestManager`).

The child side of a streamed request (the LLM sub-process) : the end of a request is always sent
to the parent, whether the request completed (`finalize`) or failed in the child (`pop`, called by
`RequestController.abort` after an exception) — the parent's consumer would wait forever otherwise.
A request the parent aborted itself gets nothing more (its buffer is gone). An event of a request (`notify`) is
an item of its own type, out of its outputs.

The parent side (`ParentRequestManager`) skips the late 'finished' status of a request whose consumer already stopped
at `END_OF_REQUEST`, and still flags the other messages of an unknown request.
"""

import asyncio
import inspect

from threading import Event, Thread

import pytest

from utils.threading.stream_request_manager import ChildRequestManager, RequestManager


class _Pipe:
    def __init__(self):
        self.sent = []

    def send(self, message):
        self.sent.append(message)

def _manager(* request_ids):
    """ A child manager over a fake pipe (no message-handling thread), with initialized requests """
    manager = ChildRequestManager(_Pipe())
    RequestManager.build(manager)     # the locks only : `ChildRequestManager.build` reads the pipe
    manager.built = True
    for request_id in request_ids: manager._requests[request_id] = Event()
    return manager

def _ends(manager, request_id):
    return [
        message for message in manager.pipe.sent if message['id'] == request_id and (
            message['content'] is inspect._empty or message['content'] == 'finished'
        )
    ]


def test_finalize_ends_the_request_once():
    manager = _manager(1)
    manager(('1', 'partial'), request_id = 1)
    manager.finalize(1)

    assert [m['type'] for m in _ends(manager, 1)] == ['output', 'status']
    assert 1 not in manager._requests

def test_a_failed_request_is_ended_for_the_parent():
    manager = _manager(1)
    assert manager.pop(1) is True

    assert [m['type'] for m in _ends(manager, 1)] == ['output', 'status']
    assert 1 not in manager._requests

def test_a_request_stopped_by_the_parent_gets_nothing_more():
    manager = _manager(1)
    manager._stopped.add(1)
    assert manager.pop(1) is False

    assert manager.pipe.sent == []

def test_an_event_is_an_item_of_its_own_type():
    manager = _manager(1)
    assert manager.notify({'action' : 'reading', 'done' : 1}, request_id = 1) is True
    assert manager.pipe.sent == [{'id' : 1, 'type' : 'event', 'content' : {'action' : 'reading', 'done' : 1}}]

    manager._stopped.add(1)
    assert manager.notify({'action' : 'reading'}, request_id = 1) is False
    assert len(manager.pipe.sent) == 1


def _parent(* request_ids):
    """ A parent manager over a fake pipe (no message-handling thread), with initialized requests """
    from utils.threading.stream_request_manager import ParentRequestManager

    manager = ParentRequestManager.__new__(ParentRequestManager)
    RequestManager.__init__(manager, _Pipe())
    RequestManager.build(manager)
    manager._stopped, manager._aborted, manager._requests, manager._request_idx = False, set(), {}, 0
    for request_id in request_ids: manager.init_request(request_id)
    return manager

def test_the_late_finished_status_of_an_ended_request_is_skipped(caplog):
    # the consumer stops at `END_OF_REQUEST` (the entry is dropped) before the status is put
    manager = _parent(1)
    manager.put(1, {'id' : 1, 'type' : 'output', 'content' : inspect._empty})
    manager.get(1)
    assert not manager.is_active(1)

    with caplog.at_level('ERROR'):
        manager.put(1, {'id' : 1, 'type' : 'status', 'content' : 'finished'})
    assert caplog.records == []

def test_an_unknown_request_output_is_an_error(caplog):
    manager = _parent()
    with caplog.at_level('ERROR'):
        manager.put(7, {'id' : 7, 'type' : 'output', 'content' : 'x'})
    assert len(caplog.records) == 1

def test_a_request_of_a_dead_process_is_aborted():
    """ Its pipe is broken : there is nothing left to abort """
    def broken(message): raise BrokenPipeError()

    manager = _parent(1)
    manager.pipe.send = broken
    manager.abort_request(1)
    assert not manager.is_active(1)

def test_the_consumer_of_an_aborted_request_is_woken_up():
    manager, items = _parent(1), []
    consumer = Thread(target = lambda: items.append(manager.get(1)), daemon = True)
    consumer.start()
    manager.abort_request(1)
    consumer.join(5)
    assert not consumer.is_alive() and items[0]['content'] == 'finished'

    # its pending items are dropped, whenever it reads again
    manager = _parent(2)
    manager.put(2, {'id' : 2, 'type' : 'output', 'content' : 'text'})
    manager.abort_request(2)
    assert manager.get_nowait(2)['content'] == 'finished' and manager.get(2)['content'] == 'finished'
    with pytest.raises(KeyError): manager.get_nowait(3)

def test_the_async_consumer_of_an_aborted_request_is_woken_up():
    async def main():
        manager = _parent()
        manager.init_request(1, loop = asyncio.get_running_loop())
        consumer = asyncio.ensure_future(manager.aget(1))
        await asyncio.sleep(0)
        manager.abort_request(1)
        return (await asyncio.wait_for(consumer, 5))['content'], (await manager.aget(1))['content']

    assert asyncio.run(main()) == ('finished', 'finished')
