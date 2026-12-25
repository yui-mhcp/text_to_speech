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

"""
    Runs a command (`python supervisor.py <command> ...`) that never outlives its owner : the command is
    stopped when the parent process exits, whatever the way (a crash, `os._exit`, a kill), which is seen by its `stdin`
    pipe being closed, or by the change of parent (a fork of the parent may hold the pipe open).

    A standalone script, run by path in its own process : only the standard library, no relative import.
"""

import os
import sys
import signal
import threading
import subprocess

STOP_TIMEOUT    = 10.
POLL_INTERVAL   = 1.

def main(command):
    parent  = os.getppid()
    process = subprocess.Popen(command, stdin = subprocess.DEVNULL)

    def watch_stdin():
        while sys.stdin.buffer.read(1): pass
        orphan.set()

    orphan = threading.Event()
    signal.signal(signal.SIGTERM, lambda * _: orphan.set())
    threading.Thread(target = watch_stdin, daemon = True).start()

    while process.poll() is None:
        if orphan.wait(POLL_INTERVAL) or (os.name == 'posix' and os.getppid() != parent):
            process.terminate()
            try:
                process.wait(STOP_TIMEOUT)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    return process.returncode

if __name__ == '__main__':
    code = main(sys.argv[1 :])
    # `os._exit` : the thread blocked on `stdin` would delay a regular exit. A signal gives a negative code
    os._exit(code if code >= 0 else 128 - code)
