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

import threading

from collections import OrderedDict

class SizedLRUCache:
    """
        Thread-safe least-recently-used cache bounded by the cumulated **size** of its values
        (e.g. their number of bytes) rather than by their count.

        Arguments :
            - max_size  : the size budget (`0` / `None` disables the cache : nothing is stored)
            - sizeof    : `callable(value) -> int`, the size of a value (default : 1 per entry,
                          i.e. a count-bounded LRU)

        A value larger than the whole budget is returned by `get_or_compute` but never stored :
        keeping it would evict everything else for an entry that is likely not reused.

        `get_or_compute` runs `compute` **outside** the lock : two threads missing the same key
        at the same time both compute it (the second result is kept), which is cheaper than
        serializing every miss behind a single lock.
    """
    def __init__(self, max_size, *, sizeof = None):
        self.max_size   = max_size or 0
        self.sizeof     = sizeof or (lambda value: 1)

        self._lock      = threading.Lock()
        self._entries   = OrderedDict()     # key -> (value, size)
        self._size      = 0

        self.hits   = 0
        self.misses = 0

    @property
    def size(self):
        return self._size

    def __len__(self):
        return len(self._entries)

    def __contains__(self, key):
        return key in self._entries

    def get(self, key, default = None):
        with self._lock:
            entry = self._entries.get(key, None)
            if entry is None:
                self.misses += 1
                return default

            self.hits += 1
            self._entries.move_to_end(key)
            return entry[0]

    def put(self, key, value):
        """ Stores `value` (evicting the least recently used entries if needed), returns it """
        size = self.sizeof(value)
        if not self.max_size or size > self.max_size: return value

        with self._lock:
            previous = self._entries.pop(key, None)
            if previous is not None: self._size -= previous[1]

            self._entries[key] = (value, size)
            self._size += size
            while self._size > self.max_size:
                _, (_, evicted) = self._entries.popitem(last = False)
                self._size -= evicted
        return value

    def get_or_compute(self, key, compute):
        """ Returns the cached value of `key`, else `compute()` (stored for the next calls) """
        value = self.get(key, _MISSING)
        if value is not _MISSING: return value
        return self.put(key, compute())

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._size = 0

_MISSING = object()
