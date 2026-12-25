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

""" Pure-``pytest`` tests for :class:`utils.threading.SizedLRUCache`, the size-bounded LRU of the
preprocessed / decoded images. """

from threading import Thread

from utils.threading import SizedLRUCache


def test_get_or_compute_computes_once():
    cache, calls = SizedLRUCache(10), []
    compute = lambda: calls.append(1) or 'value'
    assert cache.get_or_compute('k', compute) == 'value'
    assert cache.get_or_compute('k', compute) == 'value'
    assert len(calls) == 1
    assert (cache.hits, cache.misses) == (1, 1)

def test_evicts_the_least_recently_used_by_size():
    cache = SizedLRUCache(10, sizeof = len)
    cache.put('a', 'xxxx')
    cache.put('b', 'xxxx')
    cache.get('a')                  # `b` is now the least recently used
    cache.put('c', 'xxxx')
    assert 'a' in cache and 'c' in cache and 'b' not in cache
    assert cache.size == 8

def test_replacing_a_key_updates_the_size():
    cache = SizedLRUCache(10, sizeof = len)
    cache.put('a', 'xxxx')
    cache.put('a', 'xx')
    assert (len(cache), cache.size) == (1, 2)

def test_a_value_larger_than_the_budget_is_returned_but_not_stored():
    cache = SizedLRUCache(10, sizeof = len)
    cache.put('a', 'xxxx')
    assert cache.get_or_compute('big', lambda: 'x' * 11) == 'x' * 11
    assert 'big' not in cache and 'a' in cache

def test_a_zero_budget_disables_the_cache():
    for budget in (0, None):
        cache = SizedLRUCache(budget)
        assert cache.get_or_compute('k', lambda: 1) == 1
        assert len(cache) == 0

def test_clear():
    cache = SizedLRUCache(10, sizeof = len)
    cache.put('a', 'xx')
    cache.clear()
    assert (len(cache), cache.size) == (0, 0)

def test_concurrent_puts_keep_the_size_consistent():
    cache = SizedLRUCache(50, sizeof = len)
    def worker(offset):
        for i in range(500): cache.get_or_compute((offset, i % 37), lambda: 'x' * (i % 7 + 1))
    threads = [Thread(target = worker, args = (k, )) for k in range(8)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert cache.size <= 50
    assert cache.size == sum(len(cache.get(key)) for key in list(cache._entries))
