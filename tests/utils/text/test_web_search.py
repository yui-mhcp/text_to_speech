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

""" The processing of the urls of a web search. Never the network : `fetch_content` is replaced. """

import time

import pytest

from utils.text.web import search_engine
from utils.text.web.search_engine import process_urls

URLS = ['https://example.com/{}'.format(i) for i in range(3)]


@pytest.fixture
def fetched(monkeypatch):
    """ The fetched urls : the last one never answers in time """
    fetched = []

    def fetch_content(url, buffer = None, idx = None, ** _):
        fetched.append(url)
        if url == URLS[-1]: time.sleep(2.)
        buffer.put_nowait((idx, url, {'content' : url, 'content_type' : 'text/html'}))

    monkeypatch.setattr(search_engine, 'fetch_content', fetch_content)
    monkeypatch.setattr(
        search_engine, 'parse_response', lambda response, ** _: [{'text' : response['content']}]
    )
    return fetched


@pytest.mark.timeout(30)
def test_the_timeout_keeps_the_urls_already_parsed(fetched):
    start   = time.time()
    results = process_urls(URLS, timeout = 0.3)
    assert time.time() - start < 1.5
    assert URLS[0] in str(results) and URLS[1] in str(results) and URLS[2] not in str(results)


@pytest.mark.timeout(30)
def test_the_parsed_urls_are_saved(fetched, monkeypatch, tmp_path):
    monkeypatch.setattr(search_engine, '_cache_dir', str(tmp_path))

    first = process_urls(URLS[:2], save = True)
    assert sorted(fetched) == URLS[:2]
    assert process_urls(URLS[:2], save = True) == first
    assert len(fetched) == 2, 'the saved urls are not fetched again'
