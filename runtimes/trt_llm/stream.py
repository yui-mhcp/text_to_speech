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

from .profiling import summarize_perf_metrics

class APIInferenceStream:
    """
        Stream-like wrapper around the results of a batch of `generate_async` : its iteration yields the **cumulated**
        `(batch, num_sequences, tokens)` ids at each generation step, `abort()` cancels the requests, and `tokens` holds
        the last ids.

        Arguments :
            - results   : the streaming results of the LLM API
            - stop_watcher  : the `StopWatcher` aborting each request on its own
            - on_finish : `callable(results)`, called once when every request has ended (not when the stream is
                          aborted, nor when its consumer stops early)
            - on_error  : `callable(error)`, called with the error of a request before it is raised : it may raise
                          another one in its place
    """
    def __init__(self, results, *, stop_watcher = None, on_finish = None, on_error = None):
        self.results    = results
        self.stop_watcher   = stop_watcher
        self.on_finish  = on_finish
        self.on_error   = on_error

        self._aborted   = False
        self._outputs   = None

    @property
    def tokens(self):
        return self._outputs

    @property
    def perf_metrics(self):
        """ The metrics of the batch, complete once the stream has been consumed (see `summarize_perf_metrics`) """
        return summarize_perf_metrics(self.results)

    @property
    def finish_reasons(self):
        """ Why each request of the batch ended (`[[reason per sequence]]` : `length`, `stop`, `cancelled`, ...),
            meaningful once the stream has been consumed (`None` entries while unknown) """
        reasons = []
        for result in self.results:
            reason = [getattr(seq, 'finish_reason', None) for seq in (getattr(result, 'outputs', None) or [])]
            reasons.append([str(r) if r is not None else None for r in reason])
        return reasons

    @property
    def request_id(self):
        """ The ids of the enqueued requests (available before the first step is consumed) """
        return [result.request_id for result in self.results]

    def __iter__(self):
        outputs = [[[]] for _ in self.results]
        # round-robin : each `next` blocks on its own request, the slowest one gives the rate
        pending = list(range(len(self.results)))
        while pending:
            progressed = False
            for i in tuple(pending):
                try:
                    item = next(self.results[i])
                except StopIteration:
                    pending.remove(i)
                    continue
                except Exception as e:
                    if self.on_error is not None: self.on_error(e)
                    raise

                progressed  = True
                outputs[i]  = [list(seq.token_ids) for seq in item.outputs]

                if self.stop_watcher is not None and self.stop_watcher.should_stop(i, outputs[i][0]):
                    self.results[i].abort()
                    pending.remove(i)

            # every pending request has just ended : the last state has already been yielded
            if not progressed: break

            # the entries are re-assigned (never mutated) : a shallow copy keeps a yielded item valid
            self._outputs = list(outputs)
            yield self._outputs

            if self.is_aborted(): break

        if self.on_finish is not None and not self.is_aborted():
            on_finish, self.on_finish = self.on_finish, None
            on_finish(self.results)

    def consume(self):
        """ Drains the stream and returns the final (cumulated) ids """
        for _ in self: pass
        return self._outputs

    def abort(self):
        if self._aborted: return
        self._aborted = True

        for result in self.results:
            if not result.finished: result.abort()

    def is_aborted(self):
        return self._aborted
