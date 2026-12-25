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

""" The metrics of the completed requests, read from the results of the LLM API """
import time
import hashlib
import threading
import numpy as np

_steady_clock = None

def steady_now():
    """ The clock (in seconds) of the timing metrics of the engine : its values are comparable to theirs """
    global _steady_clock
    if _steady_clock is None:
        try:
            from tensorrt_llm._utils import get_global_steady_clock_now_in_seconds as _steady_clock
        except ImportError:
            # the same clock on Linux, without the rank adjustment (zero on a single rank)
            _steady_clock = time.monotonic
    return _steady_clock()

def count_cached_tokens(results):
    """
        The `(cached, prompt)` token counts of each request : the reuse of the KV cache actually obtained (the
        recurrent state of a hybrid model included), and the length of the prompt with its images expanded
    """
    counts = []
    for result in results:
        prompt = getattr(result, 'prompt_token_ids', None)
        counts.append((
            int(getattr(result, 'cached_tokens', 0) or 0),
            len(prompt) if prompt is not None else None
        ))
    return counts

def summarize_perf_metrics(results):
    """
        Aggregates the `RequestPerfMetrics` of a batch in a json-able `dict` (`None` unless the call asked for them, with
        `return_perf_metrics = True`). For a speculative decoding, `acceptance_rate` is the quality of the drafter, and
        `tokens_per_iteration` its gain (the number of tokens per forward pass)
    """
    accepted = drafted = tokens = iterations = 0
    found    = False

    for result in results:
        for sequence in getattr(result, 'outputs', ()):
            metrics = getattr(sequence, 'request_perf_metrics', None)
            if metrics is None: continue

            found   = True
            tokens += len(sequence.token_ids)

            first, last = getattr(metrics, 'first_iter', None), getattr(metrics, 'last_iter', None)
            if first is not None and last is not None and last >= first:
                iterations += last - first + 1

            spec = getattr(metrics, 'speculative_decoding', None)
            if spec is not None:
                accepted += getattr(spec, 'total_accepted_draft_tokens', 0) or 0
                drafted  += getattr(spec, 'total_draft_tokens', 0) or 0

    if not found: return None

    summary = {'tokens' : tokens, 'iterations' : iterations}
    if iterations:
        summary['tokens_per_iteration'] = tokens / iterations
    if drafted:
        summary.update({
            'accepted_draft_tokens' : accepted,
            'draft_tokens'  : drafted,
            'acceptance_rate'   : accepted / drafted
        })
    return summary

def perf_records(results, perf, done):
    """
        The profiling records of a completed call, one json-able `dict` per request.

        Arguments :
            - results   : the results of the LLM API
            - perf      : the context of the call (`enter` and `submit` times, `keys`, `streaming`)
            - done      : the time of the completion
        Return : the records (durations in seconds, `None` when unknown)
            - `thread`, `keys` (the names of the caller kwargs), `streaming` (`'internal'` : streamed for a
              `stop_condition`), `batch_index`, `batch_size`
            - `n_prompt`, `n_cached` (reused from the KV cache), `n_output`, `finish_reason`, `prompt_ids_hash`,
              `output_ids_hash` : the same prompt with another output is a numerical divergence
            - `host_prepare_s` (call to submission), `total_s` (call to completion)
            - `submit_to_arrival_s`, `queue_s` (arrival to first scheduling), `prefill_s` (to the first token),
              `decode_s` (first to last token), `last_token_to_done_s`, `decode_until_done_s` (first token to completion,
              the only bound of a request aborted by its stop condition)
            - `kv_reused_blocks`, `kv_missed_blocks`, `kv_hit_rate`
    """
    records = []
    thread  = threading.current_thread().name
    for index, result in enumerate(results):
        prompt  = getattr(result, 'prompt_token_ids', None)
        outputs = getattr(result, 'outputs', None) or []
        seq     = outputs[0] if outputs else None

        record  = {
            'thread'    : thread,
            'keys'      : list(perf.get('keys', ())),
            'streaming' : perf.get('streaming', False),
            'batch_index'   : index,
            'batch_size'    : len(results),
            'n_prompt'  : len(prompt) if prompt is not None else None,
            'n_cached'  : int(getattr(result, 'cached_tokens', 0) or 0),
            'n_output'  : len(seq.token_ids) if seq is not None else None,
            'finish_reason' : str(getattr(seq, 'finish_reason', None)),
            'prompt_ids_hash'   : _ids_hash(prompt),
            'output_ids_hash'   : _ids_hash(seq.token_ids if seq is not None else None),
            'host_prepare_s'    : _delta(perf.get('enter'), perf.get('submit')),
            'total_s'   : _delta(perf.get('enter'), done)
        }

        metrics = getattr(seq, 'request_perf_metrics', None)
        timing  = getattr(metrics, 'timing_metrics', None)
        if timing is not None:
            arrival = _seconds(getattr(timing, 'arrival_time', None))
            first_scheduled = _seconds(getattr(timing, 'first_scheduled_time', None))
            first_token     = _seconds(getattr(timing, 'first_token_time', None))
            last_token      = _seconds(getattr(timing, 'last_token_time', None))
            record.update({
                'submit_to_arrival_s'   : _delta(perf.get('submit'), arrival),
                'queue_s'   : _delta(arrival, first_scheduled),
                'prefill_s' : _delta(first_scheduled, first_token),
                'decode_s'  : _delta(first_token, last_token),
                'last_token_to_done_s'  : _delta(last_token, done),
                'decode_until_done_s'   : _delta(first_token, done)
            })

        kv = getattr(metrics, 'kv_cache_metrics', None)
        if kv is not None:
            record.update({
                'kv_reused_blocks'  : getattr(kv, 'num_reused_blocks', None),
                'kv_missed_blocks'  : getattr(kv, 'num_missed_blocks', None),
                'kv_hit_rate'   : getattr(kv, 'kv_cache_hit_rate', None)
            })

        records.append(record)
    return records

def _seconds(value):
    """ A timing metric in seconds, `None` when unset (a zero time point = never reached) """
    if value is None: return None
    value = value.total_seconds() if hasattr(value, 'total_seconds') else float(value)
    return value if value > 0 else None

def _delta(start, end):
    return end - start if start is not None and end is not None else None

def _ids_hash(ids):
    """ Short digest of a sequence of token ids (`None` for none) """
    if ids is None: return None
    return hashlib.sha1(np.asarray(list(ids), dtype = np.int64).tobytes()).hexdigest()[:16]
