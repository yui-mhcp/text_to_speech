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

""" Pure-``pytest`` tests for :mod:`custom_train_objects.metrics`.

Covers the ``get_metrics`` factory (registry resolution + serialization round-trip)
and the behaviour of the custom metrics : ``TextAccuracy`` (masked token accuracy +
exact-match), ``EER`` (equal-error-rate on top of keras ``AUC``) and ``GE2EMetric``
(speaker identification / verification from the similarity with the centroids).

Builds keras metrics -> marked ``keras`` and skipped when the backend is missing.
"""

import numpy as np
import pytest

keras = pytest.importorskip('keras')

from custom_train_objects import metrics
from custom_train_objects.metrics import get_metrics
from ._helpers import normalize_object, optional_object, optional_param, requires

# each sub-project only ships the metrics it uses
TextAccuracy, EER, GE2EMetric = (
    optional_object(metrics, name) for name in ('TextAccuracy', 'EER', 'GE2EMetric')
)

pytestmark = pytest.mark.keras


# --- registry round-trips ----------------------------------------------------------

@pytest.mark.parametrize('name,metric', [
    optional_param('TextAccuracy', TextAccuracy, pad_value = 0, eos_value = -1, id = 'text_accuracy'),
    optional_param('EER', EER, id = 'eer'),
    optional_param('GE2EMetric', GE2EMetric, mode = 'contrast', distance_metric = 'euclidian', id = 'ge2e'),
])
def test_metric_serialization_roundtrip(name, metric, asserts):
    rebuilt = get_metrics(keras.metrics.serialize(metric))
    asserts.assert_equal(normalize_object(metric), normalize_object(rebuilt))

@requires(TextAccuracy, 'TextAccuracy')
def test_text_accuracy_config_roundtrip(asserts):
    metric  = TextAccuracy(pad_value = 0, eos_value = 2)
    rebuilt = get_metrics('TextAccuracy', ** metric.get_config())
    asserts.assert_equal(normalize_object(metric), normalize_object(rebuilt))


# --- get_metrics : resolution rules ------------------------------------------------

def test_get_metrics_accuracy_passthrough():
    assert get_metrics('accuracy') == 'accuracy'

@requires(TextAccuracy, 'TextAccuracy')
def test_get_metrics_instance_passthrough():
    metric = TextAccuracy()
    assert get_metrics(metric) is metric

@requires(TextAccuracy, 'TextAccuracy')
def test_get_metrics_list():
    metrics = get_metrics(['accuracy', TextAccuracy()])
    assert metrics[0] == 'accuracy'
    assert isinstance(metrics[1], TextAccuracy)


# --- TextAccuracy : padding mask ---------------------------------------------------

@requires(TextAccuracy, 'TextAccuracy')
def test_padding_mask_distinct_eos(asserts):
    # eos != pad -> pure `!= pad_value` mask
    metric  = TextAccuracy(pad_value = 0, eos_value = -1)
    mask    = metric.build_padding_mask(keras.ops.convert_to_tensor([[1, 2, 0, 0]], 'int32'))
    asserts.assert_equal(np.array([[True, True, False, False]]), np.asarray(mask))

@requires(TextAccuracy, 'TextAccuracy')
def test_padding_mask_eos_equals_pad(asserts):
    # eos == pad -> length is `#non-pad + 1` (one eos slot kept)
    metric  = TextAccuracy(pad_value = 0, eos_value = 0)
    mask    = metric.build_padding_mask(keras.ops.convert_to_tensor([[1, 2, 0, 0]], 'int32'))
    asserts.assert_equal(np.array([[True, True, True, False]]), np.asarray(mask))


# --- TextAccuracy : accuracy / exact-match -----------------------------------------

@requires(TextAccuracy, 'TextAccuracy')
def test_text_accuracy_perfect_match(asserts):
    metric  = TextAccuracy(pad_value = 0, eos_value = -1)
    y_true  = keras.ops.convert_to_tensor([[1, 2, 0]], 'int32')
    # argmax -> [1, 2, 0] ; position 2 is padding (ignored)
    y_pred  = keras.ops.convert_to_tensor(
        [[[0., 9., 0., 0.], [0., 0., 9., 0.], [9., 0., 0., 0.]]], 'float32'
    )
    metric.update_state(y_true, y_pred)
    res = metric.result()
    asserts.assert_equal(1.0, res['accuracy'])
    asserts.assert_equal(1.0, res['exact_match'])

@requires(TextAccuracy, 'TextAccuracy')
def test_text_accuracy_partial_match(asserts):
    metric  = TextAccuracy(pad_value = 0, eos_value = -1)
    y_true  = keras.ops.convert_to_tensor([[1, 2, 0]], 'int32')
    # argmax -> [1, 3, 0] : the 2nd (unmasked) token is wrong -> 0.5 accuracy, no exact match
    y_pred  = keras.ops.convert_to_tensor(
        [[[0., 9., 0., 0.], [0., 0., 0., 9.], [9., 0., 0., 0.]]], 'float32'
    )
    metric.update_state(y_true, y_pred)
    res = metric.result()
    asserts.assert_equal(0.5, res['accuracy'])
    asserts.assert_equal(0.0, res['exact_match'])


# --- EER ---------------------------------------------------------------------------

@requires(EER, 'EER')
def test_eer_perfect_separation(asserts):
    """ Perfectly separable scores -> EER ~ 0 and AUC ~ 1. """
    metric  = EER()
    y_true  = keras.ops.convert_to_tensor([0, 0, 1, 1], 'int32')
    y_pred  = keras.ops.convert_to_tensor([0.1, 0.2, 0.8, 0.9], 'float32')
    metric.update_state(y_true, y_pred)
    res = metric.result()

    assert float(keras.ops.convert_to_numpy(res['eer'])) < 0.1
    assert 0.9 < float(keras.ops.convert_to_numpy(res['auc'])) <= 1.0


# --- GE2EMetric --------------------------------------------------------------------

def _ge2e_batch(separated):
    """ 2 speakers with 4 samples each : one cluster per speaker, or the speakers mixed in both clusters """
    clusters    = [0] * 4 + [1] * 4 if separated else [0, 0, 1, 1] * 2
    centers     = np.array([[1., 0.], [0., 1.]], dtype = np.float32)
    noise       = np.random.default_rng(0).normal(scale = 0.01, size = (8, 2)).astype(np.float32)
    return np.array([[0] * 4, [1] * 4], dtype = np.int32), centers[clusters] + noise

@requires(GE2EMetric, 'GE2EMetric')
@pytest.mark.parametrize('distance_metric', ['cosine', 'euclidian'])
def test_ge2e_softmax(distance_metric):
    metric  = GE2EMetric(mode = 'softmax', distance_metric = distance_metric)
    metric.update_state(* _ge2e_batch(True))
    assert float(metric.result()) == 1.

    metric.reset_state()
    metric.update_state(* _ge2e_batch(False))
    assert float(metric.result()) < 0.5

@requires(GE2EMetric, 'GE2EMetric')
@pytest.mark.parametrize('distance_metric', ['cosine', 'euclidian'])
def test_ge2e_contrast(distance_metric):
    metric  = GE2EMetric(mode = 'contrast', distance_metric = distance_metric)
    metric.update_state(* _ge2e_batch(True))
    assert float(metric.result()['eer']) < 0.1

    metric.reset_state()
    metric.update_state(* _ge2e_batch(False))
    assert float(metric.result()['eer']) > 0.4
