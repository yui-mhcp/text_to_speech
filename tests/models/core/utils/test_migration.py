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

""" The restoration of the models saved in a `tensorflow` checkpoint, on small `Sequential` models """

import os

import numpy as np
import pytest

keras = pytest.importorskip('keras')
tf = pytest.importorskip('tensorflow')

from architectures import deserialize_keras2_model
from custom_train_objects.checkpoint_manager import CheckpointManager
from models.core.utils.migration import restore_legacy_model
from models.weights_converter import load_saved_model_variables, transfer_sequential_weights

pytestmark = [pytest.mark.keras, pytest.mark.tensorflow]

def _build(units = 3, n = 12):
    """ More than 10 layers with the same shapes : neither the alphabetical order nor the shapes identify them """
    return keras.Sequential(
        [keras.Input((None, 3))] + [keras.layers.Dense(3) for _ in range(n - 2)]
        + [keras.layers.BatchNormalization(), keras.layers.LSTM(units)]
    )

def _save_checkpoint(model, directory):
    """ Writes the weights of `model` as `keras 2` did : an object graph, with the slots of the optimizer """
    root, expected = tf.Module(), []
    root.model = tf.Module()
    for i, layer in enumerate([l for l in model.layers if l.weights]):
        node = parent = tf.Module()
        if isinstance(layer, keras.layers.LSTM): parent.cell = node = tf.Module()
        for variable in layer.weights:
            value = np.random.default_rng(len(expected)).normal(size = variable.shape).astype(np.float32)
            setattr(node, variable.path.split('/')[-1], tf.Variable(value))
            expected.append(value)
        setattr(root.model, 'layer_with_weights-{}'.format(i), parent)

    kernel = getattr(root.model, 'layer_with_weights-0').kernel
    setattr(kernel, '.OPTIMIZER_SLOT', tf.Module())
    tf.train.CheckpointManager(tf.train.Checkpoint(model = root.model), directory, max_to_keep = 1).save()
    return expected

def _assert_weights(model, expected):
    weights = [w for layer in model.layers for w in layer.get_weights()]
    assert len(weights) == len(expected)
    for weight, target in zip(weights, expected): np.testing.assert_array_equal(weight, target)

def _manager(model, directory):
    manager = CheckpointManager(directory = directory)
    manager.model = model
    return manager

def test_the_layers_are_matched_by_position(tmp_path):
    model, expected = _build(), _save_checkpoint(_build(), str(tmp_path))

    _manager(model, str(tmp_path)).load()
    _assert_weights(model, expected)

    # the converted checkpoint holds the same weights
    restored = _build()
    _manager(restored, str(tmp_path)).load()
    assert os.path.exists(tmp_path / 'ckpt-0000.weights.h5')
    _assert_weights(restored, expected)

def test_the_optimizer_slots_are_ignored(tmp_path):
    _save_checkpoint(_build(), str(tmp_path))
    variables = load_saved_model_variables(str(tmp_path))
    variables['model/layer_with_weights-0/kernel/.OPTIMIZER_SLOT/model_optimizer/rms'] = np.zeros((3, 3))
    assert transfer_sequential_weights(_build(), variables)

@pytest.mark.parametrize('kwargs', [{'units' : 4}, {'n' : 11}])
def test_a_failed_transfer_is_never_saved(tmp_path, kwargs):
    _save_checkpoint(_build(), str(tmp_path))
    before = sorted(os.listdir(tmp_path))
    with pytest.raises(RuntimeError):
        _manager(_build(** kwargs), str(tmp_path)).load()
    assert sorted(os.listdir(tmp_path)) == before

def test_the_other_models_are_left_to_the_name_based_transfer():
    inputs  = keras.Input((3, ))
    model   = keras.Model(inputs, keras.layers.Dense(3)(inputs))
    variables   = {'model/layer_with_weights-0/kernel' : np.zeros((3, 3))}
    assert not transfer_sequential_weights(model, variables)
    assert not transfer_sequential_weights(_build(), {'model/encoder/kernel' : np.zeros((3, 3))})

def test_the_normalization_lambda_is_replaced():
    config = {'class_name' : 'Sequential', 'config' : {'name' : 'encoder', 'layers' : [
        {'class_name' : 'InputLayer', 'config' : {'batch_input_shape' : [None, 2], 'dtype' : 'float32', 'name' : 'inp'}},
        {'class_name' : 'Lambda', 'config' : {'name' : 'l2', 'function' : ['code', None, None]}}
    ]}}
    output = deserialize_keras2_model(config)(np.array([[3., 4.]], dtype = np.float32))
    np.testing.assert_allclose(keras.ops.convert_to_numpy(output), [[0.6, 0.8]], atol = 1e-6)

@pytest.mark.parametrize('compile', [False, True])
def test_the_model_is_only_compiled_on_demand(tmp_path, compile):
    class _Model:
        name, save_dir, compiled = 'demo', str(tmp_path), False
        def compile(self, ** _): self.compiled = True

    model = _Model()
    model.checkpoint_manager = CheckpointManager(directory = str(tmp_path))
    keras.Sequential([keras.Input((2, )), keras.layers.Dense(2)]).save(str(tmp_path / 'model.keras'))

    restore_legacy_model(model, {'models' : {'model' : {}}, 'losses' : {'loss' : 'mse'}, 'optimizers' : {}, 'metrics' : {}}, compile = compile)
    assert model.compiled is compile
