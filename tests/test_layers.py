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

""" The layers of the tree, without cycle (read from the imports of every module, lazy ones included) :
    - `models/` imports neither `capabilities`, nor `bots`, nor `benchmarks` (the mechanism, published alone) ;
    - `runtimes/` imports `utils` and `loggers` only of the packages of the tree, and `utils/` never imports `runtimes` ;
    - `capabilities/tools/` never imports `bots`, `benchmarks` nor `web`, and reaches a connector at run time only (never
      an import at the top of a module) ;
    - `capabilities/connectors/` imports `utils` only of the packages of the tree.
A folder missing from a published copy of the tree is skipped. """

import os
import ast

import pytest

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the packages of the tree (what a module of another layer may not import)
PACKAGES    = ('architectures', 'benchmarks', 'bots', 'capabilities', 'loggers', 'models', 'runtimes', 'utils', 'web')

def _modules(folder):
    for root, dirs, files in os.walk(os.path.join(ROOT, folder)):
        dirs[:] = [d for d in dirs if not d.startswith(('.', '_'))]
        for name in files:
            if name.endswith('.py'): yield os.path.join(root, name)

def _imports(path, *, top_level = False):
    """ `[(name, line)]` : the absolute imports of the module `path` (only those at the top of it with `top_level`) """
    with open(path, encoding = 'utf-8') as file:
        tree = ast.parse(file.read(), filename = path)
    nodes = tree.body if top_level else ast.walk(tree)
    found = []
    for node in nodes:
        if isinstance(node, ast.Import):
            found.extend((alias.name, node.lineno) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.module, node.lineno))
    return found

def _violations(folder, forbidden, *, top_level = False):
    if not os.path.isdir(os.path.join(ROOT, folder)): pytest.skip('{} is not part of this tree'.format(folder))
    violations = []
    for path in _modules(folder):
        for name, line in _imports(path, top_level = top_level):
            if any(name == prefix or name.startswith(prefix + '.') for prefix in forbidden):
                violations.append('{}:{} imports {}'.format(os.path.relpath(path, ROOT), line, name))
    return violations

def test_the_mechanism_imports_no_application():
    assert _violations('models', ('capabilities', 'bots', 'benchmarks')) == []

def test_the_runtimes_import_utils_and_loggers_only():
    forbidden = tuple(package for package in PACKAGES if package not in ('runtimes', 'utils', 'loggers'))
    assert _violations('runtimes', forbidden + ('custom_train_objects', )) == []

def test_utils_never_imports_the_runtimes():
    assert _violations('utils', ('runtimes', )) == []

def test_the_tools_never_import_the_host():
    assert _violations(os.path.join('capabilities', 'tools'), ('bots', 'benchmarks', 'web')) == []
    assert _violations(os.path.join('capabilities', 'tools'), ('capabilities.connectors', ), top_level = True) == []

def test_the_connectors_import_utils_only():
    forbidden = tuple(package for package in PACKAGES if package != 'utils')
    assert _violations(os.path.join('capabilities', 'connectors'), forbidden) == []
