"""Extract pinned upstream functions; emit the exact applied diff for review.

No second implementation of PUE: Trainer, PerturbationTool and the classwise
loop come from upstream. Only cycle-boundary hooks and parameter noise scales
are inserted. Required files and exact source anchors fail closed; ZIPs are supported.
"""
import ast
import collections
import difflib
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace


UPSTREAM_SHA = '3f34839303ab6aa17356238d64536b6d0fc59873'


def verify_repository(repo):
    repo = Path(repo).resolve()
    required = ('make_pue.py', 'trainer.py', 'toolbox.py', 'certify.py', 'dataset.py',
                'util.py', 'evaluator.py', 'models/__init__.py')
    missing = [name for name in required if not (repo / name).is_file()]
    if missing:
        raise FileNotFoundError(f'PUE source files missing in {repo}: {missing}')
    compile(generation_source(repo), str(repo / 'make_pue.py'), 'exec')
    for filename, name in (('trainer.py', 'Trainer'), ('toolbox.py', 'PerturbationTool')):
        compile(scaled_source(function_source(repo / filename, name)), str(repo / filename), 'exec')
    function_source(repo / 'certify.py', 'certify')
    return True


def function_source(path, name):
    source = Path(path).read_text()
    matches = [node for node in ast.parse(source).body
               if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name]
    if len(matches) != 1:
        raise RuntimeError(f'Cannot extract unique {name} from {path}')
    return ast.get_source_segment(source, matches[0]) + '\n'


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f'Upstream patch anchor changed: {old!r}')
    return source.replace(old, new, 1)


def generation_source(repo):
    source = function_source(Path(repo) / 'make_pue.py', 'universal_perturbation')
    source = replace_once(source, '    condition = True\n    data_iter = iter(data_loader[\'train_dataset\'])',
                          "    condition, data_iter, switch, epoch_count = hooks.initialize(locals())")
    source = replace_once(source, '    switch = 0\n    epoch_count = 0\n', '')
    source = replace_once(source, '    while condition:\n        epoch_count += 1',
                          '    while condition:\n        hooks.before_cycle(locals())\n        epoch_count += 1')
    source = replace_once(source, "                    data_iter = iter(data_loader['train_dataset'])",
                          "                    data_iter = hooks.new_iterator(data_loader['train_dataset'])")
    # Do not hide device/loader errors behind the original bare except.
    source = replace_once(source, '                except:', '                except StopIteration:')
    source = replace_once(source, '    return random_noise',
                          '        condition = hooks.stop_condition(condition, epoch_count)\n'
                          '        hooks.after_cycle(locals())\n    hooks.finished(locals())\n    return random_noise')
    return source


def scaled_source(source):
    return replace_once(source, 'Noise[name] = robust_noise_step * j * gaussian',
                         'Noise[name] = robust_noise_step * j * gaussian * noise_scale(name)')


def emit_patch(repo, destination):
    """A human-readable patch, although upstream files themselves are untouched."""
    entries = [('make_pue.py', 'universal_perturbation', generation_source(repo)),
               ('trainer.py', 'Trainer', scaled_source(function_source(Path(repo) / 'trainer.py', 'Trainer'))),
               ('toolbox.py', 'PerturbationTool', scaled_source(function_source(Path(repo) / 'toolbox.py', 'PerturbationTool')))]
    diff = ''
    for filename, name, changed in entries:
        original = function_source(Path(repo) / filename, name)
        diff += ''.join(difflib.unified_diff(original.splitlines(True), changed.splitlines(True),
                                           fromfile=f'upstream/{filename}:{name}',
                                           tofile=f'adapted/{filename}:{name}'))
    Path(destination).write_text(diff)


def load_upstream(repo, device):
    sys.path.insert(0, str(Path(repo).resolve()))
    modules = {name: importlib.import_module(name) for name in
               ('models', 'dataset', 'trainer', 'toolbox', 'util', 'evaluator')}
    for module in modules.values():
        if hasattr(module, 'device'):
            module.device = device
    return SimpleNamespace(**modules)


def bind_generation(repo, upstream, args, device, logger, config, hooks, scales):
    """Bind extracted functions to explicit globals instead of importing a CLI."""
    import torch
    from tqdm import tqdm

    def noise_scale(name):
        name = name.removeprefix('module.')
        if name not in scales:
            raise KeyError(f'Unmapped noisy parameter {name}')
        return scales[name]

    trainer_globals = dict(vars(upstream.trainer), noise_scale=noise_scale)
    exec(compile(scaled_source(function_source(Path(repo) / 'trainer.py', 'Trainer')),
                 str(Path(repo) / 'trainer.py') + ':scaled', 'exec'), trainer_globals)
    tool_globals = dict(vars(upstream.toolbox), noise_scale=noise_scale)
    exec(compile(scaled_source(function_source(Path(repo) / 'toolbox.py', 'PerturbationTool')),
                 str(Path(repo) / 'toolbox.py') + ':scaled', 'exec'), tool_globals)
    namespace = dict(args=args, device=device, logger=logger, config=config, hooks=hooks,
                     dataset=upstream.dataset, util=upstream.util, torch=torch,
                     collections=collections, tqdm=tqdm)
    for name in ('universal_perturbation_eval', 'universal_perturbation'):
        source = (generation_source(repo) if name == 'universal_perturbation'
                  else function_source(Path(repo) / 'make_pue.py', name))
        exec(compile(source, str(Path(repo) / 'make_pue.py') + ':adapted', 'exec'), namespace)
    return namespace['universal_perturbation'], trainer_globals['Trainer'], tool_globals['PerturbationTool']


def original_certifier(repo, logger):
    import math
    from scipy.stats import norm, binom
    namespace = dict(logger=logger, math=math, norm=norm, binom=binom)
    exec(compile(function_source(Path(repo) / 'certify.py', 'certify'),
                 str(Path(repo) / 'certify.py') + ':original', 'exec'), namespace)
    return namespace['certify']
