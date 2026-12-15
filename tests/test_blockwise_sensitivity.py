"""Small checks of the transferred notebook estimator; no experiment training."""
import ast
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment2.sensitivity import layer_sensitivity, layer_sensitivity_blockwise
from experiment2.state import rng_state

ROOT = Path(__file__).resolve().parents[1]


def reference_from_notebook():
    notebook = json.loads((ROOT / 'tdii-girls-project-local-blockwise.ipynb').read_text())
    definitions = []
    for cell in notebook['cells']:
        source = ''.join(cell.get('source', []))
        if 'def layer_sensitivity_blockwise(' not in source:
            continue
        tree = ast.parse(source)
        definitions.extend(n for n in tree.body if isinstance(n, ast.FunctionDef)
                           and n.name == 'layer_sensitivity_blockwise')
    if len(definitions) != 1:
        raise AssertionError('Expected one ready blockwise function in notebook')
    def records(columns):
        return [dict(zip(columns, values)) for values in zip(*columns.values())]
    namespace = dict(torch=torch, F=F, math=math, pd=SimpleNamespace(DataFrame=records))
    exec(compile(ast.fix_missing_locations(ast.Module(body=definitions, type_ignores=[])),
                 'notebook:blockwise', 'exec'), namespace)
    return namespace['layer_sensitivity_blockwise']


class ScalarBlock(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(value, dtype=torch.float64))


class CoupledBlocks(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = ScalarBlock(.8), ScalarBlock(-.4)

    def forward(self, x):
        v = x[:, 0] * self.a.weight * self.b.weight
        return torch.stack((v, torch.zeros_like(v)), dim=1)


class BlockwiseTests(unittest.TestCase):
    def test_matches_ready_notebook_function(self):
        reference = reference_from_notebook()
        with torch.random.fork_rng():
            torch.manual_seed(41)
            model = nn.Sequential(nn.Linear(2, 3), nn.Tanh(), nn.Linear(3, 2)).double()
            loader = DataLoader(TensorDataset(torch.randn(5, 2, dtype=torch.float64),
                                             torch.tensor([0, 1, 0, 1, 1])), batch_size=2)
            expected = reference(copy.deepcopy(model), loader, probes=16, seed=7)
            actual = layer_sensitivity_blockwise(model, loader, probes=16, seed=7)
        self.assertEqual(len(actual), 2)
        for a, b in zip(actual, expected):
            self.assertEqual(set(a), {'layer', 'd_l', 'S_l', 'SE'})
            self.assertEqual(a['layer'], b['layer'])
            self.assertEqual(a['d_l'], b['d_l'])
            self.assertAlmostEqual(a['S_l'], b['S_l'], places=12)
            self.assertAlmostEqual(a['SE'], b['SE'], places=12)
        self.assertIs(layer_sensitivity, layer_sensitivity_blockwise)

    def test_exact_diagonal_blocks_despite_nonzero_mixed_hessian(self):
        model = CoupledBlocks()
        x, y = torch.tensor([[1.], [2.], [-1.]], dtype=torch.float64), torch.tensor([0, 1, 0])
        def loss(a, b):
            v = x[:, 0] * a * b
            return F.cross_entropy(torch.stack((v, torch.zeros_like(v)), dim=1), y)
        hessian = torch.autograd.functional.hessian(loss, (model.a.weight, model.b.weight))
        self.assertGreater(abs(float(hessian[0][1])), .01)
        rows = layer_sensitivity(model, DataLoader(TensorDataset(x, y), batch_size=2), probes=4)
        for i, row in enumerate(rows):
            self.assertAlmostEqual(row['S_l'], float(hessian[i][i]), places=12)
            self.assertEqual(row['SE'], 0.)

    def test_state_and_rng_survive_failure_and_unused_blocks(self):
        model = CoupledBlocks().train()
        model.a.weight.requires_grad_(False)
        model.a.weight.grad = torch.tensor(5., dtype=torch.float64)
        model.unused = ScalarBlock(.2)
        before, rng = copy.deepcopy(model.state_dict()), rng_state()
        loader = [(torch.ones(2, 1, dtype=torch.float64), torch.tensor([0, 1]))]
        rows = layer_sensitivity(model, loader, probes=2)
        self.assertEqual(rows[-1]['S_l'], 0.)
        self.assertEqual(rows[-1]['SE'], 0.)
        self.assertTrue(model.training)
        self.assertFalse(model.a.weight.requires_grad)
        self.assertEqual(model.a.weight.grad.item(), 5.)
        self.assertTrue(torch.equal(rng['cpu'], torch.get_rng_state()))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(before[name], value))
        def broken_loader():
            yield loader[0]
            raise RuntimeError('interrupted analysis')
        with self.assertRaisesRegex(RuntimeError, 'interrupted analysis'):
            layer_sensitivity(model, broken_loader(), probes=2)
        self.assertTrue(model.training)
        self.assertFalse(model.a.weight.requires_grad)
        self.assertTrue(torch.equal(rng['cpu'], torch.get_rng_state()))


if __name__ == '__main__':
    unittest.main()
