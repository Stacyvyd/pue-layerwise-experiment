"""Explicit synthetic fixture; never a research result or CIFAR/ResNet check.

Executes the actual upstream classwise loop, Trainer, PerturbationTool and
certify() with a tiny convex model so Hessian positivity is testable cheaply.
Only torch, NumPy, scipy and tqdm are needed for this fixture.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .state import load
from .upstream_adapter import function_source


class TinySurrogate(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(3, 10)
        self.b = nn.Linear(3, 10, bias=False)

    def forward(self, x):
        x = x.mean((2, 3))
        return self.a(x) + self.b(x * .5)


class FixtureDataset(TensorDataset):
    def __init__(self, data, targets):
        self.data, self.targets = data, targets
        super().__init__(torch.tensor(data.transpose(0, 3, 1, 2).copy()).float() / 255,
                         torch.tensor(targets))


class FixtureGenerator:
    def __init__(self, train_batch_size=4, eval_batch_size=4, seed=0,
                 train_data_type='CIFAR10', perturb_tensor_filepath=None, num_of_workers=0, **kwargs):
        np.random.seed(seed)
        self.train_batch_size, self.eval_batch_size = train_batch_size, eval_batch_size
        self.num_of_workers = num_of_workers
        rng = np.random.RandomState(17)
        data = rng.randint(0, 256, (40, 32, 32, 3), dtype=np.uint8)
        labels = list(range(10)) * 4
        test = FixtureDataset(rng.randint(0, 256, (12, 32, 32, 3), dtype=np.uint8), list(range(10)) + [0, 1])
        if train_data_type == 'PoisonCIFAR10':
            delta = load(perturb_tensor_filepath).mul(255).clamp(0, 255).permute(0, 2, 3, 1).numpy()
            data = np.clip(data.astype(np.float32) + delta[labels], 0, 255).astype(np.uint8)
        self.datasets = dict(train_dataset=FixtureDataset(data, labels), test_dataset=test)

    def getDataLoader(self, train_shuffle=True, train_drop_last=True, test_drop_last=False):
        return dict(train_dataset=DataLoader(self.datasets['train_dataset'], batch_size=self.train_batch_size,
                                             shuffle=True, drop_last=train_drop_last, num_workers=self.num_of_workers),
                    test_dataset=DataLoader(self.datasets['test_dataset'], batch_size=self.eval_batch_size,
                                            shuffle=False, drop_last=test_drop_last, num_workers=self.num_of_workers))

    def _split_validation_set(self, train_portion, train_shuffle=True, train_drop_last=True):
        # Fixture split only: real experiments call the original stratified split.
        ds = self.datasets['train_dataset']
        subset = FixtureDataset(ds.data[:20].copy(), ds.targets[:20])
        self.datasets['train_subset'] = subset
        result = self.getDataLoader(train_drop_last=train_drop_last)
        result['train_subset'] = DataLoader(subset, batch_size=self.train_batch_size,
                                            shuffle=True, drop_last=train_drop_last, num_workers=self.num_of_workers)
        return result


def load_fixture(repo, device):
    import importlib.util
    import sys
    from torch.autograd import Variable
    from tqdm import tqdm
    spec = importlib.util.spec_from_file_location('util', Path(repo) / 'util.py')
    util = importlib.util.module_from_spec(spec)
    sys.modules['util'] = util
    spec.loader.exec_module(util)
    # No optional training/plotting packages are imported just to run core code.
    models = SimpleNamespace(CutMixCrossEntropyLoss=type('UnusedCutMix', (nn.Module,), {}))
    trainer_ns = dict(torch=torch, util=util, models=models, device=device, tqdm=tqdm, time=__import__('time'))
    exec(compile(function_source(Path(repo) / 'trainer.py', 'Trainer'), 'upstream/trainer.py', 'exec'), trainer_ns)
    tool_ns = dict(torch=torch, np=np, Variable=Variable, device=device)
    exec(compile(function_source(Path(repo) / 'toolbox.py', 'PerturbationTool'), 'upstream/toolbox.py', 'exec'), tool_ns)
    evaluator_ns = dict(torch=torch, util=util, models=models, device=device, time=__import__('time'))
    exec(compile(function_source(Path(repo) / 'evaluator.py', 'Evaluator'), 'upstream/evaluator.py', 'exec'), evaluator_ns)
    return SimpleNamespace(dataset=SimpleNamespace(DatasetGenerator=FixtureGenerator), util=util,
                           trainer=SimpleNamespace(**trainer_ns), toolbox=SimpleNamespace(**tool_ns),
                           evaluator=SimpleNamespace(**evaluator_ns))


def fixture_config():
    return SimpleNamespace(model=TinySurrogate,
                           optimizer=lambda p: torch.optim.SGD(p, lr=.1, momentum=.9, weight_decay=5e-4),
                           scheduler=lambda opt: torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2),
                           criterion=nn.CrossEntropyLoss, grad_clip=5., log_frequency=100, num_classes=10)
