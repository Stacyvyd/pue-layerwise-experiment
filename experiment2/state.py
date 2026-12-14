"""Atomic artifacts and RNG-transparent replay of an upstream training iterator."""
import copy
import json
import os
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def preserve_rng():
    state = rng_state()
    try:
        yield
    finally:
        restore_rng(state)


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n')
    os.replace(temporary, path)


def load(path):
    # Only load locally produced/trusted checkpoints: RNG includes Python/NumPy objects.
    return torch.load(path, map_location='cpu', weights_only=False)


def unwrap(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


class ReplayIterator:
    """Keep the authors' RandomSampler and DataLoader RNG consumption intact.

    Checkpoint only at cycle boundaries. To reconstruct a live iterator, replay
    its delivered batches from its initial RNG, then restore the checkpoint RNG.
    Exact for deterministic ToTensor datasets with workers=0 on the same stack.
    No optimization or model forward is replayed.
    """
    def __init__(self, loader, state=None):
        self.loader = loader
        self.before = rng_state() if state is None else state['before']
        self.count = 0
        if state is None:
            self.iterator = iter(loader)
        else:
            with preserve_rng():
                restore_rng(self.before)
                self.iterator = iter(loader)
                for _ in range(state['count']):
                    next(self.iterator)
            self.count = state['count']

    def __iter__(self):
        return self

    def __next__(self):
        result = next(self.iterator)
        self.count += 1
        return result

    def state_dict(self):
        return dict(before=copy.deepcopy(self.before), count=self.count)
