"""Shared warm-up, immutable branch origin, and cycle-boundary checkpoints."""
import copy
import hashlib
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from .sensitivity import parameter_scales
from .state import (ReplayIterator, atomic_json, atomic_save, load,
                    restore_rng, rng_state, unwrap)
from .upstream_adapter import bind_generation


class Paused(RuntimeError):
    """A budget pause is resumable and is never a successful completed stage."""


class WarmupComplete(Exception):
    pass


class GenerationLimitReached(RuntimeError):
    """Saved partial output; the original convergence criterion was not met."""


class CycleHooks:
    def __init__(self, args, stage, directory, model, optimizer, scheduler,
                 checkpoint, signature, warmup_hash=None, rows=None):
        self.args, self.stage, self.directory = args, stage, Path(directory)
        self.model, self.optimizer, self.scheduler = model, optimizer, scheduler
        self.checkpoint, self.signature = checkpoint, signature
        self.warmup_hash, self.rows = warmup_hash, rows
        self.started = time.monotonic()
        self.invocation_start_cycle = 0
        self.history = []
        self.elapsed_before = 0.
        self.cycle_robust = False

    def stop_condition(self, original_condition, cycle):
        return False if self.args.smoke and cycle >= 3 else original_condition

    def new_iterator(self, loader):
        return ReplayIterator(loader)

    def initialize(self, scope):
        ds = scope['data_loader']['train_dataset'].dataset
        self.data_mapping = dict(original_train_indices=list(range(len(ds))),
                                 labels=[int(y) for y in ds.targets],
                                 dataset='synthetic_fixture' if self.args.smoke else 'CIFAR10_train')
        self.trainer = scope['trainer']
        if self.checkpoint is None:
            return True, self.new_iterator(scope['data_loader']['train_dataset']), 0, 0
        ck = self.checkpoint
        if ck['data_mapping'] != self.data_mapping:
            raise ValueError('Training labels/index mapping differ from checkpoint')
        self.model.load_state_dict(ck['model_state_dict'])
        self.optimizer.load_state_dict(ck['optimizer_state_dict'])
        self.scheduler.load_state_dict(ck['scheduler_state_dict'])
        for name, p in self.model.named_parameters():
            p.requires_grad_(ck['requires_grad'][name])
            grad = ck['parameter_grads'][name]
            p.grad = None if grad is None else grad.to(p.device).clone()
        for name, m in self.model.named_modules():
            m.training = ck['module_modes'][name]
        for name in ('loss_meters', 'acc_meters', 'acc5_meters', 'global_step'):
            setattr(self.trainer, name, copy.deepcopy(ck['trainer'][name]))
        scope['ENV'].clear()
        scope['ENV'].update(copy.deepcopy(ck['ENV']))
        self.history = copy.deepcopy(ck['history'])
        # Branch timing excludes shared warm-up; resumed warm-up includes earlier work.
        if self.stage == 'warmup' or ck['stage'] != 'warmup':
            self.elapsed_before = ck['elapsed_seconds']
        restore_rng(ck['rng'])
        iterator = ReplayIterator(scope['data_loader']['train_dataset'], ck['iterator'])
        self.invocation_start_cycle = ck['cycle']
        return ck['condition'], iterator, ck['switch'], ck['cycle']

    def snapshot(self, scope, status):
        elapsed = self.elapsed_before + time.monotonic() - self.started
        state = dict(format_version=1, signature=self.signature, stage=self.stage,
                     status=status, coefficients=self.rows,
                     data_mapping=self.data_mapping,
                     model_state_dict=self.model.state_dict(),
                     optimizer_state_dict=self.optimizer.state_dict(),
                     scheduler_state_dict=self.scheduler.state_dict(),
                     requires_grad={n: p.requires_grad for n, p in self.model.named_parameters()},
                     parameter_grads={n: None if p.grad is None else p.grad.detach().cpu().clone()
                                      for n, p in self.model.named_parameters()},
                     module_modes={n: m.training for n, m in self.model.named_modules()},
                     trainer={n: copy.deepcopy(getattr(self.trainer, n)) for n in
                              ('loss_meters', 'acc_meters', 'acc5_meters', 'global_step')},
                     ENV=scope['ENV'], delta=scope['random_noise'].detach().cpu(),
                     cycle=scope['epoch_count'], condition=bool(scope['condition']),
                     switch=scope['switch'], rng=rng_state(),
                     iterator=scope['data_iter'].state_dict(), history=self.history,
                     elapsed_seconds=elapsed)
        delta = state['delta']
        if not torch.isfinite(delta).all() or delta.abs().max().item() > self.args.epsilon + 1e-7:
            raise ValueError('Nonfinite perturbations or exceeded epsilon budget')
        atomic_save(state, self.directory / 'latest.pt')
        atomic_json(dict(status=status, cycle=state['cycle'], elapsed_seconds=elapsed,
                         history=self.history), self.directory / 'metrics.json')
        return state

    def before_cycle(self, scope):
        next_robust = scope['switch'] or scope['epoch_count'] + 1 >= self.args.turn_on_robust
        self.cycle_robust = bool(next_robust)
        if self.stage == 'warmup' and next_robust:
            self.snapshot(scope, 'warmup_complete')
            raise WarmupComplete()
        if scope['epoch_count'] >= self.args.max_generation_cycles:
            state = self.snapshot(scope, 'incomplete')
            atomic_save(state['delta'], self.directory / 'partial_perturbation.pt')
            atomic_save(state['model_state_dict'], self.directory / 'partial_surrogate.pt')
            raise GenerationLimitReached(
                f'{self.stage}: {scope["epoch_count"]} cycles reached the emergency cap; '
                'partial delta and surrogate saved; evaluation will not run')
        limit = self.args.cycles_per_invocation
        if limit and scope['epoch_count'] - self.invocation_start_cycle >= limit:
            self.snapshot(scope, 'paused')
            raise Paused(f'{self.stage}: reached {limit} cycles for this invocation; resume to continue')

    def after_cycle(self, scope):
        if not math.isfinite(float(scope['loss_avg'])) or not math.isfinite(float(scope['error_rate'])):
            raise FloatingPointError('Nonfinite generation metrics; previous complete cycle checkpoint retained')
        levels = [self.args.robust_noise_step * j for j in
                  range(int(self.args.robust_noise / self.args.robust_noise_step) + 1)]
        scales = parameter_scales(self.model, self.rows)
        dimension = sum(p.numel() for p in self.model.parameters())
        energy = sum(p.numel() * scales[n] ** 2 for n, p in self.model.named_parameters())
        self.history.append(dict(cycle=scope['epoch_count'], loss=float(scope['loss_avg']),
                                 accuracy=1 - float(scope['error_rate']),
                                 # switch may have just changed at END of cycle.
                                 next_robust=bool(scope['switch']),
                                 robust_in_this_cycle=self.cycle_robust,
                                 stop_reason=('smoke_fixture_budget' if self.args.smoke else 'original_error_threshold')
                                 if not scope['condition'] else None,
                                 sigma0_levels=levels,
                                 sigma_min=min(scales.values()) * max(levels),
                                 sigma_max=max(scales.values()) * max(levels),
                                 energy_ratio=energy / dimension,
                                 noise_energy_at_cap=energy * max(levels) ** 2,
                                 continue_pue=bool(scope['condition'])))
        self.snapshot(scope, 'running' if scope['condition'] else 'complete')

    def finished(self, scope):
        if self.stage == 'warmup':
            raise RuntimeError('Original stopping condition reached before first noisy cycle; '
                               'no robust branch exists. Do not silently force extra training.')


def run_generation(args, upstream, config, device, logger, signature, stage, output, rows=None):
    directory = Path(output) / stage
    directory.mkdir(parents=True, exist_ok=True)
    latest = directory / 'latest.pt'
    warmup = Path(output) / 'warmup' / 'latest.pt'
    ck = load(latest) if latest.exists() else (load(warmup) if stage != 'warmup' else None)
    warmup_hash = None
    if ck is not None:
        if ck['signature'] != signature:
            raise ValueError('Checkpoint experiment signature differs')
        if ck['stage'] == stage:
            if stage != 'warmup' and (ck['coefficients'] != rows):
                raise ValueError('Branch warm-up or coefficients have changed')
            if ck['status'] in ('complete', 'warmup_complete'):
                logger.info('%s already complete; verified checkpoint', stage)
                if stage != 'warmup':
                    export_branch(args, directory, ck)
                return
        elif ck['status'] != 'warmup_complete':
            raise RuntimeError('Warm-up is not complete')
    # Reproduce upstream main's dataset/config initialization before the loop.
    generator = upstream.dataset.DatasetGenerator(
        train_batch_size=args.train_batch_size, eval_batch_size=args.eval_batch_size,
        train_data_type='CIFAR10', test_data_type='CIFAR10',
        train_data_path=args.train_data_path, test_data_path=args.test_data_path,
        num_of_workers=args.num_of_workers, seed=args.seed)
    loaders = generator.getDataLoader()
    model = config.model().to(device)
    optimizer = config.optimizer(model.parameters())
    scheduler = config.scheduler(optimizer)
    criterion = config.criterion()
    hooks = CycleHooks(args, stage, directory, model, optimizer, scheduler,
                       ck, signature, warmup_hash, rows)
    scales = parameter_scales(model, rows)
    fn, Trainer, Tool = bind_generation(args.repo_dir, upstream, args, device, logger, config, hooks, scales)
    loaders = generator._split_validation_set(train_portion=args.universal_train_portion,
                                               train_shuffle=True, train_drop_last=True)
    trainer = Trainer(criterion, loaders, logger, config, target='train_subset')
    evaluator = upstream.evaluator.Evaluator(loaders, logger, config)
    env = dict(global_step=0, best_acc=0., curren_acc=0., best_pgd_acc=0.,
               train_history=[], eval_history=[], pgd_eval_history=[], genotype_list=[])
    tool = Tool(epsilon=args.epsilon, num_steps=args.num_steps, step_size=args.step_size)
    delta = ck['delta'].clone() if ck else (tool.random_noise(args.noise_shape) if args.random_start
                                           else torch.zeros(*args.noise_shape))
    # Restore occurs inside initialize, after all upstream constructors/splits.
    wrapped_model = torch.nn.DataParallel(model) if args.data_parallel else model
    try:
        fn(tool, trainer, evaluator, wrapped_model, criterion, optimizer, scheduler, delta, env)
    except WarmupComplete:
        logger.info('Shared warm-up saved immediately before first robust cycle')
        return
    export_branch(args, directory, load(latest))


def export_branch(args, directory, ck):
    if ck['status'] != 'complete':
        raise RuntimeError('Cannot export incomplete branch as final')
    delta = ck['delta']
    atomic_save(delta, directory / 'perturbation.pt')
    atomic_save(dict(delta=delta, **ck['data_mapping']), directory / 'protected_data.pt')
    # Compatibility with the original certify.py checkpoint layout and keys.
    atomic_save(dict(epoch=ck['cycle'], model_state_dict=ck['model_state_dict'],
                     optimizer_state_dict=ck['optimizer_state_dict'],
                     scheduler_state_dict=ck['scheduler_state_dict'], ENV=ck['ENV']),
                directory / args.version / 'checkpoints' / (args.version + '.pth'))
    atomic_json(dict(format='upstream classwise float tensor [10,3,32,32]',
                     raw_delta_min=float(delta.min()), raw_delta_max=float(delta.max()),
                     epsilon=args.epsilon, samples=len(ck['data_mapping']['labels']),
                     mapping_artifact='protected_data.pt: original_train_indices and labels',
                     attacker_loader='original PoisonCIFAR10: delta.mul(255).clamp(0,255); '
                                     'add to pixels; clip(0,255); cast uint8; augment',
                     source_checkpoint='warmup/latest.pt'), directory / 'protected_data.json')


def sensitivity_data(args, upstream, delta):
    """Current protected TRAIN input for the clipped perturbation objective."""
    from .state import preserve_rng
    with preserve_rng():
        generator = upstream.dataset.DatasetGenerator(
            train_batch_size=args.sensitivity_batch_size, eval_batch_size=args.eval_batch_size,
            train_data_type='CIFAR10', test_data_type='CIFAR10',
            train_data_path=args.train_data_path, test_data_path=args.test_data_path,
            num_of_workers=0, seed=args.seed, no_train_augments=True)
        loaders = generator._split_validation_set(train_portion=args.universal_train_portion,
                                                   train_shuffle=True, train_drop_last=True)
        ds = loaders['train_subset'].dataset
        if args.sensitivity_samples > len(ds):
            raise ValueError('Sensitivity sample exceeds protected train subset')
        ids = torch.randperm(len(ds), generator=torch.Generator().manual_seed(args.sensitivity_seed))[
            :args.sensitivity_samples].tolist()
        images, labels = zip(*(ds[i] for i in ids))
        labels = torch.tensor(labels, dtype=torch.long)
        protected = (torch.stack(images) + delta[labels]).clamp(0, 1)
        # Recover source indices without assuming train_test_split order.
        # CIFAR images/labels identify members; reject duplicate ambiguity.
        import numpy as np
        def key(image, label):
            return hashlib.sha256(np.asarray(image).tobytes() + int(label).to_bytes(4, 'little')).digest()
        lookup = {}
        full = generator.datasets['train_dataset']
        for i, (image, label) in enumerate(zip(full.data, full.targets)):
            lookup.setdefault(key(image, label), []).append(i)
        original_ids = []
        for i in ids:
            matches = lookup[key(ds.data[i], ds.targets[i])]
            if len(matches) != 1:
                raise ValueError('Ambiguous original CIFAR index in sensitivity sample')
            original_ids.append(matches[0])
        loader = DataLoader(TensorDataset(protected, labels), batch_size=args.sensitivity_batch_size,
                            shuffle=False, num_workers=0)
    return loader, dict(subset_indices=ids, original_train_indices=original_ids,
                        labels=labels.tolist(), preprocessing='ToTensor; clip(x+signed_delta[y],0,1); '
                        'no augmentations/normalization; eval BN; perturbation objective',
                        surrogate_training_preprocessing='ToTensor; x+signed_delta[y] WITHOUT clipping (upstream)',
                        samples=len(ids), probes=args.probes, seed=args.sensitivity_seed)
