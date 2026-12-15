"""Meaningful numerical and checkpoint tests; unittest needs no pytest install."""
import copy
import json
import logging
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiment2.sensitivity import layer_sensitivity, coefficients, parameter_blocks, parameter_scales
from experiment2.state import ReplayIterator, rng_state, restore_rng, seed_all, load
from experiment2.smoke import load_fixture, fixture_config, TinySurrogate
from experiment2.upstream_adapter import (function_source, scaled_source, generation_source,
                                          original_certifier, verify_repository)

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'certified-data-learnability'
LOGGER = logging.getLogger('tests')
LOGGER.addHandler(logging.NullHandler())
torch.set_num_threads(1)


def equal_nested(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_nested(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal_nested(x, y) for x, y in zip(a, b))
    return a == b


class ScalarClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(.3, dtype=torch.float64))

    def forward(self, x):
        logit = self.weight * x[:, 0]
        return torch.stack((logit, torch.zeros_like(logit)), dim=1)


class NumericalTests(unittest.TestCase):
    def test_cuda_uses_current_server_device(self):
        from unittest.mock import patch
        from run_experiment2 import resolve_device
        with patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.current_device', return_value=3), \
             patch('torch.cuda.set_device') as select:
            self.assertEqual(resolve_device('cuda'), torch.device('cuda:3'))
            select.assert_called_with(torch.device('cuda:3'))
            self.assertEqual(resolve_device('cuda:1'), torch.device('cuda:1'))
            select.assert_called_with(torch.device('cuda:1'))

    def test_notebook_defaults(self):
        from run_experiment2 import parser
        args = parser().parse_args([])
        self.assertEqual(args.sensitivity_batch_size, 32)
        self.assertEqual(args.probes, 1024)
        self.assertEqual(args.sensitivity_samples, 128)
        self.assertEqual(args.data_dir, ROOT / 'data')
        self.assertEqual(args.repo_dir, REPO)
        self.assertNotIn('--stage', parser().format_help())
        self.assertFalse(args.run_uniform)
        self.assertFalse(parser().parse_args(['--run-uniform', 'False']).run_uniform)
        self.assertTrue(parser().parse_args(['--run-uniform', 'True']).run_uniform)

    def test_authors_resnet_hvp_and_41_blocks(self):
        # Load the actual architecture, without importing optional torchvision.
        namespace = {}
        exec(compile((REPO / 'models/ResNet.py').read_text(), 'upstream/models/ResNet.py', 'exec'), namespace)
        seed_all(5)
        model = namespace['ResNet18']().eval()
        before = copy.deepcopy(model.state_dict())
        blocks, _ = parameter_blocks(model)
        self.assertEqual(len(blocks), 41)
        x, y = torch.rand(1, 3, 32, 32), torch.tensor([2])
        rows = layer_sensitivity(model, DataLoader(TensorDataset(x, y)), probes=2, seed=3)
        self.assertEqual(len(rows), 41)
        self.assertTrue(all(np.isfinite(r['S_l']) and np.isfinite(r['SE']) for r in rows))
        self.assertTrue(equal_nested(before, model.state_dict()))

    def test_exact_trace_and_no_state_or_rng_mutation(self):
        model = ScalarClassifier()
        model.train().requires_grad_(False)
        model.weight.grad = torch.tensor(7., dtype=torch.float64)
        x = torch.tensor([[1.], [2.], [-1.]], dtype=torch.float64)
        y = torch.tensor([0, 1, 0])
        state = copy.deepcopy(model.state_dict())
        rng = rng_state()
        rows = layer_sensitivity(model, DataLoader(TensorDataset(x, y), batch_size=2), probes=4)
        probability = torch.sigmoid(.3 * x[:, 0])
        analytic = (x[:, 0].square() * probability * (1 - probability)).mean()
        self.assertAlmostEqual(rows[0]['S_l'], analytic.item(), places=12)
        self.assertEqual(rows[0]['SE'], 0.)
        self.assertTrue(equal_nested(state, model.state_dict()))
        self.assertTrue(equal_nested(rng, rng_state()))
        self.assertTrue(model.training)
        self.assertFalse(model.weight.requires_grad)
        self.assertEqual(model.weight.grad.item(), 7.)

    def test_normalization_and_fail_closed(self):
        rows = coefficients([dict(layer='a', d_l=100, S_l=1., SE=.01),
                             dict(layer='b', d_l=1, S_l=4., SE=.01)])
        self.assertAlmostEqual(sum(r['k_normalized'] for r in rows) / 2, 1.)
        self.assertAlmostEqual(rows[0]['k_normalized'] / rows[1]['k_normalized'], 2.)
        for s, se in ((0., 0.), (-1., .01), (float('inf'), 0.), (float('nan'), 0.),
                      (1., float('inf')), (1., float('nan')), (1., -.01)):
            with self.assertRaises(ValueError):
                coefficients([dict(layer='a', d_l=1, S_l=s, SE=se)])

    def test_uncertain_positive_traces_warn_and_keep_coefficients(self):
        for se in (.5, 1.):
            with self.subTest(SE=se):
                with self.assertWarnsRegex(RuntimeWarning, 'S_l <= 2 SE'):
                    rows = coefficients([dict(layer='a', d_l=1, S_l=1., SE=se),
                                         dict(layer='b', d_l=1, S_l=4., SE=.01)])
                self.assertAlmostEqual(rows[0]['k_normalized'] / rows[1]['k_normalized'], 2.)
                self.assertAlmostEqual(sum(r['k_normalized'] for r in rows) / 2, 1.)

    def test_partition_shared_frozen_and_bn_buffers(self):
        model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
        model[0].weight.requires_grad_(False)
        model.alias = model[0]
        blocks, mapping = parameter_blocks(model)
        self.assertEqual(sum(p.numel() for group in blocks.values() for p in group),
                         sum(p.numel() for p in model.parameters()))
        self.assertEqual(len(mapping), 4)
        self.assertNotIn('1.running_mean', mapping)
        self.assertIn('0.weight', mapping)
        self.assertEqual(parameter_scales(model), {n: 1. for n in mapping})

    def test_iterator_replay_preserves_next_batch_and_rng(self):
        seed_all(22)
        loader = DataLoader(TensorDataset(torch.arange(31)), batch_size=4, shuffle=True, drop_last=True)
        iterator = ReplayIterator(loader)
        next(iterator)
        next(iterator)
        saved = copy.deepcopy(iterator.state_dict())
        rng = rng_state()
        expected = next(iterator)[0]
        expected_rng = rng_state()
        restore_rng(rng)
        restored = ReplayIterator(loader, saved)
        self.assertTrue(equal_nested(rng, rng_state()))
        self.assertTrue(torch.equal(expected, next(restored)[0]))
        self.assertTrue(equal_nested(expected_rng, rng_state()))

    def test_upstream_noise_equivalence_with_unit_coefficients(self):
        upstream = load_fixture(REPO, torch.device('cpu'))
        config = fixture_config()
        for sigma in (0., .1):
            seed_all(9)
            original = TinySurrogate()
            modified = copy.deepcopy(original)
            images, labels = torch.rand(4, 3, 32, 32), torch.tensor([0, 1, 2, 3])
            namespace = dict(vars(upstream.trainer), noise_scale=lambda name: 1.)
            exec(scaled_source(function_source(REPO / 'trainer.py', 'Trainer')), namespace)
            trainers = [upstream.trainer.Trainer(nn.CrossEntropyLoss(), {}, LOGGER, config),
                        namespace['Trainer'](nn.CrossEntropyLoss(), {}, LOGGER, config)]
            rng = rng_state()
            pbar = type('Pbar', (), {'set_postfix': lambda *a: None})()
            models = [original, modified]
            optimizers = [config.optimizer(m.parameters()) for m in models]
            outcomes = []
            for trainer, model, opt in zip(trainers, models, optimizers):
                restore_rng(rng)
                trainer.train_batch_robust(images, labels, model, opt, sigma, .05, 2, pbar)
                outcomes.append((copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()), rng_state()))
            self.assertTrue(equal_nested(outcomes[0], outcomes[1]))
            namespace = dict(vars(upstream.toolbox), noise_scale=lambda name: 1.)
            exec(scaled_source(function_source(REPO / 'toolbox.py', 'PerturbationTool')), namespace)
            tools = [upstream.toolbox.PerturbationTool(num_steps=2), namespace['PerturbationTool'](num_steps=2)]
            outcomes = []
            for tool in tools:
                model = copy.deepcopy(original).eval().requires_grad_(False)
                before = copy.deepcopy(model.state_dict())
                restore_rng(rng)
                _, eta = tool.min_min_attack_robust(images, labels, model, config.optimizer(model.parameters()),
                                                    nn.CrossEntropyLoss(), sigma, .05, 2, pbar,
                                                    random_noise=torch.zeros_like(images))
                # Upstream add/subtract preserves parameters up to FP roundoff.
                for name, value in model.state_dict().items():
                    self.assertTrue(torch.allclose(value, before[name], atol=2e-7, rtol=0))
                outcomes.append((eta.detach().clone(), copy.deepcopy(model.state_dict()), rng_state()))
            self.assertTrue(equal_nested(outcomes[0], outcomes[1]))

    def test_empirical_noise_scales_and_no_buffers(self):
        model = nn.Sequential(nn.Linear(256, 256, bias=False), nn.BatchNorm1d(256))
        rows = [dict(layer='0', d_l=65536, k_normalized=.5), dict(layer='1', d_l=512, k_normalized=1.5)]
        scales = parameter_scales(model, rows)
        seed_all(13)
        for name, p in model.named_parameters():
            noise = .2 * torch.randn_like(p) * scales[name]
            self.assertAlmostEqual(noise.std().item(), .2 * scales[name], delta=.04)
        self.assertEqual(set(scales), set(dict(model.named_parameters())))

    def test_original_certifier_abstains_for_ten_draws(self):
        certify = original_certifier(REPO, LOGGER)
        self.assertEqual(certify([10.] * 10, .9, .001, .25), -1)
        self.assertGreaterEqual(certify([10.] * 1000, .9, .001, .25), 0)

    def test_upstream_anchors_and_fingerprint(self):
        self.assertTrue(verify_repository(REPO))
        compile(generation_source(REPO), 'adapter', 'exec')

    def test_entire_uniform_loop_matches_original_fixture(self):
        import collections
        from tqdm import tqdm
        from experiment2.generation import run_generation
        from run_experiment2 import parser, prepare
        args = prepare(parser().parse_args(['--smoke', '--device', 'cpu']))
        config = fixture_config()
        upstream = load_fixture(REPO, torch.device('cpu'))
        seed_all(0)
        generator = upstream.dataset.DatasetGenerator(train_batch_size=4, eval_batch_size=4, seed=0)
        loaders = generator.getDataLoader()
        model = config.model()
        optimizer = config.optimizer(model.parameters())
        scheduler = config.scheduler(optimizer)
        criterion = config.criterion()
        loaders = generator._split_validation_set(.2, train_shuffle=True, train_drop_last=True)
        trainer = upstream.trainer.Trainer(criterion, loaders, LOGGER, config, target='train_subset')
        evaluator = upstream.evaluator.Evaluator(loaders, LOGGER, config)
        tool = upstream.toolbox.PerturbationTool(epsilon=args.epsilon, num_steps=1, step_size=args.step_size)
        namespace = dict(torch=torch, args=args, device=torch.device('cpu'), dataset=upstream.dataset,
                         logger=LOGGER, util=upstream.util, collections=collections, tqdm=tqdm)
        exec(function_source(REPO / 'make_pue.py', 'universal_perturbation_eval'), namespace)
        source = function_source(REPO / 'make_pue.py', 'universal_perturbation')
        # The same explicit 3-cycle fixture stopping budget; no other changes.
        source = source.replace('condition = error_rate > args.universal_stop_error',
                                'condition = error_rate > args.universal_stop_error and epoch_count < 3')
        exec(source, namespace)
        delta = namespace['universal_perturbation'](tool, trainer, evaluator, model, criterion,
                                                    optimizer, scheduler, torch.zeros(10, 3, 32, 32), {})
        expected = (copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict()), delta.clone(), rng_state())
        with tempfile.TemporaryDirectory(prefix='pue-original-') as tmp:
            seed_all(0)
            run_generation(args, upstream, config, torch.device('cpu'), LOGGER, 'fixture', 'warmup', tmp)
            seed_all(0)
            run_generation(args, upstream, config, torch.device('cpu'), LOGGER, 'fixture', 'uniform', tmp)
            actual = load(Path(tmp) / 'uniform/latest.pt')
            self.assertTrue(equal_nested(expected, (actual['model_state_dict'], actual['optimizer_state_dict'],
                                                    actual['delta'], actual['rng'])))


class PipelineTests(unittest.TestCase):
    def invoke(self, output, *extra):
        result = subprocess.run([sys.executable, str(ROOT / 'run_experiment2.py'), '--smoke', '--device', 'cpu',
                                 '--cert-etas', '.001', '--output-dir', str(output), '--run-uniform', 'True', *extra],
                                cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_skip_uniform_preserves_layerwise(self):
        import csv
        from experiment2.evaluation import comparison
        # Checkpoints contain the authors' util.AverageMeter objects.
        load_fixture(REPO, torch.device('cpu'))

        with tempfile.TemporaryDirectory(prefix='pue-uniform-toggle-') as tmp:
            full, only = Path(tmp) / 'full', Path(tmp) / 'layerwise_only'
            self.invoke(full, '--run-uniform', 'True')
            self.invoke(only, '--run-uniform', 'False')
            for output in (full, only):
                self.assertTrue(json.loads((output / 'run_status.json').read_text())['experiment_complete'])
            for path in ('uniform', 'attacks/uniform', 'certification/uniform'):
                self.assertFalse((only / path).exists(), path)
            manifest = json.loads((only / 'manifest.json').read_text())
            self.assertFalse(manifest['options']['run_uniform'])
            self.assertEqual(manifest['stages']['uniform']['status'], 'skipped')
            for branch in ('warmup', 'layerwise'):
                a, b = load(full / branch / 'latest.pt'), load(only / branch / 'latest.pt')
                for key in ('model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict',
                            'delta', 'rng', 'history', 'iterator'):
                    self.assertTrue(equal_nested(a[key], b[key]), f'{branch}: {key}')
            for filename in ('traces.csv', 'coefficients.json'):
                self.assertEqual((full / 'sensitivity' / filename).read_bytes(),
                                 (only / 'sensitivity' / filename).read_bytes())
            for variant in ('clean', 'layerwise'):
                a = load(full / 'attacks' / variant / 'seed_0/latest.pt')
                b = load(only / 'attacks' / variant / 'seed_0/latest.pt')
                for key in ('model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict', 'history', 'rng'):
                    self.assertTrue(equal_nested(a[key], b[key]), f'attacker {variant}: {key}')
            a = json.loads((full / 'certification/layerwise/scores.json').read_text())
            b = json.loads((only / 'certification/layerwise/scores.json').read_text())
            self.assertEqual(a['scores_percent'], b['scores_percent'])
            rows = list(csv.DictReader((only / 'comparison.csv').read_text().splitlines()))
            self.assertEqual({r['variant'] for r in rows}, {'clean', 'layerwise'})

            # Disabled Uniform must be omitted even if its files already exist.
            comparison(full, run_uniform=False)
            rows = list(csv.DictReader((full / 'comparison.csv').read_text().splitlines()))
            self.assertNotIn('uniform', {r['variant'] for r in rows})

    def test_complete_pipeline_vs_pause_and_resume(self):
        with tempfile.TemporaryDirectory(prefix='pue-test-') as tmp:
            continuous, resumed = Path(tmp) / 'continuous', Path(tmp) / 'resumed'
            self.assertEqual(self.invoke(continuous).returncode, 0)
            pauses = 0
            while True:
                extra = ['--cycles-per-invocation', '1', '--attack-epochs-per-invocation', '1']
                if pauses:
                    extra.append('--resume')
                result = self.invoke(resumed, *extra)
                status = json.loads((resumed / 'run_status.json').read_text())['status']
                if status == 'complete':
                    break
                self.assertEqual(status, 'paused', result.stdout + result.stderr)
                pauses += 1
                self.assertLess(pauses, 12)
            self.assertGreaterEqual(pauses, 5)
            for branch in ('warmup', 'uniform', 'layerwise'):
                a, b = load(continuous / branch / 'latest.pt'), load(resumed / branch / 'latest.pt')
                for key in ('model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict', 'delta', 'rng', 'history'):
                    self.assertTrue(equal_nested(a[key], b[key]), f'{branch}: {key}')
                if branch != 'warmup':
                    self.assertLessEqual(b['delta'].abs().max().item(), 8 / 255 + 1e-7)
            for variant in ('clean', 'uniform', 'layerwise'):
                a = load(continuous / 'attacks' / variant / 'seed_0/latest.pt')
                b = load(resumed / 'attacks' / variant / 'seed_0/latest.pt')
                for key in ('model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict', 'history', 'rng'):
                    self.assertTrue(equal_nested(a[key], b[key]), f'attacker {variant}: {key}')
            initial = [load(resumed / 'attacks' / v / 'seed_0/initial_weights.pt')
                       for v in ('clean', 'uniform', 'layerwise')]
            self.assertTrue(equal_nested(initial[0], initial[1]))
            self.assertTrue(equal_nested(initial[0], initial[2]))
            for variant in ('uniform', 'layerwise'):
                a = json.loads((continuous / 'certification' / variant / 'scores.json').read_text())
                b = json.loads((resumed / 'certification' / variant / 'scores.json').read_text())
                self.assertEqual(a['scores_percent'], b['scores_percent'])
                self.assertEqual(b['status'], 'complete')
                self.assertFalse((resumed / 'certification' / variant / 'latest.pt').exists())
            self.assertTrue((resumed / 'comparison.csv').exists())
            for variant in ('clean', 'uniform', 'layerwise'):
                metrics = json.loads((resumed / 'attacks' / variant / 'seed_0/metrics.json').read_text())
                self.assertEqual(metrics['last_epoch_train'], dict(accuracy=metrics['history'][-1]['train']['accuracy']))
            self.assertEqual(self.invoke(resumed, '--resume').returncode, 0)


if __name__ == '__main__':
    unittest.main()
