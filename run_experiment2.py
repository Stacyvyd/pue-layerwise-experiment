#!/usr/bin/env python3
"""Single server entry point for Experiment 2. See README_EXPERIMENT2.md."""
import argparse
import csv
import importlib.metadata
import json
import os
import platform
import sys
import time
import traceback

from experiment2.errors import Paused, GenerationLimitReached
from pathlib import Path


def boolean(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', 'false'):
        return value.lower() == 'true'
    raise argparse.ArgumentTypeError('Expected True or False')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-dir', type=Path, default=Path(__file__).resolve().parent / 'certified-data-learnability')
    p.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent / 'data')
    p.add_argument('--output-dir', type=Path, default=Path('runs/experiment2_seed0'))
    p.add_argument('--config', type=Path, default=None, help='Upstream CIFAR10 YAML; default configs/cifar10/resnet18.yaml')
    p.add_argument('--attack-config', type=Path, default=None, help='Independent attacker YAML; default same as surrogate')
    p.add_argument('--device', default='cuda', help='cpu, cuda, cuda:1, ...')
    p.add_argument('--data-parallel', action='store_true')
    p.add_argument('--workers', type=int, default=0, help='0 is required for exact iterator replay guarantee')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--run-uniform', type=boolean, default=False,
                   help='True/False: generate, attack and certify Uniform (default False)')
    p.add_argument('--train-batch-size', type=int, default=128)
    p.add_argument('--eval-batch-size', type=int, default=512)
    p.add_argument('--epsilon', type=float, default=8., help='Image perturbation L-infinity budget in pixel units (default 8/255); not parameter noise')
    p.add_argument('--step-size', type=float, default=.8, help='Image perturbation PGD step in pixel units (default 0.8/255)')
    p.add_argument('--num-steps', type=int, default=1)
    p.add_argument('--train-step', type=int, default=20)
    p.add_argument('--train-portion', type=float, default=.2)
    p.add_argument('--stop-error', type=float, default=.1)
    p.add_argument('--turn-on-robust', type=int, default=99999)
    p.add_argument('--robust-noise', type=float, default=.25)
    p.add_argument('--robust-noise-step', type=float, default=.05)
    p.add_argument('--avgtimes', type=int, default=10, help='Team notebook value; upstream CLI default is 100')
    p.add_argument('--avgtimes-perturb', type=int, default=1, help='Team notebook value; upstream default is 10')
    p.add_argument('--random-start', action='store_true')
    p.add_argument('--cycles-per-invocation', type=int, default=0, help='Pause after this many additional cycles; 0 means no cap; pause is recorded in run_status.json')
    p.add_argument('--max-generation-cycles', type=int, default=1000,
                   help='Emergency total cycle cap per branch, including shared warm-up; incomplete status if not converged')
    p.add_argument('--probes', type=int, default=1024)
    p.add_argument('--sensitivity-samples', type=int, default=128)
    p.add_argument('--sensitivity-batch-size', type=int, default=32)
    p.add_argument('--sensitivity-seed', type=int, default=2028)
    p.add_argument('--attack-seeds', type=int, nargs='+', default=[0])
    p.add_argument('--attack-epochs', type=int, default=60)
    p.add_argument('--attack-epochs-per-invocation', type=int, default=0)
    p.add_argument('--cert-N', type=int, default=1000)
    p.add_argument('--cert-q', type=float, default=.9)
    p.add_argument('--cert-sigma', type=float, default=.25)
    p.add_argument('--cert-etas', type=float, nargs='+', default=None)
    p.add_argument('--smoke', action='store_true', help='Entire pipeline on synthetic fixture, tiny convex model; NOT a CIFAR/ResNet scientific result')
    p.add_argument('--resume', action='store_true', help='Allow reusing an existing output manifest; checkpoints resume automatically')
    return p


def prepare(args):
    args.repo_dir = args.repo_dir.resolve()
    args.data_dir = args.data_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.config = (args.config or args.repo_dir / 'configs/cifar10/resnet18.yaml').resolve()
    args.attack_config = (args.attack_config or args.config).resolve()
    if args.smoke:
        # Deliberate, recorded fixture overrides, never hidden scientific defaults.
        args.train_batch_size = args.eval_batch_size = 4
        args.train_step = args.num_steps = args.avgtimes = args.avgtimes_perturb = 1
        args.robust_noise, args.robust_noise_step = .05, .05
        args.turn_on_robust, args.stop_error = 2, -1.
        args.probes, args.sensitivity_samples, args.sensitivity_batch_size = 32, 8, 4
        args.attack_epochs, args.cert_N, args.workers = 2, 3, 0
    positives = ('train_batch_size', 'eval_batch_size', 'threads', 'train_step', 'num_steps',
                 'avgtimes', 'avgtimes_perturb', 'sensitivity_samples', 'sensitivity_batch_size',
                 'attack_epochs', 'cert_N', 'turn_on_robust', 'max_generation_cycles')
    if any(getattr(args, name) < 1 for name in positives) or args.probes < 2:
        raise ValueError('Counts must be positive; probes must be >= 2')
    if (args.workers < 0 or min(args.cycles_per_invocation, args.attack_epochs_per_invocation) < 0
            or not 0 < args.train_portion < 1):
        raise ValueError('Invalid workers, cycle budget or train portion')
    if not 0 < args.cert_q < 1 or args.cert_sigma <= 0 or args.robust_noise_step <= 0:
        raise ValueError('Invalid certification probability/noise or robust noise step')
    if args.robust_noise < 0 or args.epsilon < 0 or args.step_size < 0:
        raise ValueError('Noise/budgets must be nonnegative')
    if not args.smoke and not 0 <= args.stop_error < .5:
        raise ValueError('stop-error must be in [0,.5); stopping earlier may eliminate robust branch')
    # Explicit aliases consumed by the unchanged authors' loop.
    args.version = args.config.stem
    args.train_data_path = args.test_data_path = str(args.data_dir)
    args.train_data_type = args.test_data_type = 'CIFAR10'
    args.num_of_workers = args.workers
    args.universal_train_portion = args.train_portion
    args.universal_stop_error = args.stop_error
    args.universal_train_target = 'train_subset'
    args.attack_type, args.perturb_type, args.patch_location = 'min-min', 'classwise', 'center'
    args.use_subset, args.pue, args.pueb, args.load_model = True, True, False, False
    args.noise_shape = [10, 3, 32, 32]
    args.epsilon /= 255
    args.step_size /= 255
    return args


def write_csv(rows, path):
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def run_sensitivity(args, upstream, config, device, signature):
    from experiment2.generation import sensitivity_data
    from experiment2.sensitivity import layer_sensitivity, coefficients, parameter_scales
    from experiment2.state import load, atomic_json, preserve_rng
    directory = args.output_dir / 'sensitivity'
    directory.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / 'warmup/latest.pt'
    ck = load(path)
    if ck['signature'] != signature or ck['status'] != 'warmup_complete':
        raise ValueError('Need matching completed warm-up')
    identity = dict(probes=args.probes, samples=args.sensitivity_samples,
                    seed=args.sensitivity_seed, batch_size=args.sensitivity_batch_size)
    metadata_path = directory / 'metadata.json'
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text())
        if meta['status'] == 'complete':
            if meta['identity'] != identity:
                raise ValueError('Existing frozen coefficients differ; use a new run directory')
            return json.loads((directory / 'coefficients.json').read_text())
    with preserve_rng():
        model = config.model().to(device)
        model.load_state_dict(ck['model_state_dict'])
        loader, meta = sensitivity_data(args, upstream, ck['delta'])
        rows = layer_sensitivity(model, loader, args.probes, args.sensitivity_seed)
    write_csv(rows, directory / 'traces.csv')
    meta.update(identity=identity, status='estimating',
                stability_rule='Finite S_l > 0 and finite SE >= 0; S_l > 2 SE is diagnostic only',
                low_reliability_traces=[r for r in rows if 0 < r['S_l'] <= 2 * r['SE']])
    try:
        rows = coefficients(rows)
        scales = parameter_scales(model, rows)
    except ValueError as exc:
        meta.update(status='failed', error=str(exc))
        atomic_json(meta, metadata_path)
        raise
    write_csv(rows, directory / 'coefficients.csv')
    atomic_json(rows, directory / 'coefficients.json')
    meta.update(status='complete',
                arithmetic_mean=sum(r['k_normalized'] for r in rows) / len(rows),
                energy_ratio=sum(r['d_l'] * r['k_normalized'] ** 2 for r in rows) / sum(r['d_l'] for r in rows))
    atomic_json(meta, metadata_path)
    return rows


def resolve_device(name):
    import torch
    device = torch.device(name)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; select --device cpu for CPU checks')
        if device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        torch.cuda.set_device(device)
    elif device.type != 'cpu':
        raise ValueError('Supported devices: cpu and cuda[:index]')
    return device


def run_experiment(args):
    args = prepare(args)
    import torch
    from experiment2.state import atomic_json, seed_all
    from experiment2.upstream_adapter import verify_repository, load_upstream, emit_patch, UPSTREAM_SHA
    from experiment2.evaluation import train_attackers, certify_branches, comparison, ETAS
    from experiment2.generation import run_generation
    args.cert_etas = args.cert_etas if args.cert_etas is not None else ETAS
    if any(eta < 0 for eta in args.cert_etas):
        raise ValueError('eta must be nonnegative')
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = True
    if args.data_parallel and device.type != 'cuda':
        raise ValueError('DataParallel requires CUDA')
    if args.data_parallel and device.index not in (None, 0):
        raise ValueError('For DataParallel select cuda:0; select GPU subset with CUDA_VISIBLE_DEVICES')
    verify_repository(args.repo_dir)
    if args.smoke:
        from experiment2.smoke import load_fixture, fixture_config
        upstream = load_fixture(args.repo_dir, device)
        config, attack_config = fixture_config(), fixture_config()
    else:
        upstream = load_upstream(args.repo_dir, device)
        import mlconfig
        config, attack_config = mlconfig.load(str(args.config)), mlconfig.load(str(args.attack_config))
        config.set_immutable()
        attack_config.set_immutable()
        if config.num_classes != 10 or config.criterion.name != 'CrossEntropyLoss':
            raise ValueError('This reviewed implementation supports CIFAR10 and CrossEntropyLoss')
    if not args.smoke and args.attack_epochs != attack_config.epochs:
        raise ValueError('attack-epochs must match epochs in attack YAML (including cosine T_max)')
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    # Fixed internal experiment label; no source/config/checkpoint hash history.
    signature = 'experiment2'
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        if not args.resume:
            raise ValueError('Output exists; use --resume with identical experiment options')
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = dict(options=options, stages={},
                        python=platform.python_version(), torch=str(torch.__version__),
                        cuda=torch.version.cuda, device=str(device),
                        device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor(),
                        fixture=args.smoke, attacker_loader='original unsigned-clamped delta; user selected',
                        packages={name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'scipy', 'tqdm')})
        for package in ('torchvision', 'mlconfig', 'torchensemble', 'Pillow', 'scikit-learn', 'matplotlib', 'pandas'):
            try:
                manifest['packages'][package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                manifest['packages'][package] = None
        atomic_json(manifest, manifest_path)
    logger = upstream.util.setup_logger('experiment2', str(output / 'experiment.log'))
    logger.info('fixture=%s; options=%s', args.smoke, options)
    emit_patch(args.repo_dir, output / 'upstream_adapter.diff')
    import shutil
    shutil.copyfile(args.config, output / 'surrogate_config.yaml')
    shutil.copyfile(args.attack_config, output / 'attack_config.yaml')
    if args.workers:
        logger.warning('workers>0: replay is intended for ToTensor, but exact worker/prefetch state is not guaranteed')
    stages = ['warmup', 'sensitivity', 'uniform', 'layerwise', 'attacks', 'certification']
    if not args.run_uniform:
        stages.remove('uniform')
        manifest['stages']['uniform'] = dict(status='skipped', reason='run_uniform=False')
        atomic_json(manifest, manifest_path)
    try:
        for stage in stages:
            # Each stage starts independently; omitting Uniform consumes no
            # random numbers from the subsequent Layerwise computation.
            seed_all(args.seed)
            manifest['stages'][stage] = dict(status='running', started=time.time())
            atomic_json(manifest, manifest_path)
            try:
                if stage in ('warmup', 'uniform', 'layerwise'):
                    rows = run_sensitivity(args, upstream, config, device, signature) if stage == 'layerwise' else None
                    run_generation(args, upstream, config, device, logger, signature, stage, output, rows)
                elif stage == 'sensitivity':
                    run_sensitivity(args, upstream, config, device, signature)
                elif stage == 'attacks':
                    train_attackers(args, upstream, attack_config, device, logger, output, signature)
                elif stage == 'certification':
                    certify_branches(args, upstream, config, device, logger, output, signature)
            except BaseException as exc:
                status = 'incomplete' if isinstance(exc, GenerationLimitReached) else ('paused' if isinstance(exc, Paused) else 'failed')
                manifest['stages'][stage].update(status=status, error=str(exc))
                atomic_json(manifest, manifest_path)
                raise
            manifest['stages'][stage].update(status='complete', finished=time.time())
            atomic_json(manifest, manifest_path)
    finally:
        stopping = sys.exc_info()[0] is not None
        try:
            comparison(output, run_uniform=args.run_uniform)
        except Exception:
            if not stopping:
                raise
            logger.exception('Could not write comparison.csv; preserving original stage error')


def write_run_status(output, **fields):
    # Keep error reporting usable even when torch or other dependencies cannot load.
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'run_status.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(dict(updated=time.time(), **fields), indent=2) + '\n')
    temporary.replace(path)


def main(argv=None):
    args = parser().parse_args(argv)
    output = args.output_dir.resolve()
    write_run_status(output, status='running', experiment_complete=False)
    try:
        run_experiment(args)
    except Exception as exc:
        expected = isinstance(exc, (ValueError, RuntimeError, FloatingPointError))
        status = ('paused' if isinstance(exc, Paused) else
                  'incomplete' if isinstance(exc, GenerationLimitReached) else 'failed')
        exit_code = 0 if expected else 1
        write_run_status(output, status=status, experiment_complete=False,
                         expected_stop=expected, exit_code=exit_code,
                         error_type=type(exc).__name__, error=str(exc),
                         traceback=traceback.format_exc())
        print(f'{status}: {type(exc).__name__}: {exc}\n'
              f'Experiment is NOT complete. Saved results and diagnostics: {output}',
              file=sys.stderr, flush=True)
        return exit_code
    write_run_status(output, status='complete', experiment_complete=True, exit_code=0)
    return 0


if __name__ == '__main__':
    sys.exit(main())
