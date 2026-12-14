"""Fresh attackers and isotropic certification using the authors' certifier."""
import copy
import csv
import time
from pathlib import Path

import torch

from .state import atomic_json, atomic_save, load, restore_rng, rng_state, seed_all, unwrap
from .upstream_adapter import original_certifier

ETAS = [.001, .005, .01, .05, .1, .15, .2, .25, .3, .4, .5, .6, .7, .8, .9, 1.,
        1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_sum, correct, count = 0., 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += torch.nn.functional.cross_entropy(logits, labels, reduction='sum').item()
        correct += (logits.argmax(1) == labels).sum().item()
        count += labels.numel()
    if not count:
        raise ValueError('Empty evaluation loader')
    return dict(loss=loss_sum / count, accuracy=correct / count, samples=count)


def train_attackers(args, upstream, config, device, logger, output, signature):
    for seed in args.attack_seeds:
        for variant in ('clean', 'uniform', 'layerwise'):
            seed_all(seed)
            branch = Path(output) / variant
            if variant != 'clean' and load(branch / 'latest.pt')['status'] != 'complete':
                raise RuntimeError(f'{variant} generation is incomplete')
            directory = Path(output) / 'attacks' / variant / f'seed_{seed}'
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / 'latest.pt'
            ck = load(path) if path.exists() else None
            identity = dict(signature=signature, seed=seed, variant=variant,
                            epochs=args.attack_epochs, config_path=str(args.attack_config) if not args.smoke else 'fixture')
            if ck and ck['identity'] != identity:
                raise ValueError('Attacker checkpoint metadata differ')
            if ck and ck['epoch'] == args.attack_epochs:
                # Recover if interrupted between committing the checkpoint and metrics.
                atomic_json(dict(identity=identity, status='complete', history=ck['history'],
                                 clean_test_accuracy=ck['history'][-1]['clean_test']['accuracy'],
                                 last_epoch_train=dict(accuracy=ck['history'][-1]['train']['accuracy']),
                                 elapsed_seconds=ck['elapsed_seconds']), directory / 'metrics.json')
                logger.info('Attacker %s seed %s already complete', variant, seed)
                continue
            # Every variant constructs a fresh model with the same paired seed.
            model = config.model().to(device)
            initial = {n: p.detach().cpu().clone() for n, p in model.state_dict().items()}
            optimizer = config.optimizer(model.parameters())
            scheduler = config.scheduler(optimizer)
            criterion = config.criterion()
            # Используем авторский формат защищённых данных для обучения атакующих,
            # с одинаковой обработкой delta и пикселей для Uniform и Layerwise.
            kwargs = dict(train_batch_size=args.train_batch_size, eval_batch_size=args.eval_batch_size,
                          train_data_type='CIFAR10' if variant == 'clean' else 'PoisonCIFAR10',
                          test_data_type='CIFAR10', train_data_path=args.train_data_path,
                          test_data_path=args.test_data_path, num_of_workers=args.num_of_workers,
                          seed=seed)
            if variant != 'clean':
                kwargs.update(perturb_tensor_filepath=str(branch / 'perturbation.pt'),
                              perturb_type='classwise', poison_rate=1.)
            generator = upstream.dataset.DatasetGenerator(**kwargs)
            loaders = generator.getDataLoader()
            trainer = upstream.trainer.Trainer(criterion, loaders, logger, config)
            history = []
            start_epoch = 0
            elapsed = 0.
            if ck:
                model.load_state_dict(ck['model_state_dict'])
                optimizer.load_state_dict(ck['optimizer_state_dict'])
                scheduler.load_state_dict(ck['scheduler_state_dict'])
                trainer.global_step = ck['global_step']
                history, start_epoch, elapsed = ck['history'], ck['epoch'], ck['elapsed_seconds']
                restore_rng(ck['rng'])
            else:
                atomic_save(initial, directory / 'initial_weights.pt')
            wrapped = torch.nn.DataParallel(model) if args.data_parallel else model
            started = time.monotonic()
            for epoch in range(start_epoch, args.attack_epochs):
                trainer._reset_stats()
                trainer.train(epoch, wrapped, optimizer, pue=False)
                train_metrics = dict(loss=float(trainer.loss_meters.avg), accuracy=float(trainer.acc_meters.avg))
                scheduler.step()
                test = evaluate(wrapped, loaders['test_dataset'], device)
                history.append(dict(epoch=epoch + 1, train=train_metrics, clean_test=test))
                if epoch + 1 == args.attack_epochs:
                    logger.info('FINAL attacker %s seed=%s last_epoch_train_accuracy=%.4f clean_test_accuracy=%.4f',
                                variant, seed, train_metrics['accuracy'], test['accuracy'])
                elapsed_now = elapsed + time.monotonic() - started
                atomic_save(dict(identity=identity, epoch=epoch + 1, model_state_dict=model.state_dict(),
                                 optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=scheduler.state_dict(),
                                 rng=rng_state(), global_step=trainer.global_step,
                                 elapsed_seconds=elapsed_now, history=history), path)
                atomic_json(dict(identity=identity, status='complete' if epoch + 1 == args.attack_epochs else 'running',
                                 history=history, clean_test_accuracy=test['accuracy'],
                                 last_epoch_train=dict(accuracy=train_metrics['accuracy']),
                                 elapsed_seconds=elapsed_now), directory / 'metrics.json')
                logger.info('Attacker %s seed=%s epoch=%s test_accuracy=%.4f', variant, seed, epoch + 1, test['accuracy'])
                if (args.attack_epochs_per_invocation and epoch + 1 < args.attack_epochs
                        and epoch + 1 - start_epoch >= args.attack_epochs_per_invocation):
                    from .generation import Paused
                    raise Paused(f'Attacker {variant} seed={seed}: epoch budget reached')


def certify_branches(args, upstream, config, device, logger, output, signature):
    """Original isotropic draws, add/subtract arithmetic, test drop_last and k.

    Only the CLI/device/serialization wrapper is new. certify() is extracted
    unmodified from the pinned source. A checkpoint after each draw preserves
    add/subtract roundoff rather than replacing it with exact parameter copies.
    """
    certify = original_certifier(args.repo_dir, logger)
    for variant in ('uniform', 'layerwise'):
        seed_all(args.seed)
        branch = Path(output) / variant
        ck = load(branch / 'latest.pt')
        if ck['status'] != 'complete':
            raise RuntimeError(f'Cannot certify incomplete {variant} generation')
        directory = Path(output) / 'certification' / variant
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'latest.pt'
        identity = dict(variant=variant, N=args.cert_N, q=args.cert_q,
                        sigma=args.cert_sigma, confidence=.99, etas=args.cert_etas,
                        implementation='unmodified upstream certify(); isotropic Gaussian; test_drop_last=True')
        state = load(path) if path.exists() else None
        if state and state['identity'] != identity:
            raise ValueError('Certification checkpoint metadata differ')
        generator = upstream.dataset.DatasetGenerator(
            train_batch_size=args.train_batch_size, eval_batch_size=args.eval_batch_size,
            train_data_type='CIFAR10', test_data_type='CIFAR10',
            train_data_path=args.train_data_path, test_data_path=args.test_data_path,
            num_of_workers=args.num_of_workers, seed=args.seed)
        loaders = generator.getDataLoader(train_shuffle=True, test_drop_last=True)
        test_loader = loaders['test_dataset']
        if not len(test_loader):
            raise ValueError('Certification test loader is empty; lower eval batch size')
        # Match the diagnostic next(iter(test_loader)) call in original main.
        next(iter(test_loader))
        model = config.model().to(device)
        optimizer = config.optimizer(model.parameters())
        scheduler = config.scheduler(optimizer)
        model.load_state_dict(ck['model_state_dict'])
        optimizer.load_state_dict(ck['optimizer_state_dict'])
        scheduler.load_state_dict(ck['scheduler_state_dict'])
        base = evaluate(model, test_loader, device)
        scores = []
        if state:
            model.load_state_dict(state['model_state_dict'])
            scores = state['scores']
            restore_rng(state['rng'])
        wrapped = torch.nn.DataParallel(model) if args.data_parallel else model
        wrapped.eval()
        started = time.monotonic()
        elapsed = state['elapsed_seconds'] if state else 0.
        start_draw = len(scores)
        # Новые временные шумы весов измеряют распределение accuracy вокруг surrogate
        # для авторского сертификата; модель и delta здесь уже не обучаются.
        for draw in range(start_draw, args.cert_N):
            noise = {}
            for name, param in wrapped.named_parameters():
                gaussian = torch.randn_like(param.data)
                noise[name] = args.cert_sigma * gaussian
                param.data = param.data + noise[name]
            # Equal-size batches and mean of batch accuracies, exactly upstream.
            accuracy_sum = 0.
            with torch.no_grad():
                for images, labels in test_loader:
                    images, labels = images.to(device), labels.to(device)
                    predictions = wrapped(images).max(1)[1]
                    accuracy_sum += 100 * (predictions == labels).sum().cpu().numpy() / len(labels)
            scores.append(float(accuracy_sum / len(test_loader)))
            for name, param in wrapped.named_parameters():
                param.data = param.data - noise[name]
            atomic_save(dict(identity=identity, model_state_dict=model.state_dict(), scores=scores,
                             rng=rng_state(), elapsed_seconds=elapsed + time.monotonic() - started), path)
            logger.info('Certification %s draw %s/%s accuracy=%.4f', variant, draw + 1, args.cert_N, scores[-1])
            if (args.cert_draws_per_invocation and draw + 1 < args.cert_N
                    and draw + 1 - start_draw >= args.cert_draws_per_invocation):
                from .generation import Paused
                raise Paused(f'Certification {variant}: draw budget reached')
        ordered = sorted(scores)
        results = []
        for eta in args.cert_etas:
            k = certify(ordered, args.cert_q, eta, args.cert_sigma)
            results.append(dict(eta=eta, status='abstain' if k == -1 else 'certified',
                                index=None if k == -1 else k,
                                certified_learnability_percent=None if k == -1 else ordered[k]))
        atomic_json(dict(identity=identity, status='complete', scores_percent=scores,
                         base_accuracy=base['accuracy'], test_samples=base['samples'],
                         elapsed_seconds=load(path)['elapsed_seconds'], results=results), directory / 'metrics.json')


def comparison(output, display=False):
    import json
    output = Path(output)
    rows = []
    for variant in ('clean', 'uniform', 'layerwise'):
        gen_path = output / variant / 'metrics.json'
        gen = json.loads(gen_path.read_text()) if gen_path.exists() else {}
        cert_path = output / 'certification' / variant / 'metrics.json'
        cert = json.loads(cert_path.read_text()) if cert_path.exists() else {}
        attacks = list((output / 'attacks' / variant).glob('seed_*/metrics.json'))
        for attack_path in attacks or [None]:
            attack = json.loads(attack_path.read_text()) if attack_path else {}
            for result in cert.get('results', [{}]):
                last = gen.get('history', [{}])[-1]
                rows.append(dict(variant=variant, generation_status=gen.get('status'),
                                 attack_status=attack.get('status'), attack_seed=attack.get('identity', {}).get('seed'),
                                 clean_test_accuracy=attack.get('clean_test_accuracy'),
                                 attacker_last_epoch_train_accuracy=(attack.get('history') or [{}])[-1].get('train', {}).get('accuracy'),
                                 generation_seconds=gen.get('elapsed_seconds'), cycles=gen.get('cycle'),
                                 surrogate_loss=last.get('loss'), surrogate_accuracy=last.get('accuracy'),
                                 energy_ratio=last.get('energy_ratio'), eta=result.get('eta'),
                                 certification_status=result.get('status'),
                                 certified_learnability_percent=result.get('certified_learnability_percent'),
                                 cert_N=cert.get('identity', {}).get('N'), cert_q=cert.get('identity', {}).get('q'),
                                 cert_sigma=cert.get('identity', {}).get('sigma')))
    temporary = output / 'comparison.csv.tmp'
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output / 'comparison.csv')
    print((output / 'comparison.csv').read_text() if display
          else f'Results: {output / "comparison.csv"} ({len(rows)} rows; see statuses)', flush=True)
