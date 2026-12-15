# Анализ Experiment 2 и реализация

Изучены `EXPERIMENT_CONTEXT.md`, исходные ячейки всех трёх ноутбуков,
[статья v2](https://arxiv.org/html/2405.03316v2) (разделы V, VI, Appendix A),
и [исходники авторов](https://github.com/NeuralSec/certified-data-learnability/tree/3f34839303ab6aa17356238d64536b6d0fc59873).
Upstream commit: `3f34839303ab6aa17356238d64536b6d0fc59873`.

## Что переиспользовано

| Источник | Функции | Как используется |
|---|---|---|
| make_pue.py | universal_perturbation, universal_perturbation_eval | Извлекаются из AST, сохраняют авторское тело; вставлены hooks состояния |
| trainer.py | Trainer.train_batch, train_batch_robust, train | Обычное обучение без изменений; robust меняет только масштаб параметрического шума |
| toolbox.py | PerturbationTool.min_min_attack, min_min_attack_robust, patch extension | PGD, clipping, classwise averaging и число шумов сохранены |
| dataset.py | DatasetGenerator, _split_validation_set, PoisonCIFAR10 | Настоящие данные/сплит/аугментации/загрузка атак — авторские |
| models и YAML | model/SGD/CosineAnnealingLR/CE | Модель не переписана по памяти и не заменена torchvision ResNet |
| certify.py | certify | Извлекается и исполняется без изменения binomial CDF, порога .99, индекса и Abstain |
| team notebooks | layer_sensitivity, arithmetic normalization | Сохранены Hutchinson/HVP, общие направления между батчами, mean CE и SE по пробам |

Строковые замены ноутбука `pud-original.ipynb` не взяты как готовый resume:
они не сохраняют все RNG и живой train iterator. Новый адаптер тоже использует
небольшие **проверяемые точные anchors**, но только внутри AST-выделенных функций,
требует фиксированный commit/чистые tracked-файлы, останавливается при несовпадении
и сохраняет реальный diff в каждом run. Двух копий алгоритма Uniform/Layerwise нет.

Между двумя ноутбуками Experiment 1 найдено существенное различие: normalize
добавляет отдельную ячейку с k_raw/mean(k_raw); относительный STD присутствует в
обоих. Старая ячейка с ненормализованными k в normalize предшествует новой;
в Experiment 2 используется итоговое решение из контекста, а не промежуточный CSV.
Тестовые изображения и antithetic averaging Experiment 1 в генерацию не перенесены.

## Фактический цикл и граница warm-up

`universal_perturbation` создаёт второй DatasetGenerator с no_train_augments=True.
Surrogate получает `train_step` батчей из **всего** train_dataset; δ обновляется
и критерий остановки проверяется на stratified train_subset (обычно 20% TRAIN).
Названия `Trainer.target` и `use_subset` не означают, что surrogate обучается
только на этой подвыборке: цикл вручную передаёт ему батчи полного TRAIN.

В начале цикла увеличивается epoch_count и при достижении turn_on_robust
включается switch. В конце цикла switch также включается, если accuracy>0.5.
Первый шумовой вызов возникает в **следующем выполняемом** цикле. Общий checkpoint
создаётся на границе перед увеличением счётчика этого цикла. Это сохраняет порядок
действий, текущие θ, δ и optimizer. Если исходный stopping condition уже сработал
до шумовой фазы, программа сообщает об отсутствии robust-ветви, не продлевая
обучение произвольно. `turn_on_robust=1` даёт законный нулевой warm-up.

После каждого полного цикла сохраняется latest. Инициализация ветви заново
создаёт необходимые объекты, затем восстанавливает состояние и RNG из общего
checkpoint, включая train iterator. Повторный запуск не перезаписывает warm-up.
Внутри генерации scheduler **не шагает**, потому что авторский classwise цикл
его не шагает. Добавить scheduler.step() здесь означало бы изменить алгоритм.

## Где меняется шум

Оба robust-вызова перебирают `j in range(int(cap/step)+1)` и draw-внутренний цикл.
В исходниках sigma0=step*j, включая j=0, при котором RNG всё равно расходуется.
В Layerwise единственная научная замена:

```python
Noise[name] = robust_noise_step * j * gaussian * k_normalized[layer(name)]
```

В Uniform коэффициент равен 1. Не меняются знак PGD, clipping, averaging по классу,
режимы train/eval, количество draws и место optimizer.step. BN affine шумится,
BN running statistics — нет; при robust train буферы продолжают обновляться,
как у авторов. После добавления шума параметры восстанавливаются исходным
вычитанием; небольшой FP roundoff сохранён ради эквивалентности. При ошибке
процесс прекращается, следующий запуск идёт из checkpoint, а не из потенциально
испорченного состояния в памяти. В cert сохранено такое же add/subtract.

В trainer optimizer.step выполняется после каждого уровня сигмы; loss делится на
times*in_times, gradients clipped после каждого backward. В toolbox градиенты
по perturb_img суммируются по draws, затем происходит PGD-шаг на каждом уровне
сигмы. Эти особенности не «исправлены» под более привычный Monte Carlo SGD.

## Чувствительности

По `named_modules/parameters(recurse=False)` строится разбиение ровно того набора
параметров, который шумит upstream, с canonical names без module. Shared tensors
учитываются один раз у первого владельца; frozen tensors тоже включены, поскольку
upstream их шумит. Временно включается autograd для всех параметров; исходные
requires_grad и каждый module.training восстанавливаются. `.grad` не заполняется.

Фиксированная выборка берётся из текущего защищаемого TRAIN subset. Индексы
внутри subset, исходные CIFAR train indices и labels сохраняются. Предобработка:
ToTensor, добавление текущего signed δ по метке, clip(0,1), eval BN; без
аугментаций и нормализации. Это CE **задачи оптимизации δ**, не regularized SGD
objective. В upstream нет единой L для всех мест: обучение surrogate и проверка
остановки используют x+δ **без clipping**. Мы сохранили это расхождение в
генерации и документировали выбранную CE для Hessian. Это конкретизация
требования «текущие защищаемые данные с clipping», не скрытый патч генерации.

Направления Rademacher независимы по параметрам и повторяются между батчами.
Суммарная CE делится на число изображений. Накопление произведений выполняется
в float64, исходные HVP — в dtype модели. SE отражает только вариативность probes.
При finite S_l>0 и finite SE>=0 вычисляется sqrt(mean(S)/S_l), затем деление на
арифметическое среднее k. Порог 2SE — только диагностический критерий:
при S_l<=2SE выводится предупреждение и сохраняется список слоёв в metadata,
но расчёт продолжается с исходными коэффициентами. Это не статистическая гарантия. Никаких abs/epsilon,
подрезания k или автоматического подбора seed. При проблеме остаются raw traces.

Средняя sigma по модулям совпадает с Uniform на каждом j. Размерностно взвешенная
энергия может отличаться; её отношение записано, но не выравнивается.

## Расхождения, которые нельзя скрыть

1. Статья, Algorithm 3, описывает увеличение σ перед сэмплированием; код начинает
   с j=0. Реализована семантика фиксированного upstream, включая нулевой draw.
2. Warm-up/switch на accuracy>50% явно присутствует в коде; универсальное число
   warm-up эпох из статьи/названия переменной выводить нельзя.
3. `PoisonCIFAR10` делает `delta.mul(255).clamp(0,255)` **до** наложения на pixels.
   Отрицательные возмущения теряются. Пользователь явно выбрал воспроизведение
   этой авторской загрузки. У атак сохранены также clip pixels и uint8 truncation
   до augmentations. Это ограничивает интерпретацию атаки как оценки исходного
   signed δ: атака использует авторский published-data loader, surrogate обучался
   на другом представлении. Исправление подписанной загрузки может быть отдельным
   согласованным контролем; в основной реализации его нет.
4. Оригинальная certification берёт только surrogate и чистый TEST, не загружает
   perturbation.pt: её связь с данными определяется происхождением surrogate.
   Наши hashes фиксируют эту связь, но сами по себе не доказывают, что online
   surrogate идеально fit финальное δ. Финальные train_subset metrics сохранены.
5. Certification использует `test_drop_last=True` и mean batch accuracy. При 512
   из CIFAR-10 TEST оцениваются первые 9728 примеров. Эта особенность сохранена
   для обеих ветвей; атаки оцениваются на всех 10000. Реальное число примеров
   записывается. CLI batch size нужно фиксировать при сравнении.
6. CLI certify.py содержит `.cuda()`; обёртка заменяет только перенос на выбранное
   устройство, убирает хранение неиспользуемых predictions и добавляет no_grad/
   checkpoint/метрики. Правило certification и isotropic noise неизменны. Для
   сравнения исходного CLI побитово нужны одинаковые CPU/GPU RNG и инициализация.
7. В исходниках PyTorch/NumPy/Python seeding неполный. Здесь seed_all фиксирует
   всё; генератор данных по-прежнему выполняет собственный np.random.seed.
8. N=10 — default CLI и командного ноутбука, тогда как README/certify.sh авторов
   предлагают N=1000. При q=.9 даже для eta≈0 binomial criterion не достигает
   .99 при N=10. Default основного запуска — 1000, но для больших η Abstain
   возможен и при этом N. Автоматически увеличивать N или снижать q нельзя.
9. В pseudo-code статьи, confidence/index formulas и Python есть различия
   записи индексов. Сохраняется фактический certify() без собственного исправления
   off-by-one или смены > на >=. Это воспроизведение авторской сертификации.

## Карта новых файлов

- `run_experiment2.py`: `prepare`, `run_sensitivity`, `main` — CLI, этапы,
  signatures, manifest, run_status.json и коды выхода для серверной выгрузки.
- `experiment2/upstream_adapter.py`: `verify_repository`, `function_source`,
  `generation_source`, `scaled_source`, `bind_generation`, `original_certifier` —
  проверка источника и минимальная адаптация. Реальный diff сохраняется в run.
- `experiment2/state.py`: RNG, atomic save, `ReplayIterator` — сериализация и
  воспроизведение текущего батчевого порядка без повторного обучения.
- `experiment2/generation.py`: `CycleHooks`, `run_generation`, `export_branch`,
  `sensitivity_data` — общий warm-up, состояние ветвей и правильные TRAIN inputs.
- `experiment2/sensitivity.py`: `parameter_blocks`, `layer_sensitivity`,
  `coefficients`, `parameter_scales` — перенос оценки и сопоставление масштаба шуму.
- `experiment2/evaluation.py`: `train_attackers`, `certify_branches`, `comparison`
  — независимая оценка, исходная certification с resume и сводная CSV.
- `experiment2/smoke.py`: маленькая явно синтетическая fixture для проверки
  всего графа этапов, без скачивания данных и без претензии на научный результат.
- `tests/test_experiment2.py`: аналитический Hessian, parity при k=1, replay,
  shared/frozen/BN mapping, fail-closed и сквозной resume.

Серверные команды и допустимые параметры: [README_EXPERIMENT2.md](README_EXPERIMENT2.md).
