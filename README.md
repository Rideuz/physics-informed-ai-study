# Физически-информированный ИИ: сравнительный анализ подходов и реальных решений

> **Архив литературы (26 источников, PDF + BibTeX):** [Открыть папку на Google Drive](https://drive.google.com/drive/folders/1YxBIplgaNOdcf2znXXYLcu90_qoELc0e?usp=sharing)

## Аннотация

В работе выполнен сравнительный анализ подходов физически-информированного искусственного интеллекта (Physics-Informed AI / Scientific Machine Learning, SciML) и 12 современных программных решений — от библиотек физически-информированных нейросетей (PINN) и нейрооператоров до дифференцируемых гибридных решателей и коммерческих CAE-суррогатов. На открытом датасете 1D уравнения Бюргерса с Kaggle проведён воспроизводимый вычислительный эксперимент, сопоставляющий обычную нейросеть (MLP), PINN с мягкими (Soft PINN) и жёсткими (Hard PINN) ограничениями, а также классический метод конечных разностей (МКР).

## Команда

- **Организация:** Университет «Дубна», 2026 (направление 09.04.03 Прикладная информатика)
- **Группы:** 5071, 5072, 5012

## Вклад участников

| Участник | Исследовательская часть | Разделы отчёта | Файлы в репозитории |
| :--- | :--- | :--- | :--- |
| **Колесников Артём** (гр. 5071) | Исследование нейрооператоров, гибридных решателей и CAE-суррогатов: аудит 6 решений (NVIDIA PhysicsNeMo, PaddleScience, NeuralOperator, JAX-CFD, NeuralGCM, Ansys SimAI), разбор бенчмарков The Well, CFDBench, WeatherBench 2 и экономики точки безубыточности; интерпретация итогов эксперимента, общие выводы, GitHub-репозиторий и сборка документов | Введение, 1.2 (часть про операторы и гибриды), 2.2 (карточки 02, 03, 07, 10–12), 3.3, Заключение | `README.md`, `docs/report.docx`, `docs/report.pdf`, `docs/presentation.pptx`, `docs/presentation.pdf`, `docs/speaker-script.md` |
| **Коротченков Александр** (гр. 5071) | Исследование специализированных PINN-фреймворков: аудит 6 решений (DeepXDE, NeuralPDE.jl, PINA, JAX-PI, SciANN, IDRLnet), анализ статусов сопровождения на 2026 год, сбор сводной матрицы всех 12 решений и подготовка схем рабочих процессов | 2.1, 2.2 (карточки 01, 04–06, 08, 09) | `docs/solutions.tsv`, лист «Матрица» в `docs/comparison.xlsx`, `docs/figures/solution-01.png`–`solution-12.png` |
| **Рогачёв Кирилл** (гр. 5072) | Теоретический анализ: таксономия 5 подходов, сравнение PINN с классическими методами (МКЭ/МКР) по PDEBench и PINNacle, проблемы обучения (ландшафт потерь, PIKANs) и стандарты валидации (аудит McGreivy & Hakim о 79% слабых бейзлайнов), верификация списка из 26 источников | 1.1, 1.2 (часть про PINN), 1.3, Список источников (ГОСТ) | `references/bibliography.bib`, лист «Источники» в `docs/comparison.xlsx` |
| **Демченко Глеб** (гр. 5012) | Вычислительный эксперимент на Python: загрузка и SHA-256 верификация датасета Бюргерса с Kaggle, реализация и обучение MLP, Soft PINN, Hard PINN и численного метода (FD 256/511/1021), расчёт метрик и построение графиков | 3.1, 3.2 | `src/fetch_data.py`, `src/benchmark.py`, `data/README.md`, `results/metrics.csv`, `results/run.json`, `docs/figures/burgers-*.png` |

## Структура репозитория

```text
physics-informed-ai-study/
├── data/
│   └── README.md                 # Описание датасета Kaggle, ссылка и SHA-256
├── docs/
│   ├── figures/                  # Графики эксперимента (3 PNG) и схемы 12 решений
│   ├── comparison.xlsx           # Сравнительная таблица решений и сводка метрик
│   ├── presentation.pptx         # Итоговая презентация (13 слайдов)
│   ├── presentation.pdf          # Итоговая презентация (PDF)
│   ├── report.docx               # Исследовательский отчёт (Word)
│   ├── report.pdf                # Исследовательский отчёт (PDF)
│   ├── solutions.tsv             # Структурированные данные по 12 решениям
│   └── speaker-script.md         # Текст выступления по слайдам
├── references/
│   └── bibliography.bib          # Валидный BibTeX-файл (26 источников)
├── results/
│   ├── metrics.csv               # Метрики всех прогонов эксперимента
│   └── run.json                  # Параметры запуска и версии библиотек
├── src/
│   ├── fetch_data.py             # Загрузка и SHA-256 проверка датасета Kaggle
│   └── benchmark.py              # Воспроизводимый бенчмарк на уравнении Бюргерса
├── .gitignore
├── README.md
└── requirements.txt
```

## Инструкция по воспроизведению

Эксперимент не требует GPU. Рекомендуемые версии пакетов зафиксированы в `requirements.txt` (`numpy`, `scipy`, `torch`, `matplotlib`). Из корня репозитория выполните:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python src/fetch_data.py
.venv\Scripts\python src/benchmark.py
```

В Linux/macOS используйте `.venv/bin/python` вместо `.venv\Scripts\python`.

- `src/fetch_data.py` загружает версию 1 [Burgers’ Equation Dataset](https://www.kaggle.com/datasets/hridaym25/burgers-equation-dataset) с Kaggle, извлекает `data/burgers_shock.mat` (файл исключён из Git через `.gitignore`) и проверяет контрольную сумму SHA-256.
- `src/benchmark.py` обучает `MLP`, `Soft PINN` и `Hard PINN` на трёх фиксированных `seed` (`17`, `23`, `31`), выполняет расчёт методом конечных разностей (256, 511 и 1021 узел), сохраняет `results/metrics.csv`, `results/run.json` и генерирует 3 графика в `docs/figures/`: `burgers-dataset.png`, `burgers-profile.png`, `burgers-errors.png`.

Для быстрого проверочного запуска без перезаписи основных артефактов:

```powershell
.venv\Scripts\python src/benchmark.py --steps 25 --output .build/smoke --figures .build/smoke/figures
```

## Результаты эксперимента

Уравнение Бюргерса: $u_t + u u_x - \nu u_{xx} = 0$, $\nu = 0{,}01/\pi$, $u(x, 0) = -\sin(\pi x)$, $u(\pm 1, t) = 0$. Обучающая выборка включает 160 внутренних точек при $0 < t \le 0{,}20$ и 115 граничных/начальных точек; оценка выполняется на удержанном позднем интервале $t \ge 0{,}60$ (10 160 точек).

| Метод | Относительная L2 на позднем тесте, % | RMSE поля | RMSE дискретной PDE-невязки |
|---|---:|---:|---:|
| MLP | 86,06 ± 24,19 | 0,4332 | 1,1868 |
| Soft PINN | 33,36 ± 6,17 | 0,1679 | 0,2229 |
| Hard PINN | 22,01 ± 10,32 | 0,1108 | 0,5546 |
| Конечные разности, 256 узлов | 0,8454 | 0,0043 | 0,000052 |
| Конечные разности, 511 узлов | 0,2186 | 0,0011 | 0,6348 |
| Конечные разности, 1021 узел | 0,0542 | 0,0003 | 0,8020 |

Для нейросетевых моделей указаны среднее и выборочное стандартное отклонение относительной $L_2$-ошибки по трём запускам (`seed` 17, 23, 31). Включение уравнения в функцию потерь снизило среднюю ошибку относительно MLP примерно в 2,6 раза (Soft PINN) и в 3,9 раза (Hard PINN), однако на прямой 1D-задаче с известным уравнением и регулярной геометрией классический МКР сохраняет решающее преимущество по точности и времени расчёта.

![Сравнение профилей скорости при t = 0,80](docs/figures/burgers-profile.png)

## Сводная сравнительная таблица 12 решений (актуальность на 2026 год)

| Решение | Класс подхода | Механизм встраивания физики | Обратные задачи и сложные геометрии | Стек и лицензия | Статус сопровождения (2026) | Репозиторий / документация |
|---|---|---|---|---|---|---|
| **DeepXDE** | PINN (+ нейрооператоры DeepONet / MIONet / PI-DeepONet, MFNN) | Мягкие штрафы (ODE, PDE, IDE, fPDE, sPDE через AD), жёсткая параметризация ГУ (hPINN), gPINN, RAR, Фурье-признаки | **Да** — нативные обратные задачи (`dde.Variable`, `PointSetBC`), бессеточная CSG-геометрия | Python; 5 бэкендов (TF 1.x/2.x, PyTorch, JAX/Flax, PaddlePaddle); **LGPL-2.1** | Активный Open-Source | [GitHub](https://github.com/lululxvi/deepxde) · [Docs](https://deepxde.readthedocs.io) |
| **NVIDIA PhysicsNeMo** *(ранее Modulus / SimNet)* | Мультипарадигмальная платформа (FNO/DoMINO + GNN/диффузия + PINN) | Архитектура/оператор, данные высокоточных симуляций и мягкие PDE-штрафы (SymPy + SDF-взвешивание) | **Да** — 3D CAD/STL, неструктурированные сетки (`physicsnemo.mesh` + PyVista, SDF), обратные задачи | Python; PyTorch, CUDA-X (DDP/FSDP2, `ShardTensor`); **Apache-2.0** | Активный Open-Source *(архивация `physicsnemo-sym` в мае 2026 г.)* | [GitHub](https://github.com/NVIDIA/physicsnemo) · [Docs](https://developer.nvidia.com/physicsnemo) |
| **PaddleScience** | Мультипарадигмальная платформа (PINN + FNO/DeepONet + data-driven) | Мягкие PDE-штрафы через AD с многозадачной балансировкой (`ppsci.loss.mtl`), операторные слои, данные симуляций | **Да** — CSG-примитивы, импорт STL и расчёт SDF, обратные задачи и идентификация уравнений | Python; PaddlePaddle; **Apache-2.0** | Активный Open-Source | [GitHub](https://github.com/PaddlePaddle/PaddleScience) · [Docs](https://paddlescience-docs.readthedocs.io) |
| **NeuralPDE.jl** | PINN (+ связка с NeuralOperators.jl, нейронными SDE / Deep BSDE) | Мягкие штрафы, автоматически генерируемые из символьной записи `ModelingToolkit.jl` (коллокации, квадратуры, QMC) | **Частично** — нативные обратные задачи (`param_estim = true`), но сложные 2D/3D-геометрии ограничены (`DomainSets.jl`) | Julia; SciML (`ModelingToolkit.jl`, `Lux.jl`, `Optimization.jl`, Zygote/Enzyme); **MIT** *(часть зависимостей MTK — AGPL)* | Активный Open-Source | [GitHub](https://github.com/SciML/NeuralPDE.jl) · [Docs](https://docs.sciml.ai/NeuralPDE/stable/) |
| **PINA** | PINN + нейрооператоры (DeepONet и др.) | Унифицированные мягкие ограничения через класс `Condition` (PDE, ГУ/НУ, данные), AD-операторы | **Да** — классы `SpatialProblem`, `TimeDependentProblem`, `ParametricProblem`, `InverseProblem` | Python; PyTorch + PyTorch Lightning (SISSA mathLab); **MIT** | Активный Open-Source | [GitHub](https://github.com/mathLab/PINA) · [Docs](https://mathlab.github.io/PINA/) |
| **JAX-PI** *(и преемник `jaxpi2`)* | PINN (исследовательская реализация SOTA-методов) | Мягкие штрафы с продвинутой стабилизацией (причинное обучение, NTK, RWF, PirateNets) + жёсткие периодические ГУ | **Частично** — фокус на прямых задачах на канонических областях без CSG/CAD; обратные требуют ручной доработки | Python; JAX, Flax, Optax (+ W&B); **Apache-2.0** | Активный Open-Source *(развитие перенесено в `jaxpi2`)* | [jaxpi](https://github.com/PredictiveIntelligenceLab/jaxpi) · [jaxpi2](https://github.com/PredictiveIntelligenceLab/jaxpi2) |
| **NeuralOperator** (`neuralop`) | Нейрооператор (FNO, TFNO, GINO, LocalFNO, UQNO, CODA-NO, PINO) | Спектральные свёртки FFT, графовые ядра `GNOBlock`, дифференциальные свёртки + опциональные PDE-штрафы (PINO) | **Частично** — нерегулярные 3D-геометрии в GINO; нет встроенного высокоуровневого API для обратных задач | Python; PyTorch (PyTorch Ecosystem), TensorLy; **MIT** | Активный Open-Source | [GitHub](https://github.com/neuraloperator/neuraloperator) · [Docs](https://neuraloperator.github.io/) |
| **SciANN** | PINN (высокоуровневая обёртка над Keras/TensorFlow) | Мягкие штрафы через декларативные графы `Variable`, `Functional`, `Constraint`, `Data` (AD TensorFlow) | **Частично** — нативные обратные задачи, без CSG/CAD-модуля (точки задаются вручную) | Python 3.8–3.10; TensorFlow 2.10 / Keras; **MIT** | Официально не поддерживается *(«no longer maintained»)* | [GitHub](https://github.com/ehsanhaghighat/sciann) |
| **IDRLnet** | PINN (модульный тулбокс, вдохновлённый NVIDIA SimNet) | Мягкие штрафы со сборкой графа из узлов `Node` (SymPy), вариационные формулировки, IDE, адаптивный ресэмплинг | **Да** — встроенный модуль CSG-геометрий и восстановление параметров PDE по зашумлённым измерениям | Python 3.8; PyTorch, SymPy 1.5.1; **Apache-2.0** | Open-Source с низкой активностью *(стагнация разработки)* | [GitHub](https://github.com/idrl-lab/idrlnet) |
| **JAX-CFD** | Дифференцируемый решатель (гибридное CFD-ядро + ML) | Физическое численное ядро (МКО на разнесённой сетке / псевдоспектральный метод) + обучаемые ML-модули через сквозной AD | **Нет** — только регулярные декартовы сетки и периодические ГУ; CAD не поддерживается | Python; JAX, Haiku, Xarray; **Apache-2.0** | Официально не поддерживается *(авторы рекомендуют JAX-Fluids, PhiFlow, Exponax)* | [GitHub](https://github.com/google/jax-cfd) |
| **NeuralGCM** | Дифференцируемый решатель (гибридная модель общей циркуляции атмосферы) | Спектральное динамическое ядро `Dinosaur` + нейросетевой модуль подсеточной физики (online-обучение на rollout) | **Частично** — геометрия фиксирована (сфера Земли); дифференцируемость позволяет оптимизацию начальных условий | Python; JAX + Dinosaur; код **Apache-2.0**, веса **CC-BY-SA-4.0** | Активный Open-Source | [GitHub](https://github.com/neuralgcm/neuralgcm) |
| **Ansys SimAI** | Коммерческий CAE-суррогат (physics-agnostic платформа) | Данные симуляций (архив 3D-геометрий и полей CFD/FEA в `.vtp`/JSON без явных PDE в loss; `confidence score`) | **Частично** — произвольные 3D CAD со сменой топологии; обратные задачи через внешние оптимизаторы (optiSLang) | SaaS / локально + Python SDK (`PySimAI`); **проприетарная лицензия** *(Ansys в составе Synopsys с июля 2025 г.)* | Проприетарное коммерческое ПО | [Сайт](https://www.ansys.com/products/simai) · [Docs](https://developer.synopsys.com/docs/simai) |

## Список источников

Полные библиографические записи в формате BibTeX доступны в файле [`references/bibliography.bib`](references/bibliography.bib).

### Фундаментальные работы

- **[1]** Raissi M., Perdikaris P., Karniadakis G. E. Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations // *Journal of Computational Physics*. 2019. Vol. 378. P. 686–707. DOI: [10.1016/j.jcp.2018.10.045](https://doi.org/10.1016/j.jcp.2018.10.045).
- **[2]** Karniadakis G. E., Kevrekidis I. G., Lu L., Perdikaris P., Wang S., Yang L. Physics-informed machine learning // *Nature Reviews Physics*. 2021. Vol. 3, No. 6. P. 422–440. DOI: [10.1038/s42254-021-00314-5](https://doi.org/10.1038/s42254-021-00314-5).
- **[3]** Krishnapriyan A. S., Gholami A., Zhe S., Kirby R. M., Mahoney M. W. Characterizing possible failure modes in physics-informed neural networks // *Advances in Neural Information Processing Systems (NeurIPS 2021)*. 2021. Vol. 34. P. 26548–26560. URL: [proceedings.neurips.cc](https://proceedings.neurips.cc/paper/2021/hash/df438e5206f31600e6ae4af72f2725f1-Abstract.html).
- **[4]** Wang S., Sankaran S., Wang H., Perdikaris P. An Expert's Guide to Training Physics-informed Neural Networks // *arXiv preprint arXiv:2308.08468*. 2023. DOI: [10.48550/arXiv.2308.08468](https://doi.org/10.48550/arXiv.2308.08468).
- **[5]** Li Z., Kovachki N., Azizzadenesheli K., Liu B., Bhattacharya K., Stuart A., Anandkumar A. Fourier Neural Operator for Parametric Partial Differential Equations // *ICLR 2021*. 2021. DOI: [10.48550/arXiv.2010.08895](https://doi.org/10.48550/arXiv.2010.08895).
- **[6]** Li Z., Zheng H., Kovachki N., Jin D., Chen H., Liu B., Azizzadenesheli K., Anandkumar A. Physics-Informed Neural Operator for Learning Partial Differential Equations // *ACM/IMS Journal of Data Science*. 2024. Vol. 1, No. 3. Art. 9 (P. 1–27). DOI: [10.1145/3648506](https://doi.org/10.1145/3648506) (препринт: arXiv:2111.03794, 2021).
- **[7]** Lu L., Pestourie R., Yao W., Wang Z., Verdugo F., Johnson S. G. Physics-Informed Neural Networks with Hard Constraints for Inverse Design // *SIAM Journal on Scientific Computing*. 2021. Vol. 43, No. 6. P. B1105–B1132. DOI: [10.1137/21M1397908](https://doi.org/10.1137/21M1397908).
- **[11]** Virtanen P., Gommers R., Oliphant T. E., Haberland M., Reddy T., Cournapeau D. et al. SciPy 1.0: fundamental algorithms for scientific computing in Python // *Nature Methods*. 2020. Vol. 17, No. 3. P. 261–272. DOI: [10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2).
- **[12]** Lu L., Jin P., Pang G., Zhang Z., Karniadakis G. E. Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators // *Nature Machine Intelligence*. 2021. Vol. 3, No. 3. P. 218–229. DOI: [10.1038/s42256-021-00302-5](https://doi.org/10.1038/s42256-021-00302-5).
- **[13]** Kochkov D., Smith J. A., Alieva A., Wang Q., Brenner M. P., Hoyer S. Machine learning–accelerated computational fluid dynamics // *PNAS*. 2021. Vol. 118, No. 21. Art. e2101784118. DOI: [10.1073/pnas.2101784118](https://doi.org/10.1073/pnas.2101784118).
- **[14]** Kochkov D., Yuval J., Langmore I., Norgaard P., Smith J., Mooers G., Klöwer M., Lottes J., Rasp S., Düben P., Hatfield S. et al. Neural general circulation models for weather and climate // *Nature*. 2024. Vol. 632, No. 8027. P. 1060–1066. DOI: [10.1038/s41586-024-07744-y](https://doi.org/10.1038/s41586-024-07744-y).

### Фреймворки и решения

- **[15]** Lu L., Meng X., Mao Z., Karniadakis G. E. DeepXDE: A Deep Learning Library for Solving Differential Equations // *SIAM Review*. 2021. Vol. 63, No. 1. P. 208–228. DOI: [10.1137/19M1274067](https://doi.org/10.1137/19M1274067).
- **[16]** Hennigh O., Narasimhan S., Nabian M. A., Subramaniam A., Tangsali K., Fang Z., Rietmann M., Byeon W., Choudhry S. NVIDIA SimNet™: An AI-Accelerated Multi-Physics Simulation Framework // *Computational Science – ICCS 2021*, LNCS. Cham: Springer, 2021. P. 447–461. DOI: [10.1007/978-3-030-77977-1_36](https://doi.org/10.1007/978-3-030-77977-1_36).
- **[17]** Haghighat E., Juanes R. SciANN: A Keras/TensorFlow wrapper for scientific computations and physics-informed deep learning using artificial neural networks // *Computer Methods in Applied Mechanics and Engineering*. 2021. Vol. 373. Art. 113552. DOI: [10.1016/j.cma.2020.113552](https://doi.org/10.1016/j.cma.2020.113552).
- **[18]** Zubov K., McCarthy Z., Ma Y., Calisto F., Pagliarino V., Azeglio S., Bottero L., Luján E., Sulzer V., Bharambe A., Vinchhi N., Balakrishnan K., Upadhyay D., Rackauckas C. NeuralPDE: Automating Physics-Informed Neural Networks (PINNs) with Error Approximations // *arXiv preprint arXiv:2107.09443*. 2021. DOI: [10.48550/arXiv.2107.09443](https://doi.org/10.48550/arXiv.2107.09443).
- **[19]** Coscia D., Ivagnes A., Demo N., Rozza G. Physics-Informed Neural networks for Advanced modeling // *Journal of Open Source Software*. 2023. Vol. 8, No. 87. Art. 5352. DOI: [10.21105/joss.05352](https://doi.org/10.21105/joss.05352).

### Датасеты и бенчмарки

- **[8]** Takamoto M., Praditia T., Leiteritz R., MacKinlay D., Alesiani F., Pflüger D., Niepert M. PDEBench: An Extensive Benchmark for Scientific Machine Learning // *Advances in Neural Information Processing Systems (NeurIPS 2022, Datasets and Benchmarks Track)*. 2022. Vol. 35. P. 1596–1611. DOI: [10.48550/arXiv.2210.07182](https://doi.org/10.48550/arXiv.2210.07182).
- **[9]** Hriday (hridaym25). Burgers' Equation Dataset, Version 1 // *Kaggle*. URL: [kaggle.com/datasets/hridaym25/burgers-equation-dataset/versions/1](https://www.kaggle.com/datasets/hridaym25/burgers-equation-dataset/versions/1).
- **[10]** Raissi M., Perdikaris P., Karniadakis G. E. PINNs: Physics Informed Deep Learning — исходный файл данных `burgers_shock.mat` // *GitHub repository `maziarraissi/PINNs`*. URL: [github.com/maziarraissi/PINNs](https://github.com/maziarraissi/PINNs/blob/master/appendix/Data/burgers_shock.mat).
- **[20]** Hao Z., Yao J., Su C., Su H., Wang Z., Lu F., Xia Z., Zhang Y., Liu S., Lu L., Zhu J. PINNacle: A Comprehensive Benchmark of Physics-Informed Neural Networks for Solving PDEs // *Advances in Neural Information Processing Systems (NeurIPS 2024, Datasets and Benchmarks Track)*. 2024. Vol. 37. P. 76721–76774. DOI: [10.52202/079017-2442](https://doi.org/10.52202/079017-2442).
- **[21]** Ohana R., McCabe M., Meyer L., Morel R., Agocs F. J., Beneitez M., Berger M., Burkhart B., Burns K., Dalziel S. B. et al. The Well: a Large-Scale Collection of Diverse Physics Simulations for Machine Learning // *Advances in Neural Information Processing Systems (NeurIPS 2024, Datasets and Benchmarks Track)*. 2024. Vol. 37. P. 44989–45037. DOI: [10.48550/arXiv.2412.00568](https://doi.org/10.48550/arXiv.2412.00568).
- **[22]** Luo Y., Chen Y., Zhang Z. CFDBench: A Large-Scale Benchmark for Machine Learning Methods in Fluid Dynamics // *arXiv preprint arXiv:2310.05963*. 2023 (rev. 2024). DOI: [10.48550/arXiv.2310.05963](https://doi.org/10.48550/arXiv.2310.05963).
- **[23]** Rasp S., Hoyer S., Merose A., Langmore I., Battaglia P., Russell T., Sanchez-Gonzalez A., Yang V., Carver R., Agrawal S. et al. WeatherBench 2: A Benchmark for the Next Generation of Data-Driven Global Weather Models // *Journal of Advances in Modeling Earth Systems*. 2024. Vol. 16, No. 6. Art. e2023MS004019. DOI: [10.1029/2023MS004019](https://doi.org/10.1029/2023MS004019).

### Критические обзоры 2024–2025

- **[24]** Grossmann T. G., Komorowska U. J., Latz J., Schönlieb C.-B. Can physics-informed neural networks beat the finite element method? // *IMA Journal of Applied Mathematics*. 2024. Vol. 89, No. 1. P. 143–174. DOI: [10.1093/imamat/hxae011](https://doi.org/10.1093/imamat/hxae011).
- **[25]** McGreivy N., Hakim A. Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations // *Nature Machine Intelligence*. 2024. Vol. 6, No. 10. P. 1256–1269. DOI: [10.1038/s42256-024-00897-5](https://doi.org/10.1038/s42256-024-00897-5).
- **[26]** Toscano J. D., Oommen V., Varghese A. J., Zou Z., Ahmadi N. et al. From PINNs to PIKANs: recent advances in physics-informed machine learning // *Machine Learning for Computational Science and Engineering*. 2025. Vol. 1, No. 1. Art. 15. DOI: [10.1007/s44379-025-00015-1](https://doi.org/10.1007/s44379-025-00015-1).
