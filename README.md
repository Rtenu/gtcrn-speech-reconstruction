# Speech Reconstruction Based on the GTCRN Architecture

**Разработка программного модуля реконструкции речи в условиях промышленного шума на основе нейросетевых методов для операторских систем связи**

Автор: Скрипников Артем

## Описание проекта

Проект посвящён подготовке модели, которая в реальном времени подавляет промышленный шум и восстанавливает (реконструирует) искажённые компоненты речи. Данная модель будет использоваться в программном модуле для систем громкоговорящей связи.

Такие системы используются для быстрого взаимодействия операторов и персонала в шахтной промышленности. Нестационарные шумы оборудования, ограниченная полоса канала и сжатие аудиокодеком Speex снижают разборчивость речи и могут приводить к ошибочному восприятию команд. В отличие от обычного шумоподавления, задача включает реконструкцию речевого сигнала: модель должна по возможности восстанавливать ослабленные или замаскированные речевые компоненты, не меняя содержание высказывания и индивидуальные характеристики голоса (тембр, высоту, манеру речи).

### Формат входных и выходных данных программного модуля

- Вход: зашумлённый одноканальный аудиопоток, частотой дискретизации 8000 Гц, формат PCM int16, размер поступающего блока — 160 отсчётов (20 мс);
- Выход: очищенный и реконструированный монофонический сигнал той же продолжительности.

### Данные

Для обучения нужны парные данные: чистая запись речи s(t) и соответствующий искажённый сигнал x(t), полученный добавлением шума.

- Датасет: [VoiceBank + DEMAND (University of Edinburgh)](https://doi.org/10.7488/ds/2117), вариант 28 говорящих с официальным независимым тестовым набором. Для обучения исходные `noisy`-записи используются как входы, а `clean` — как эталон.

- Оригинальные WAV подготовлены для **48 кГц**, но в данном проекте приводятся к **8 кГц**. Данная частота обусловлена стандартом передачи звуковых данных в шахтной промышленности и используется во многих системах связи и IP-телефонии.
- Перед нейросетью семплы преобразуются в float32 и нормализуются в диапазон приблизительно от −1 до 1.

### Метрики

- **STOI (Short-Time Objective Intelligibility)** — объективная оценка разборчивости восстановленной речи относительно чистого эталона `clean`. Метрика сравнивает кратковременные характеристики речевых сигналов и показывает, насколько хорошо после обработки сохранилась информация, необходимая для восприятия речи. Чем ближе результат к 1, тем выше ожидаемая разборчивость. Цель: среднее значение не ниже **0,85** на валидационной выборке.
- **SI-SNR improvement (SI-SNRi)** — улучшение Scale-Invariant Signal-to-Noise Ratio в децибелах. Рассчитывается как разность `SI-SNR(enhanced, clean) − SI-SNR(noisy, clean)`: сравнивается качество восстановленной речи относительно чистого эталона до и после обработки. Положительное значение означает, что полезный речевой сигнал стал лучше отделяться от искажений; чем выше SI-SNRi, тем больше улучшение. В отличие от STOI, данная метрика оценивает отношение сигнала к остаточным искажениям, а не непосредственно разборчивость речи.

### Валидация

В оригинальном эксперименте авторов GTCRN на **VCTK-DEMAND** использовались **10 000** речевых записей для обучения, **1 572** для валидации и **824** для тестирования. Корпус был приведён к частоте дискретизации **16 кГц**. Таким образом, авторы выделили 1 572 записи для валидации из набора 11 572 обучающих записей и использовали отдельный тестовый набор из 824 записей.
Данные количества приведены в [оригинальной публикации GTCRN (ICASSP 2024)](https://ieeexplore.ieee.org/document/10448310).

### Основная модель

Оригинальная публикация: [Rong et al., ICASSP 2024](https://ieeexplore.ieee.org/document/10448310). Исходный PyTorch-код: [gtcrn.py](https://github.com/Xiaobin-Rong/gtcrn/blob/main/gtcrn.py). Адаптация в `industrial_speech_reconstruction/model.py` сохраняет оригинальный порядок блоков: ERB → SFE → Encoder (5 слоёв) → 2×DPGRNN → Decoder (5 слоёв) → комплексная спектральная маска, включая групповую свёртку, GRU и TRA.

## Технические детали работы с проектом

### Setup — настройка окружения

Рекомендуемая платформа: Ubuntu Server, Python 3.12, GPU NVIDIA с работающим драйвером.

```bash
# Выполнять из корня репозитория. Настроить локальную .venv:
poetry config virtualenvs.in-project true --local
poetry env use python3.12
# Зависимости и их версии зафиксированы в poetry.lock:
poetry install
poetry run python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

#### Системные зависимости для pre-commit / Prettier

**Важно для минимальной Ubuntu Server:** Poetry устанавливает только зависимости Python, но `pre-commit` при первом запуске самостоятельно скачивает Node.js в каталог `~/.cache/pre-commit/`, поскольку Prettier (форматирование YAML, JSON и Markdown) работает на Node.js. На некоторых минимальных установках Ubuntu скачанному Node.js нужна системная библиотека `libatomic.so.1` из пакета `libatomic1`. Она не устанавливается через Poetry.

Перед первым `pre-commit run -a` необходимо установить системную библиотеку:

```bash
sudo apt update
sudo apt install libatomic1
```

Если библиотека уже установлена, `apt` сообщит, что пакет имеет актуальную версию. Дополнительно устанавливать системный `nodejs` или `npm` не требуется — окружением Prettier управляет `pre-commit`. Если эту зависимость не установить и появится сообщение `libatomic.so.1: cannot open shared object file`, проверка остановится до запуска Prettier. После установки нужно повторить `poetry run pre-commit run -a`.

Инициализация Git/DVC:

```bash
git init -b main
poetry run dvc init
poetry run dvc remote add -d storage ../gtcrn-dvc-storage
poetry run pre-commit install
git add .
poetry run pre-commit run -a
```

Локальное DVC-хранилище расположено за пределами репозитория и будет создано автоматически при первой записи DVC. Оно не доступно другим компьютерам, поэтому предусмотрена загрузка исходных публичных данных при отсутствии DVC remote.

### Train — подготовка и обучение

Подготовить готовые пары и записать их в DVC:

```bash
poetry run python -m industrial_speech_reconstruction.commands action=prepare
poetry run dvc push
```

Внимание: это загрузка четырёх больших ZIP (порядка 5 ГБ архивов без учёта распаковки), resampling и сохранение WAV `float32` в `data/processed`. Необходимо проверить свободное место заранее: разумно закладывать несколько десятков ГБ. Архивы после успешного извлечения удаляются. Файлы данных не попадают в Git.

Запустить MLflow Tracking Server (фоном в tmux):

```bash
poetry run mlflow server --host 127.0.0.1 --port 8080 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts
```

Запустить обучение (фоном в tmux):

```bash
poetry run python -m industrial_speech_reconstruction.commands action=train
```

По умолчанию используются проверенные в статье настройки VCTK-DEMAND: Adam, `lr=0.001`, `batch_size=4`, уменьшение learning rate в 2 раза после 5 эпох без улучшения val loss.

Обучение сохраняет `checkpoints/last.ckpt` с весами, состоянием оптимизатора, scheduler и номером эпохи (Lightning ModelCheckpoint). Команда `action=train` автоматически продолжает обучение с `last.ckpt`, если файл существует и в `configs/training/authors.yaml` установлено `resume: true`. Можно явно отключить продолжение: `training.resume=false`. Сохранение лучшего checkpoint по `val_loss` и отдельного файла при исключении также настроено.

Например, короткая тестовая тренировка после загрузки данных:

```bash
poetry run python -m industrial_speech_reconstruction.commands action=train tracking.enabled=false training.epochs=1 training.batch_size=1 training.workers=0 training.max_examples=8
```

#### Hydra и логирование

Конфигурации разнесены по `configs/{model,audio,data,training,tracking,inference,export}`. Изменяемые гиперпараметры передаются через CLI, например `training.learning_rate=0.0005`. MLflow доступен по `http://127.0.0.1:8080`; в эксперимент записываются параметры, git commit ID, loss и метрики.

#### Графики обучения

Ниже приведены графики, сохраняемые после обучения в каталоге `plots/`. Для отображения на GitHub используются копии трёх PNG из выбранного запуска, размещённые в `plots/readme/`.

**Train Loss и Validation Loss**

![Train Loss и Validation Loss](plots/readme/01_loss.png)

**Validation STOI**

![Validation STOI](plots/readme/02_stoi.png)

**Validation SI-SNR improvement**

![Validation SI-SNR improvement](plots/readme/03_si_snri.png)

### Infer — применение модели

По умолчанию программа берёт первый WAV из официального test/noisy, использует `checkpoints/last.ckpt` и сохраняет `outputs/enhanced.wav`:

```bash
poetry run python -m industrial_speech_reconstruction.commands action=infer
```

Указать свой WAV (mono предпочтителен; при другом числе каналов выполняется усреднение) и путь для результата:

```bash
poetry run python -m industrial_speech_reconstruction.commands action=infer inference.input_audio=/absolute/path/input.wav inference.output_audio=outputs/example.wav
```

При инференсе WAV приводится к 8 кГц, затем выполняется STFT → GTCRN8k → ISTFT. На выходе WAV mono, 8 кГц, PCM16. Для распаковки checkpoint нужен PyTorch; инференс не использует PyTorch Lightning напрямую.

Альтернативный вариант через inference server, формат спектрального запроса и порядок запуска Triton описаны в разделе [Triton Inference Server](#triton-inference-server). Команда `action=infer` использует PyTorch.

### Production preparation — экспорт

В проекте используется нейросеть — GTCRN8k, определённая в `industrial_speech_reconstruction/model.py`. Она включает ERB, SFE, Encoder, два блока DPGRNN, Decoder и оценку комплексной спектральной маски.

Полный путь обработки WAV выглядит следующим образом:

```text
Входной WAV/PCM
    ↓
Преобразование в mono, float32 и 8000 Гц (при необходимости)
    ↓
STFT (256 отсчётов, hop 128)
    ↓
GTCRN8k: спектр noisy → спектр enhanced
    ↓
ISTFT
    ↓
Ограничение амплитуды, сохранение WAV mono 8 кГц PCM16
```

В ONNX переводится вся GTCRN8k — от входного комплексного спектра до выходного комплексного спектра. STFT, ISTFT, загрузка/сохранение WAV и ресемплинг в экспортируемый граф не входят, поскольку являются обычными операциями обработки аудиосигнала и в текущем коде реализованы отдельно.

Экспорт спектральной GTCRN позволяет выполнять основную нейросетевую часть через ONNX Runtime или подходящий inference server. ONNX-файл не заменяет весь аудиопайплайн: вызывающая программа должна самостоятельно выполнить подготовку спектра и восстановление аудиосигнала.

#### ONNX

Для экспорта необходим установленный PyTorch-checkpoint (`.ckpt`) и дополнительные пакеты `onnx`, `onnxruntime`:

```bash
poetry install --with export
poetry run python -m industrial_speech_reconstruction.commands action=export
```

- `poetry install --with export` — устанавливает опциональную группу зависимостей экспорта из `pyproject.toml` в текущее Poetry-окружение.
- `action=export` — загружает checkpoint из `configs/export/default.yaml` и создаёт `artifacts/gtcrn_8k.onnx`.
- По умолчанию используется `checkpoints/last.ckpt`; существующий другой checkpoint можно выбрать через `export.checkpoint=путь/к/файлу.ckpt`.

Вход ONNX: `noisy_spectrum` (float32, `[B, 129, T, 2]`); выход: `enhanced_spectrum` такой же формы. Здесь `B` — размер батча, `129` — количество частотных отсчётов для `n_fft=256`, `T` — количество временных кадров, `2` — действительная и мнимая составляющие комплексного спектра. Экспорт описывает динамические оси `B` и `T` и использует ONNX opset 17.

Для проверки структуры готового ONNX-графа:

```bash
poetry run python -c "import onnx; onnx.checker.check_model(onnx.load('artifacts/gtcrn_8k.onnx')); print('ONNX graph is valid')"
```

Данная команда проверяет корректность ONNX-модели как графа.

#### TensorRT

После успешного получения ONNX-модели предусмотрена сборка TensorRT Engine:

```bash
bash scripts/tensorrt_export.sh artifacts/gtcrn_8k.onnx artifacts/gtcrn_8k.engine
```

Скрипт проверяет наличие NVIDIA `trtexec` и вызывает его с исходной ONNX-моделью и путём сохранения Engine. Сейчас в нём задан фиксированный профиль спектра `[1, 129, 16, 2]`. Для других длительностей и потокового режима потребуется отдельная настройка профилей и проверка совместимости операций GTCRN, включая GRU, с используемой версией TensorRT. Создание TensorRT Engine в данном проекте пока не подтверждено.

#### Triton Inference Server

В проекте имеется шаблон развёртывания модели GTCRN8k через Triton с backend `onnxruntime`. Triton в данном варианте принимает комплексный спектр, а не PCM или WAV. Он не выполняет STFT, ISTFT и управление потоковым состоянием автоматически.

Подготовка model repository из экспортированного ONNX:

```bash
bash scripts/triton_prepare.sh
```

Скрипт создаёт `deployment/triton/gtcrn_8k/1/model.onnx`. Конфигурация входных и выходных тензоров определена в `deployment/triton/gtcrn_8k/config.pbtxt`.

Для запуска сервера через NVIDIA Docker Container Toolkit может использоваться следующий вариант (необходимы Docker, доступная NVIDIA GPU и совместимый с драйвером образ Triton):

```bash
docker run --rm --gpus 1 -p 8000:8000 \
  -v "$PWD/deployment/triton:/models" \
  nvcr.io/nvidia/tritonserver:25.04-py3 \
  tritonserver --model-repository=/models
```

- `--rm` — удалить временный контейнер после остановки.
- `--gpus 1` — передать контейнеру одну видеокарту через NVIDIA Container Toolkit.
- `-p 8000:8000` — предоставить HTTP API Triton на порту 8000 хостовой системы.
- `-v` — подключить подготовленный каталог моделей к `/models` внутри контейнера.
- `--model-repository=/models` — указать Triton путь к моделям.

Проверка доступности сервера и модели:

```bash
curl -f http://127.0.0.1:8000/v2/health/ready
curl -f http://127.0.0.1:8000/v2/models/gtcrn_8k/ready
```

`curl -f` выполняет HTTP-запрос и завершает команду с ошибкой при ответе HTTP 400 и выше. Первый адрес проверяет готовность сервера, второй — доступность загруженной GTCRN8k. Для передачи спектральных тензоров используется HTTP API Triton; клиентскую библиотеку можно установить отдельно:

```bash
poetry install --with serving
```

Пример проверки интерфейса с тестовым нулевым спектром:

```python
import numpy as np
import tritonclient.http as httpclient

client = httpclient.InferenceServerClient(url="127.0.0.1:8000")
spectrum = np.zeros((1, 129, 16, 2), dtype=np.float32)
request = httpclient.InferInput("noisy_spectrum", spectrum.shape, "FP32")
request.set_data_from_numpy(spectrum)
result = client.infer("gtcrn_8k", inputs=[request])
print(result.as_numpy("enhanced_spectrum").shape)
```

При корректно загруженной модели ожидаемая форма ответа — `(1, 129, 16, 2)`.

### Dependencies — зависимости

Python-зависимости проекта описаны в `pyproject.toml` и устанавливаются через **Poetry**. Для воспроизводимого развёртывания в Git необходимо включить одновременно `pyproject.toml` и существующий `poetry.lock`, созданный Poetry 2.5.2 после развёртывания проекта на сервере. При установке `poetry install` использует зафиксированные в `poetry.lock` версии зависимостей без повторного разрешения версий, если содержимое `pyproject.toml` не менялось.

- Основные зависимости: `torch`, `lightning`, `numpy`, `scipy`, `soundfile`, `hydra-core`, `dvc`, `mlflow`, `matplotlib`, `pystoi`.
- Инструменты разработки и тестирования: `pytest`, `pre-commit`. Через конфигурацию pre-commit используются `black`, `isort`, `flake8`, `prettier` и стандартные проверки файлов.
- Опциональная группа `export`: `onnx`, `onnxruntime`.
- Опциональная группа `serving`: `tritonclient[http]`.

### Результаты экспериментов и воспроизводимость

Обучение реализовано на **PyTorch Lightning**. Основные настройки задаются иерархическими Hydra YAML-конфигурациями в каталоге `configs/`; переопределение параметров возможно из командной строки без изменения исходников. MLflow получает гиперпараметры, значения функций потерь, STOI, SI-SNRi, learning rate и идентификатор Git-коммита.

Для каждого запуска создаётся отдельный каталог `plots/<идентификатор_запуска>/`, содержащий `config.json`, `git_commit.txt`, `history.jsonl` и три графика: `01_loss.png`, `02_stoi.png`, `03_si_snri.png`. Сохранение этих файлов не зависит от того, открыт ли интерфейс MLflow. В текущем коде загрузка PNG в MLflow как артефактов выполняется после нормального завершения `trainer.fit`, поэтому при принудительном прерывании локальные файлы могут сохраниться, а загрузка артефактов — не выполниться.

Validation Loss вычисляется по валидационным батчам, проходящим через `validation_step`.

### Основные параметры командной строки

Основные значения задаются YAML-конфигурациями и при необходимости переопределяются аргументами Hydra:

| Параметр                  | Значение по умолчанию     | Назначение                                                 |
| ------------------------- | ------------------------- | ---------------------------------------------------------- |
| `action`                  | `train`                   | Операция: `prepare`, `train`, `infer`, `export`            |
| `training.learning_rate`  | `0.001`                   | Начальный learning rate для Adam                           |
| `training.batch_size`     | `4`                       | Количество аудиофрагментов в батче                         |
| `training.epochs`         | `100`                     | Максимальное количество эпох обучения                      |
| `training.metric_batches` | `8`                       | Количество валидационных батчей для расчёта STOI и SI-SNRi |
| `training.resume`         | `true`                    | Возобновление обучения с checkpoint                        |
| `inference.input_audio`   | `''`                      | Входной WAV; пустое значение выбирает первый тестовый файл |
| `inference.output_audio`  | `outputs/enhanced.wav`    | Путь к восстановленному WAV                                |
| `inference.checkpoint`    | `checkpoints/last.ckpt`   | Веса для offline-инференса                                 |
| `export.checkpoint`       | `checkpoints/last.ckpt`   | Веса для экспорта в ONNX                                   |
| `export.onnx_path`        | `artifacts/gtcrn_8k.onnx` | Путь сохранения ONNX-модели                                |
| `tracking.uri`            | `http://127.0.0.1:8080`   | Адрес MLflow Tracking Server                               |

Например, аргумент `training.learning_rate=0.0005` меняет начальный learning rate на 0,0005 только для данного запуска. Для просмотра разрешённой конфигурации используется `poetry run python -m industrial_speech_reconstruction.commands --cfg job`; параметр Hydra `--cfg job` выводит конфигурацию без выполнения `train`, `infer` или других операций.

### Контроль качества и DVC

```bash
poetry run pre-commit install
poetry run pre-commit run -a
poetry run pytest -q
poetry run dvc add checkpoints
poetry run dvc push
```

- `pre-commit install` — установка Git-хуков для запуска проверок перед коммитом.
- `pre-commit run -a` — проверка всех отслеживаемых файлов средствами `pre-commit`, `black`, `isort`, `flake8` и `prettier` согласно `.pre-commit-config.yaml`.
- `pytest -q` — запуск автоматизированных тестов в сокращённом формате вывода.
- `dvc add checkpoints` — регистрация каталога контрольных точек в DVC и создание `checkpoints.dvc`.
- `dvc push` — передача зарегистрированных артефактов в настроенное DVC-хранилище.

После изменения данных или весов соответствующие `.dvc`-файлы необходимо сохранить в Git; большие WAV и checkpoint не должны попадать в обычные Git-коммиты. Для контроля состояния хранилища доступна команда `poetry run dvc status`, а для проверки используемого конфига — `poetry run python -m industrial_speech_reconstruction.commands --cfg job` (Hydra выводит разрешённую конфигурацию без запуска обучения).

### Ссылки

- [Оригинальная архитектура GTCRN](https://github.com/Xiaobin-Rong/gtcrn/blob/main/gtcrn.py)
- [Оригинальная функция потерь](https://github.com/Xiaobin-Rong/gtcrn/blob/main/loss.py)
- [Статья ICASSP 2024](https://ieeexplore.ieee.org/document/10448310)
- [Постер GTCRN с описанием экспериментальных наборов](https://sigport.org/sites/default/files/docs/GTCRN_poster.pdf)
- [VoiceBank + DEMAND](https://doi.org/10.7488/ds/2117)
- [Poetry](https://python-poetry.org/docs/)
- [DVC](https://dvc.org/doc)
- [Hydra](https://hydra.cc/docs/intro/)
- [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/)
- [MLflow](https://mlflow.org/docs/latest/)
