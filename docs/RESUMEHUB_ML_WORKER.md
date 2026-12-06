# ResumeHub ↔ ML Core: рабочий протокол и запуск consumer

Основа интеграции — ветка `dev` репозитория
[`gonnem2/PP-AUT-2026-API`](https://github.com/gonnem2/PP-AUT-2026-API/tree/dev):
`src/common/broker.py`, `src/common/worker.py`,
`src/projects/schemas.py`, `src/projects/service.py`.

## Обязанности и границы

**Backend отвечает:** FastAPI, пользователь/авторизация/ownership, выбор 1–20
проектов, закрепление точных GitHub commit SHA, создание idempotent job и
`request_id`, PostgreSQL outbox, RabbitMQ publish, ожидание результата,
предотвращение stale/superseded отчётов, хранение пользовательского контекста
и PDF, показ статуса. Эту инфраструктуру ML не дублирует.

**ML Core отвечает:** принимать задание из существующей RabbitMQ,
запускать `run_pipeline` для указанных SHA (не брать новый HEAD), сохранять
каждый `RepoAnalysis` немедленно по окончании репозитория, повторно использовать
структурированный кэш, собирать `CandidateProfile`, `ResumeDocument`,
отправлять типизированный результат и метаданные по всем репозиториям.
User-declared `declared_role` — декларация кандидата, не доказанный
источником факт, поэтому не выдаётся за evidence.

**Frontend:** status polling существующего `/api/v1/github/report-jobs/{job_id}`,
открытие сформированного черновика, ручное редактирование и экспорт PDF
через backend. Browser напрямую к RabbitMQ/LLM не подключается.

## Топология RabbitMQ

| Назначение | Значение |
| --- | --- |
| exchange | `resumehub.ml` (direct/durable) |
| очередь заданий | `resumehub.ml.requests` (durable) |
| очередь ответов | `resumehub.ml.results` (durable) |
| очередь прогресса | `resumehub.ml.progress` (durable) |
| некорректные сообщения | `resumehub.ml.invalid-results` |
| routing request | `github.report.requested` |
| routing success | `github.report.completed` |
| routing failure | `github.report.failed` |
| routing progress | `github.report.progress` |
| свойства | persistent message, publisher confirm, `message_id`, `correlation_id=job_id` |
| parallelism | QoS prefetch=1, один GPU-bound job на worker |

ML Worker подтверждает входящую доставку **только после publisher confirm**
события ответа. Некорректные входные сообщения попадают в существующую
`*.invalid-results` через отдельный обмен `resumehub.ml.dlx`.
Содержимое сообщения не копируется в DLQ — сохраняются лишь причина,
размер и SHA256 (в теле могут быть пользовательские данные).

## Обновление контракта: schema_version = 2

Backend поддерживает v2 через `REPORT_PROTOCOL_VERSION=2` в
`github-report-worker`. Compose-надстройка ML выставляет этот параметр.
При отдельном запуске задайте его в окружении воркера бэкенда.

Единственный источник истины по схеме:
[`worker_contracts.py`](../src/github2cv_ml/worker_contracts.py),
`MLJobRequest`, `MLJobProgress`, `MLJobResult`, `MLRepositoryResult`.

Пример request (строковые значения SHA/контекста — пример, не актуальный коммит):

```json
{
  "schema_version": 2,
  "type": "github.report.requested",
  "message_id": "22222222-2222-4222-8222-222222222222",
  "job_id": "11111111-1111-4111-8111-111111111111",
  "input_revision": 1,
  "candidate": {
    "github_login": "developer",
    "display_name": null
  },
  "repositories": [
    {
      "repo_id": "123456789",
      "repository_url": "https://github.com/example/repository",
      "commit_sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "context_hash": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
      "declared_role": null,
      "started_at": null,
      "ended_at": null
    }
  ],
  "options": {
    "max_steps": 28,
    "max_reads": 12,
    "min_planned_reads": 8,
    "max_skills": 20,
    "max_input_chars": 20000,
    "force_refresh": false
  }
}
```

### Промежуточный прогресс

ML публикует JSON-события в `resumehub.ml.progress` по мере выполнения
задания. Текст `message` на английском. Машинные поля передают этап,
число обработанных репозиториев и общий размер задания.

```json
{
  "schema_version": 2,
  "type": "github.report.progress",
  "message_id": "33333333-3333-4333-8333-333333333333",
  "request_message_id": "22222222-2222-4222-8222-222222222222",
  "job_id": "11111111-1111-4111-8111-111111111111",
  "input_revision": 1,
  "attempt": 1,
  "sequence": 7,
  "stage": "repository_processed",
  "message": "Processed 2/3 repositories.",
  "processed_repositories": 2,
  "total_repositories": 3,
  "repo_id": "123456789"
}
```

| `stage` | Когда приходит |
| --- | --- |
| `checking_cache` | Перед проверкой кэша |
| `collecting_repository` | Перед загрузкой метаданных и снимка репозитория с GitHub |
| `analyzing_repository` | Перед анализом исходников |
| `repository_processed` | После обработки репозитория или использования найденных записей из кэша |
| `building_profile` | Перед сборкой профиля |
| `generating_resume` | Перед генерацией резюме |

`processed_repositories` учитывает результаты из кэша и репозитории,
обработка которых завершилась ошибкой. У агрегированных событий
`repo_id` равен `null`. Итог каждого репозитория приходит в финальном ответе.

Для показа в API бэкенд читает очередь прогресса отдельным обработчиком.
Сверяйте `job_id`, `request_message_id` и `input_revision` с активным
заданием. Сохраняйте последнее состояние по паре `(attempt, sequence)`,
пропускайте дубли и обновления после терминального результата. При новой
попытке `attempt` растёт, а `sequence` начинается с 1.

Прогресс хранится в очереди до пяти минут и публикуется по возможности.
Сбой отправки прогресса допускает завершение задания. Источником финального
статуса остаётся событие в `resumehub.ml.results`.

### Финальный ответ

AMQP `content_type` равен `application/json`. В теле передаются
вложенные JSON-объекты `resume`, `profile` и `repositories[].analysis`.
Подробности повторных попыток модели (`correction_events`) сохраняются
в SQLite и локальных артефактах. JSON для строгого `CoreResultV2`
передаёт итоговые предупреждения в `warnings`.

- `schema_version: 2`, `type: github.report.completed | github.report.failed`;
- `job_id`, `request_message_id`, `message_id` (детерминированный UUID
  ответа для дедупликации), `input_revision`, `status: completed|partial|failed`;
- **ровно один `MLRepositoryResult` на каждый входной проект:** прежние
  `repo_id/commit_sha/context_hash`, `status`, `cache_hit`,
  `analysis` (структурированный `RepoAnalysis` либо null), `problems`;
- если CV сформировано: `profile: CandidateProfile` и
  `resume: ResumeDocument` (оба с `evidence_ids/claim_ids`);
- `warnings`, `problems`, `error`. Для терминального failure
  `resume=null`, но результаты репозиториев могут сохраниться.

Для структурированного результата в API/хранилище бэкенду следует брать
`resume`, `profile` и `repositories[].analysis` из `CoreResultV2`.
Текущий бэкендовый адаптер `report_from_v2` формирует `report_text` из этих
данных для старого интерфейса. При `status=partial` доступный CV можно
показывать вместе с итогами отдельных репозиториев. Сверяйте ID, SHA,
`context_hash` и `input_revision` с исходным запросом.

**Важно:** backend должен преобразовывать `ResumeDocument` в свой
`src/resume/schemas.py:Content` с сохранением `claim_ids` в отдельном
аудируемом объекте. Не перезаписывать контакты, образование или
описанный пользователем опыт. Кандидат подтверждает/редактирует черновик.

## Кэш и повторные доставки

Модуль `worker_store.py` создаёт SQLite БД (для MVP один ML consumer и
постоянный Docker volume) с двумя независимыми таблицами:

1. `analyses`: `SHA256(repo + commit_sha + analyzer_revision +
   model_id + max_steps/max_reads/min_planned_reads)` → полный `RepoAnalysis`.
   Сохраняется **сразу после обработки каждого репозитория**.
   `declared_role`/имя пользователя **не входят** в технический ключ.
   Не восстанавливать evidence из старого текстового `cached_report`;
   если структурированного анализа нет, анализировать закреплённый SHA.
2. `messages`: входной `message_id` + хэш всего payload + lease + статус
   + готовый `MLJobResult` и число попыток. Число попыток служит
   **fencing token (монотонным поколением захвата)**. При каждом повторном
   захвате после истечения lease оно увеличивается; `save_result`,
   `renew`, `release` и `attempt_count` обязаны предъявить тот же token
   и действующий срок lease. Операции старого обработчика отклоняются SQLite
   по условию `WHERE attempts=? AND lease_until>now`, даже если новый
   обработчик уже начал работу. Повтор готового сообщения публикует
   сохранённый ответ без нового вызова Qwen. Повтор `message_id` с иным
   payload отвергается.

Одна задача запускает **свежие репозитории** через `run_pipeline`, а
кэшированные `RepoAnalysis` подставляет напрямую. Profile Builder и CV
Writer пересоздаются для выбранного пользователя и набора проектов.
`force_refresh` позволяет игнорировать технический кэш. Смена commit SHA,
версии анализатора/модели или бюджета инвалидирует запись.

**Ограничение:** SQLite находится на ML worker volume. При запуске нескольких
ML-воркеров на разных машинах локальный кэш и inbox не будут общими.
Перед горизонтальным масштабированием перенести их в общий PostgreSQL
и object storage (или отдельный API хранения), не раздавать один SQLite
файл по NFS. Backend может сохранять полученные `RepoAnalysis` отдельно,
но в v2 пока не предусмотрен отдельный URL для их повторной загрузки.

## Обработка сбоев

- Сбой отдельного GitHub репозитория → `MLRepositoryResult.status=failed`,
  остальные продолжают анализироваться. Если из оставшихся данных собралось
  CV, итог `completed` с `status=partial`.
- Нет evidence или Profile/Writer не смогли сформировать CV → `failed`;
  в `repositories[].analysis` могут находиться сохранённые результаты.
- Внутренняя ошибка worker → до **3 persisted attempts** с паузой между
  requeue. Затем детерминированный `failed` event, а не бесконечный poison-loop.
- Брокер временно не подтверждает публикацию → `nack(requeue=true)`,
  при повторе извлекается уже готовый результат из inbox; новые
  GitHub/LLM-запросы не выполняются.
- Если процесс умер без ACK, после истечения lease (180 сек) задача
  может быть захвачена заново. Во время вычислений **worker-owned**
  heartbeat с тем же fencing token продлевает lease каждые 30 сек.
  Истёкший или отобранный lease нельзя продлить, сбросить или использовать
  для публикации готового результата; исходное AMQP сообщение можно
  повторно доставить, и следующий обработчик проверит inbox.
- Размер ответа ограничен `ML_MESSAGE_BYTES` (по умолчанию **4 MB**).
  Если полный ответ не помещается, формируется сокращённый `failed` event.
  **Он тоже может не вместиться** при малом лимите и большом количестве
  репозиториев. В таком случае на границе публикации worker отправляет
  ограниченное диагностическое событие `oversized_response` в DLQ и
  ACK-ает исходный запрос **только после publisher confirm DLQ**.
  Это терминальный сбой, **не бесконечный nack/requeue**: у backend нет
  `github.report.failed` для этого job и его статус должен дойти до
  существующего timeout. DLQ требует мониторинга/ручного вмешательства.
  Отдельные `RepoAnalysis` останутся в локальном кэше.
- Прежний backend expiry `report_result_timeout=1800` секунд может быть
  мал для 20 крупных репозиториев на одной GPU. Нужно согласовать лимит
  числа проектов на запрос и таймауты; это отдельный эксплуатационный
  предел, а не гарантия скорости обработки.

Нет обещания «exactly once»: используется **at-least-once** +
идемпотентность. Публикация ответа происходит после его записи в
inbox. Backend ACK ответа только после DB commit (уже реализовано).

## Развёртывание

```bash
pip install -e ".[worker]"
python -m github2cv_ml.rabbitmq_worker \
  --store ./results/ml-worker.sqlite3 \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen-3.5
```

Ожидаемые переменные окружения:
`RABBITMQ_URL`, `ML_EXCHANGE`, `ML_REQUEST_QUEUE`, `ML_RESULT_QUEUE`,
`ML_PROGRESS_QUEUE`, `ML_PROGRESS_KEY`,
`ML_DEAD_LETTER_QUEUE`, `ML_MODEL_BASE_URL`, `ML_MODEL_ID`,
`ML_STORE_PATH`, опциональный `GITHUB_TOKEN`.

Docker worker находится в `deploy/Dockerfile.worker`, пример надстройки
к *backend* `docker-compose.yml` — в `deploy/docker-compose.ml.yml`.
Запуск с локальным llama.cpp вне Docker требует
`host.docker.internal` и явного `--allow-remote-model`;
не открывайте этот endpoint в публичный интернет.

Для очереди запросов выберите один consumer, ML Worker в режиме v2 или
`demo-core` для демонстрации.

## Observability — база под следующий этап

Логи JSON: `job_id`, `message_id`, `status`, `elapsed_seconds`,
`cache_hits/cache_misses`, без кода или токенов. Рекомендуемые
метрики для Prometheus: `ml_jobs_total{status}`,
`ml_job_duration_seconds`, `ml_repo_cache_hits_total`,
`ml_llm_errors_total{stage}`, RabbitMQ backlog и DLQ.
Не использовать `job_id`, `repo_id`, `commit_sha` как labels
(высокая кардинальность). OpenTelemetry и Grafana можно добавить
после реальной интеграции; текущий PR **не выдаёт** logs за готовую
систему Prometheus/Grafana.

## Проверки / границы MVP

- Python unit/E2E tests без GitHub HTTP и без GPU покрывают версионирование,
  pinned SHA, cache hit/miss, дедупликацию, lease/heartbeat, повторную
  сборку CV, частичные ошибки и некорректные payload.
- Первым live integration smoke должен стать реальный RabbitMQ
  `request → ML consumer → completed event → backend DB commit`.
- Затем прогон с настоящим Qwen/Gemma, проверка потери ACK, рестарта
  ML worker и загрузки многих репозиториев.
- ML **не доказывает личный вклад по репозиторию**. `declared_role`
  остаётся декларацией кандидата; evidence/claim ID дают traceability,
  но не гарантируют семантической истинности. Проверка — задача #29.
