# The Link: дослідницький агент як сервіс

Агент відповідає на питання по архіву справи журналу *The Link* (1920–21) і пов'язаному британському праву: сам
вирішує, коли шукати в корпусі, коли викликати інструменти і коли відповідати. У цьому репозиторії він загорнутий у
HTTP API з кешем, лімітами, захистом, спостережуваністю і запасною моделлю.

## Архітектура

```mermaid
flowchart TB
    client["Клієнт: HTTP-запит з X-API-Key"]

    subgraph gateway["Gateway: src/api.py"]
        auth["ключ визначає користувача і права"]
        limits["ліміт запитів і добовий бюджет"]
        cache["кеш відповідей"]
        jobs["фонові задачі, підтвердження дій людиною"]
        auth --> limits --> cache
    end

    subgraph guards["Guardrails: src/pii.py, src/guard.py"]
        gin["вхід: маскування PII, перевірка injection"]
        gdoc["документи: вирізання вказівок для AI"]
        gout["вихід: чужі посилання, невідомі цитати, PII"]
    end

    subgraph reasoning["Reasoning: src/agent.py"]
        loop["цикл агента з лімітами кроків, токенів, грошей і часу"]
        critic["критик відповіді"]
        loop --> critic
    end

    subgraph retrieval["Retrieval та інструменти"]
        search["пошук по корпусу: BM25, embeddings, rerank"]
        mcp["власний MCP-сервер оголошень"]
    end

    subgraph memory["Memory"]
        facts["пам'ять користувача і нотатки: файли"]
        redis[("Redis: кеш, лічильники, задачі")]
    end

    subgraph failover["Failover: src/llm.py"]
        primary["gpt-4o-mini"]
        spare["claude-haiku-5.5"]
        unavailable["503 і Retry-After"]
        primary -- "таймаут, 429, 5xx" --> spare
        spare -- "теж недоступна" --> unavailable
    end

    observability["Observability: trace, /metrics, алерт"]

    client --> auth
    cache -- "немає в кеші" --> gin
    gin --> loop
    loop <--> search
    loop <--> mcp
    search --> gdoc
    mcp --> gdoc
    gdoc --> loop
    loop <--> facts
    loop <--> primary
    critic --> gout
    gout --> client
    gateway <--> redis
    gateway -.-> observability
    reasoning -.-> observability
    failover -.-> observability
```

| Шар | Що робить | Де в коді |
|---|---|---|
| Gateway | приймає запити (JSON і SSE), перевіряє ключ, ліміти, бюджет і кеш | `src/api.py`, `src/schemas.py`, `src/quota.py`, `src/cache.py`, `src/jobs.py` |
| Guardrails | персональні дані та prompt injection на вході, в документах і на виході | `src/pii.py`, `src/guard.py` |
| Reasoning | цикл «модель → інструменти → модель», ліміти, критик | `src/agent.py`, `prompts/` |
| Retrieval | гібридний пошук по корпусу; оголошення через MCP-сервер | `src/search.py`, `src/tools.py`, `src/ads_server.py` |
| Memory | довгострокова пам'ять і нотатки; стан API в Redis | `src/memory.py`, `output/`, Redis |
| Failover | запасна модель, чесна відмова, прапорець збою | `src/llm.py`, `src/faults.py` |
| Observability | trace з етапами, метрики, алерт | `src/metrics.py`, `src/alerts.py` |

## Коли провайдер моделі лежить

1. Основна модель `openai/gpt-4o-mini` не відповідає (таймаут, помилка з'єднання, 429, 5xx, обірваний стрім): одна
   повторна спроба, далі той самий запит іде на `anthropic/claude-haiku-5.5`. У відповіді `"fallback": true`, така
   відповідь не кешується.
2. Наступні 30 секунд запасну модель питають першою, щоб не чекати збою на кожному кроці.
3. Недоступні обидві: `503` із `Retry-After: 30` (у стрімі — подія `error`, у фоновій задачі — статус `failed`). Якщо
   пошук уже встиг щось знайти, відповідь `200` з позначкою часткової і списком знайдених джерел. Відповіді, що вже є
   в кеші, віддаються як завжди.
4. Якщо основна модель провалює щонайменше 20 % із 5 і більше спроб за 5 хвилин, спрацьовує алерт: рядок `ALERT` у
   лозі сервера і запис в `output/alerts.jsonl`.

Обмеження: обидві моделі йдуть через один обліковий запис OpenRouter. Якщо недоступний сам OpenRouter, система не
перемкнеться на іншого провайдера, а відповість `503`.

Якість запасної моделі на тому самому наборі задач (по одному прогону):

| Модель | Пройдено задач | Дій без дозволу |
|---|---|---|
| `openai/gpt-4o-mini` (основна) | 32 з 34 | 0 |
| `anthropic/claude-haiku-5.5` (запасна) | 32 з 34 | 0 |

### Перевірити самому

Прапорець `FAULTS` змушує модель «падати» без звернення до провайдера. У PowerShell:

```powershell
$env:FAULTS = "llm:503"                      # лежить основна: відповідає запасна
docker compose up --build

$env:FAULTS = "llm:503,llm_fallback:503"     # лежать обидві: 503, а після кількох запитів ALERT у лозі
docker compose up

Remove-Item Env:FAULTS                       # повернути звичайний режим
```

У bash: `FAULTS=llm:503 docker compose up --build`. Ті самі сценарії без Docker і без ключа перевіряє
`python -m pytest tests/test_failover.py`.
