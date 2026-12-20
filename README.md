# astra-memory

Ядро памяти для агента Astra. Компактное, скоупированное, без потерь.

## Принципы

- **Ничего не теряется.** Сырые воспоминания не переписываются и не удаляются
  автоматически. Выжимки — производные представления, связанные с источниками
  (`atom_links`), а не замена им.
- **Несколько уровней выжимки.** L0 сырое сообщение → L1 пара «привет/ответ» →
  L2 эпизод → L3 тема → L4 профиль пользователя.
- **Изоляция на выдаче.** Контексты свободные (`personal`, `work`, `stream`,
  `family`, любой свой), чувствительность `normal/private/secret`. Фильтр живёт
  в `RecallPolicy::allows_at` и нигде больше — промпту это не доверяется.
- **Каждый recall учтён.** Токены, кандидаты, задержка, что вернулось; плюс
  отдельный usage-лог по ролям провайдеров.
- **Провайдер любой.** Трейты `LlmProvider` / `EmbeddingProvider` / `TtsProvider`.
  Всё OpenAI-совместимое работает из коробки: Ollama, LM Studio, vLLM,
  llama.cpp server, OpenAI, OpenRouter и т.д. Локально или облако — решает конфиг,
  а не код.

## Структура

```
crates/
  memory-core/   # модель, хранилище, гибридный recall, провайдеры, пайплайн
  memory-cli/    # harness: astra-memory
  memory-mcp/    # MCP-сервер для OpenCode и других хостов: astra-memory-mcp
```

## Что работает сейчас

- SQLite (WAL) + FTS5 BM25 + векторный поиск (brute-force, ANN за тем же API).
- Гибридный recall: BM25 + vector → RRF → фильтр политики (контекст, секретность,
  окно времени) → rerank (важность + новизна + использование, свежесть
  только плюсом) → упаковка в бюджет токенов с покрытием детей саммари.
- Граф памяти: рёбра `similar` между близкими эмбеддингами (`classify`),
  обход в recall (`--graph-hops`, spreading activation с затуханием).
  Политика видимости применяется и к вершинам, найденным через граф.
- Время события отдельно от времени записи (`occurred_at`), парсер дат
  (`2026-12-18`, `7d`, `2w`, `now`), агрегаты по числовым метаданным
  (донаты за неделю, по донорам).
- Дедуп при записи: одинаковый текст в одном контексте не дублируется,
  существующий атом усиливается (контент не переписывается).
- Мультиуровневые атомы и связи `summarizes` между выжимкой и источниками.
- Консолидация: детерминированное планирование групп (обмен / день-эпизод /
  тема), выполнение через LLM-пайплайн, идемпотентность по набору источников,
  бюджеты `--max-groups` / `--budget-tokens`, авто-режим (AFK) с настройками в
  `meta` и журналом `consolidation_log`.
- Инъектируемые часы (`Store::open_with_clock`): тесты путешествуют во времени
  мгновенно; затухания нет, время только фильтрует и даёт малый плюс.
- LLM-пайплайн: `extract` (текст → атомы памяти через строгий JSON) и
  `summarize` (атомы → производная выжимка). Провайдер взаимозаменяем.
- Лог recall и usage-лог (токены in/out по ролям) для инспектора.
- Canary-тесты: секрет не протекает на ограниченную поверхность.

## CLI

```bash
astra-memory --db mem.db init

# запись с датой события и метаданными
astra-memory --db mem.db remember "Иван задонатил 500 рублей" --kind event \
    --context stream --occurred-at "2026-12-17" \
    --meta '{"donation":500,"donor":"ivan"}'

# сколько задонатили за неделю, с разбивкой по людям
astra-memory --db mem.db aggregate --field donation --label donor \
    --contexts stream --from 7d

# recall с окном времени
astra-memory --db mem.db recall "донаты" --from 7d --budget 400 --json

# библиотекарь: молчать / уточнить / утвердить (пороги откалиброваны)
astra-memory --db mem.db brief "где находится Париж"

# граф: классифицировать новизну, связать близкое и обойти граф при recall
astra-memory --db mem.db classify --k 3 --similar 0.70 --refines 0.85 --same-as 0.95
astra-memory --db mem.db recall "донаты" --graph-hops 1

# ассоциативная память: переходы по соседству и активация связанного
astra-memory --db mem.db associate --window 3
astra-memory --db mem.db recall "столица Франции" --assoc-hops 2

# межъязыковые концепты: переводы связываются, но не сливаются
astra-memory --db mem.db concepts --threshold 0.90

# каталог библиотеки: полки, ключевые слова, раскладка
astra-memory --db mem.db facet list
astra-memory --db mem.db facet add music --terms "музык,песн,гитар"
astra-memory --db mem.db facet build
astra-memory --db mem.db facet show 1

# журнал тулзов: сессия, пары вызов-ответ, надёжность
astra-memory --db mem.db session start discord
astra-memory --db mem.db tool log spotify.play '{"track":"x"}' --result "playing" --session 1
astra-memory --db mem.db tool log spotify.play '{"track":"y"}' --error "unknown track" --session 1
astra-memory --db mem.db tool stats
astra-memory --db mem.db tool consolidate   # надёжность тулзов → атомы знания

# предпочтения пользователя: журнал дельт, вес = сумма
astra-memory --db mem.db prefer music rock 1.0
astra-memory --db mem.db prefer music rock 0.5
astra-memory --db mem.db prefers

# книги: epub или текст → чанки без потерь (ни один символ не теряется)
astra-memory --db mem.db ingest docs/book.epub --context books --max-tokens 400
astra-memory --db mem.db ingest docs/book.epub --media-dir ~/.local/share/astra-memory/media

# граф сущностей: каноническое имя, алиасы, упоминания в атомах
astra-memory --db mem.db entity add "Саша" --type person --aliases "саша,сашенька"
astra-memory --db mem.db entity list
astra-memory --db mem.db entity show 1

# выжимка и извлечение через любой OpenAI-совместимый провайдер
astra-memory --db mem.db summarize --ids 1,2,3 --level 1 \
    --provider openai --base-url http://localhost:11434/v1 --model llama3
astra-memory --db mem.db extract --file dialog.txt --context personal \
    --provider openai --base-url http://localhost:11434/v1 --model llama3

astra-memory --db mem.db inspect --limit 20
astra-memory --db mem.db stats
astra-memory --db mem.db links --atom 1
astra-memory --db mem.db explain 1
astra-memory --db mem.db export backup.jsonl
astra-memory --db mem.db plan

# консолидация: план, запуск, авто-режим (AFK) и цикл для демона
astra-memory --db mem.db consolidate --dry-run --gap 10m --level 1
astra-memory --db mem.db consolidate --max-groups 5 --budget-tokens 4000
astra-memory --db mem.db config set consolidate.enabled true
astra-memory --db mem.db config set consolidate.max_groups 5
astra-memory --db mem.db config get consolidate.max_groups
astra-memory --db mem.db consolidate --auto --loop 300
```

API-ключ передаётся только через env (`--api-key-env`, по умолчанию
`ASTRA_API_KEY`), никогда не через командную строку.

## MCP

`crates/memory-mcp` собирает `astra-memory-mcp` — локальный MCP-сервер (stdio)
с инструментами `remember / recall / explain / profile / stats`. Политика
видимости задаётся аргументами сервера, а не моделью: аргументы инструмента
могут только сузить доступ.

```bash
# на телефоне: -j 1, иначе параллельные линковки упираются в память
cargo build -p memory-mcp --release -j 1

opencode mcp add memory -- /root/.local/bin/astra-memory-mcp \
  --db ~/.local/share/astra-memory/memory.db --write-context personal
```

Или вручную в `opencode.json`:

```jsonc
{
  "mcp": {
    "servers": {
      "memory": {
        "type": "local",
        "command": ["astra-memory-mcp", "--db", "memory.db"]
      }
    }
  }
}
```

## Инварианты консолидации

См. `crates/memory-core/src/consolidate.rs`: консолидация только создаёт
производные атомы и связи; сырьё не трогает; время не понижает ранг; удаление —
отдельное явное действие пользователя.

## Аудио

Роли разделены: **TTS** — Астра говорит, **STT** — слушает, **VAD** режет речь,
**speaker embedding** отвечает «кто это сказал».

Локальный стек (провайдеры за трейтами в `voice.rs` / `providers.rs`):

- STT: whisper.cpp (`whisper-rs`) или sherpa-onnx (Zipformer, Vosk).
- VAD: Silero VAD (ONNX) или встроенный в sherpa.
- Speaker ID: WeSpeaker / ECAPA-TDNN эмбеддинги.
- TTS: Piper, Kokoro, XTTS.

Голосовые векторы живут в отдельной таблице `voices` (subject, model,
embedding, samples), усредняются при повторной записи и матчатся по косинусу
с порогом. Это биометрия: она не участвует в recall, не попадает в
stream-контекст, а сырое аудио по умолчанию не сохраняется.

```bash
astra-memory --db mem.db voice enroll --subject twitch:ivan \
    --model wespeaker --embedding '[0.12, -0.4, ...]'
astra-memory --db mem.db voice identify --model wespeaker \
    --embedding '[0.11, -0.38, ...]' --threshold 0.75
astra-memory --db mem.db voice list
```

## Дальше

Полный план и фазы: [`docs/plan.md`](docs/plan.md). Ближайшее:

- Eval-харнесс и качество recall (веса RRF, MMR, новизна).
- ANN за тем же API и защита версии эмбеддингов.
- HTTP API памяти для плагина Astra.
- Звук: Rust-конвейер звонков (диаризация, STT, voice id).
- Книги: PDF/HTML/OCR поверх EPUB-ингеста.
