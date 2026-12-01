# Память состояния агрегата jsono выбирается по форме состояния: арена агрегата или куча хоста с резервом

Состояние агрегата jsono, которое только растёт или заменяет значение с переиспользованием ёмкости, держит
переменную часть в арене агрегата (`AggregateInputData::allocator`) и не имеет деструктора. Таких агрегатов пять:
внутренние VARCHAR `min`/`max` оптимизатора, на которые переписывается `min(doc->>'x')`, `jsono_shred_stats`,
`jsono_suggest_shredding`, `jsono_group_array` и `jsono_group_object`. Память у них учитывает сама арена: в DuckDB
2.0.1 она стоит поверх `BufferAllocator` в hash-агрегате, в ungrouped-агрегате и в окне. Ручного резерва у них нет.

Свёртки освобождают части состояния до конца запроса: `jsono_group_merge`, `jsono_group_patch`, keyed
`jsono_group_merge_max`/`_min` и `jsono_group_patch_max`. Их состояние выделяет память через
`Allocator::Get(ClientContext)` — кучу хоста, jemalloc, если хост собран с ним. Учёт у них — ручной
`JsonoMemoryReservation`.

Scratch агрегата живёт не дольше вызова. Update и combine заводят его на вызов, finalize — в своём local state
(`init_local_state_finalize`). `thread_local` scratch у агрегатов нет. Оконное состояние keyed-свёртки — состояние
окна, а не scratch, и это решение его не касается.

Состояние в арене может ссылаться на память другой арены того же агрегата. Так `list` DuckDB сцепляет сегменты
источника при destructive combine (`ListAbsorbState`). jsono так же делит элементы коллекций в preserving combine
окна: указателем, а не `shared_ptr`.

Так делит память и сам DuckDB 2.0.1. Арену используют `min`/`max` VARCHAR, `list`, `string_agg`, `quantile` и
`variant_group_object`. Кучу с деструктором — `mode`, `histogram` и `approx_top_k`, причём у DuckDB эта куча вне
`memory_limit`. Арена — условие выгрузки состояний GROUP BY на диск: `TryCreateSpillPlan` отказывает всей
группировке, если у одного агрегата есть деструктор. Описание типа состояния для выгрузки — отдельное решение
(тикет `aggregate-state-spilling/01`).

## Considered Options

- **Всё на кучу хоста (`Allocator::Get`), кроме `min`/`max`.** Один приём на все агрегаты, но три изъяна.
  Ручной резерв — оценка, а не учёт: blob идёт по `size`, а не по `capacity`, управляющие блоки и ёмкость векторов
  не входят. `jsono_group_array` резервирует память на каждую строку, то есть зовёт `EvictBlocksOrThrow` buffer
  pool, а арена резервирует блоками. Деструктор навсегда закрывает выгрузку на диск — и соседним агрегатам того же
  GROUP BY.
- **Всё в арену, включая свёртки.** Арена не возвращает память до конца запроса. Заменённые поддеревья keyed-свёртки
  и стёртые пути `jsono_group_merge` копились бы в ней. Против этого нужны свои free-list'ы внутри арены, то есть
  аллокатор поверх аллокатора.
- **`new`/STL с ручным резервом, как было до решения.** Это системный `malloc`. Под glibc keyed-свёртка на 8
  потоках была медленнее, чем на куче хоста, на 12–39 % (A/B тикета `duckdb-allocator/02`).
- **`Allocator::DefaultAllocator()` или `BufferAllocator::Get` для кучи свёрток** — отвергнуты тикетом
  `duckdb-allocator/02`. Первый из статически собранного jsono — копия DuckDB со своим jemalloc. Второй учитывает
  память в buffer pool поверх ручного резерва, то есть дважды.

План 040 (июль 2026) отклонял арену для коллекций по двум причинам. Ungrouped-агрегат строил арену на неучитываемом
`DefaultAllocator`, а blob был шестью `std::string`. На DuckDB 2.0.1 обе причины сняты: ungrouped берёт
`BufferAllocator`, а blob — шаблон `BasicOwnedJsonoBlob<String>`.
