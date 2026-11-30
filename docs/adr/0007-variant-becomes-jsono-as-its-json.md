# VARIANT становится значением jsono так же, как его JSON

`jsono(v)`, `try_jsono(v)` и `jsono(v, shredding := …)` от `VARIANT`, приведение `VARIANT` к jsono — явное, в
`INSERT` в колонку jsono, на любой глубине контейнера — и поле `VARIANT` в конструкторе `jsono(struct)` дают тот же
документ, что то же выражение с `v::json` на месте каждого `VARIANT`. Это зеркало ADR 0006: для jsono `VARIANT`
неотличим от колонки `JSON` с тем же документом в обе стороны.

Типы VARIANT, которых нет в JSON, идут так, как их пишет `v::json`; для типов из таблицы `jsono(struct)` это то же,
что пишет он: `DECIMAL`, `HUGEINT`, `BIGNUM` — числом с точными цифрами (`1.50` остаётся `1.50`), даты, время, `BLOB`,
`UUID`, `INTERVAL`, `BIT` — строкой. `GEOMETRY` и `TIMESTAMPTZ_NS`, которых `jsono(struct)` не принимает, — тоже
строкой, как у `v::json`. SQL `NULL` `VARIANT` — SQL `NULL`, как у `v::json` (`'null'::json::variant` — такой), а
полем `jsono(struct)` — JSON `null`, как поле SQL `NULL`; `VARIANT_NULL` в корне значения, которое не SQL `NULL`, —
JSON `null`, как у `v::json`. Нечисловой `DOUBLE` (`inf`, `NaN`) — ошибка, как у `jsono(v::json)` и `jsono(struct)`.

Строится значение jsono прямо из VARIANT, без промежуточного текста JSON и его разбора.

Круг `jsono → VARIANT → jsono` неточен по ADR 0006: `1.50` в VARIANT становится `DOUBLE` `1.5` и возвращается `1.5`.

## Considered Options

- **Через текст: `jsono(v::json)` внутри перегрузки.** Документ тот же, кода меньше, но каждая строка сериализуется
  в текст и разбирается заново ради результата, который jsono может построить за один обход, — тот же довод, что
  в ADR 0006.
- **Громкая ошибка с подсказкой `jsono(v::json)`.** Дешевле всего, но `INSERT` VARIANT в колонку jsono и
  `jsono(v)` падали бы, и пользователю пришлось бы переписывать запрос.

Сейчас, без решения, `jsono(v)` связывается через `VARIANT → VARCHAR` и разбирает текст VARIANT (`{'a': x}`) — строка
`"1"` молча становится числом; явное приведение идёт встроенным `VARIANT → STRUCT` DuckDB и работает не на всех
документах.
