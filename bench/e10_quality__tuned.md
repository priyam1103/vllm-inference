# E10 structured output: profile `tuned`, model `Qwen/Qwen2.5-0.5B-Instruct`

| test | strict valid | lenient valid | correct | ms/request |
|---|---|---|---|---|
| extraction, free | 0/30 | 26/30 | 25/30 | 180 |
| extraction, schema | 30/30 | 30/30 | 26/30 | 172 |
| classification, free | 2/24 | 24/24 | 24/24 | 13 |
| classification, choice | 24/24 | 24/24 | 24/24 | 14 |

## Examples that were invalid or wrong: extraction, free

- ````json
{
  "name": "Maria Lopez",
  "date": "2026-03-03",
  "amount": 1250.5
}
````
- ````json
{
  "name": "Maria Lopez",
  "date": "2026-03-03",
  "amount": 1250.5
}
````
- ````json
{
  "name": "Maria Lopez",
  "date": "2026-03-03",
  "amount": 1250.5
}
````

## Examples that were invalid or wrong: extraction, schema

- `{
  "name": "Tom Becker",
  "date": "1501-01-20",
  "amount": 89
}`
- `{
  "name": "Rahul Mehta",
  "date": "3009-09-20",
  "amount": 42
}`
- `{
  "name": "Ivan Petrov",
  "date": "2026-12-31",
  "amount": 7200.0
}`

## Examples that were invalid or wrong: classification, free

- `Positive`
- `Positive`
- `Positive`
