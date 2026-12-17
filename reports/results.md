## Model comparison (test set)

| dataset   | model             |   engines |   rmse |   mae |   phm_score |
|:----------|:------------------|----------:|-------:|------:|------------:|
| FD001     | linear            |       100 |  15.86 | 13    |       382.2 |
| FD001     | random_forest     |       100 |  12.23 |  9.19 |       228.1 |
| FD001     | gradient_boosting |       100 |  12.09 |  8.58 |       249.1 |
| FD002     | linear            |       259 |  16.64 | 13.14 |      1294.3 |
| FD002     | random_forest     |       259 |  12.97 |  9.43 |       777.2 |
| FD002     | gradient_boosting |       259 |  13.39 |  9.51 |       872.3 |
| FD003     | linear            |       100 |  16.64 | 13.54 |       507.7 |
| FD003     | random_forest     |       100 |  12.89 |  9.2  |       324.2 |
| FD003     | gradient_boosting |       100 |  12.33 |  8.65 |       264   |
| FD004     | linear            |       248 |  19.1  | 14.99 |      1898   |
| FD004     | random_forest     |       248 |  14.21 | 10.02 |       966.9 |
| FD004     | gradient_boosting |       248 |  12.89 |  8.8  |       687.9 |

## Maintenance strategies (held-out engines)

| dataset   | strategy                               |   engines |   failures |   avg_wasted_cycles |   life_used_pct |
|:----------|:---------------------------------------|----------:|-----------:|--------------------:|----------------:|
| FD001     | Fixed interval (128 cycles)            |        20 |          0 |                84   |            60.4 |
| FD001     | Predictive (RUL <= 30, check every 10) |        20 |          0 |                21.1 |            90.1 |
| FD002     | Fixed interval (128 cycles)            |        52 |          0 |                74.9 |            63.1 |
| FD002     | Predictive (RUL <= 30, check every 10) |        52 |          0 |                21.4 |            89.5 |
| FD003     | Fixed interval (145 cycles)            |        20 |          0 |                99.7 |            59.3 |
| FD003     | Predictive (RUL <= 30, check every 10) |        20 |          0 |                23.1 |            90.5 |
| FD004     | Fixed interval (128 cycles)            |        49 |          0 |               116.9 |            52.3 |
| FD004     | Predictive (RUL <= 30, check every 10) |        49 |          0 |                21.9 |            91.1 |
