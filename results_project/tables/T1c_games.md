**Task 1: games against the chaser (depth 3, slip 0.16): win = trip delivered and back at the depot, loss = intercepted or battery empty, draw = step limit; Wilson 95% CI**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| agent                            |   games | win                | draw              | loss               | parcels delivered   | replans / game   |   game nodes / game |
|:---------------------------------|--------:|:-------------------|:------------------|:-------------------|:--------------------|:-----------------|--------------------:|
| Planner only (ignores the rival) |     100 | 63.0% [53.2, 71.8] | 0.0% [0.0, 3.7]   | 37.0% [28.2, 46.8] | 86.0 ± 5.7 %        | 14.8 ± 1.5       |                   0 |
| Alpha-Beta, default weights      |     100 | 63.0% [53.2, 71.8] | 10.0% [5.5, 17.4] | 27.0% [19.3, 36.4] | 78.6 ± 7.1 %        | 48.2 ± 15.9      |                3702 |
| Alpha-Beta, tuned weights (ours) |     100 | 63.0% [53.2, 71.8] | 10.0% [5.5, 17.4] | 27.0% [19.3, 36.4] | 78.4 ± 7.1 %        | 48.1 ± 15.8      |                3606 |
| Minimax, tuned weights           |      50 | 62.0% [48.2, 74.1] | 12.0% [5.6, 23.8] | 26.0% [15.9, 39.6] | 79.9 ± 9.3 %        | 53.8 ± 24.2      |               14065 |
