**Part C: deterministic Alpha-Beta vs slip-aware expectiminimax (60 games each)**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| agent                             |   games | win                | draw             | loss               |   nodes / engaged turn |   slip next to rival | losses right after slip   |   s / game |
|:----------------------------------|--------:|:-------------------|:-----------------|:-------------------|-----------------------:|---------------------:|:--------------------------|-----------:|
| Alpha-Beta (deterministic model)  |      60 | 60.0% [47.4, 71.4] | 0.0% [0.0, 6.0]  | 40.0% [28.6, 52.6] |                 70.000 |                   21 | 21/24                     |      0.082 |
| Expectiminimax (slip-aware, ours) |      60 | 53.3% [40.9, 65.4] | 3.3% [0.9, 11.4] | 43.3% [31.6, 55.9] |               1740.000 |                   23 | 22/26                     |      0.389 |
