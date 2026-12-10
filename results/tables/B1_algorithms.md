**Part B: all six from-scratch algorithms on our instance**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| problem                     | algorithm      | found   | status      |    cost |   steps |   expanded |   peak_stored |   peak_KB |   runtime_ms |
|:----------------------------|:---------------|:--------|:------------|--------:|--------:|-----------:|--------------:|----------:|-------------:|
| full tour (6 stops, C=3)    | BFS            | True    | ok          | 497.000 |     100 |     124498 |        127686 | 23105.800 |     1442.010 |
| full tour (6 stops, C=3)    | UCS            | True    | ok          | 473.000 |     102 |     138766 |        146438 | 38014.900 |     3845.090 |
| full tour (6 stops, C=3)    | Greedy (h_TDM) | True    | ok          | 549.000 |     110 |        158 |           434 |    24.100 |        6.920 |
| full tour (6 stops, C=3)    | A* (h_TDM)     | True    | ok          | 473.000 |     102 |        557 |          1053 |   200.500 |       27.920 |
| full tour (6 stops, C=3)    | DLS (l=40)     | False   | node_budget | nan     |       0 |     200001 |           240 |    12.600 |     1525.400 |
| full tour (6 stops, C=3)    | IDS            | False   | node_budget | nan     |       0 |     300001 |           102 |     8.800 |     2590.370 |
| single leg: depot -> stop 5 | BFS            | True    | ok          |  49.000 |       9 |         52 |            64 |    13.500 |        0.690 |
| single leg: depot -> stop 5 | UCS            | True    | ok          |  45.000 |       9 |         64 |            94 |    12.700 |        0.770 |
| single leg: depot -> stop 5 | DLS (l=12)     | True    | ok          |  57.000 |      11 |        406 |            72 |     3.400 |        3.400 |
| single leg: depot -> stop 5 | IDS            | True    | ok          |  49.000 |       9 |        793 |            54 |     4.400 |        5.010 |
| single leg: depot -> stop 5 | Greedy (h_TDM) | True    | ok          |  47.000 |       9 |          9 |            29 |     2.600 |        0.380 |
| single leg: depot -> stop 5 | A* (h_TDM)     | True    | ok          |  45.000 |       9 |          9 |            33 |     3.300 |        0.410 |
