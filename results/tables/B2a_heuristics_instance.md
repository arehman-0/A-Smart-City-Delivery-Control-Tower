**Part B: A* with each heuristic on our instance**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| heuristic                      |   h(start) |    cost |   expanded |   peak_stored |   peak_KB |   runtime_ms |
|:-------------------------------|-----------:|--------:|-----------:|--------------:|----------:|-------------:|
| h=0 (UCS)                      |      0.000 | 473.000 |     138766 |        146438 | 43270.500 |     6394.300 |
| Manhattan x c_min (baseline 1) |     27.000 | 473.000 |     111383 |        118003 | 39578.500 |     6341.300 |
| Farthest stop LB (baseline 2)  |    128.000 | 473.000 |      83603 |         90684 | 28125.500 |     4857.300 |
| Tunnel-aware Manhattan         |     27.000 | 473.000 |     112356 |        120689 | 39869.200 |     6409.400 |
| h_TDM (ours)                   |    367.000 | 473.000 |        557 |          1053 |   201.300 |       28.600 |
