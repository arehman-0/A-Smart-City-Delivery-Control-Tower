**Part E: ablation of h_TDM - remove one component (30 scenarios, mean ± 95% CI)**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| heuristic                      | h(s0)/C*      | nodes expanded   | runtime ms    |   optimal % |   x more nodes than full |
|:-------------------------------|:--------------|:-----------------|:--------------|------------:|-------------------------:|
| h_TDM (ours)                   | 0.706 ± 0.031 | 2329 ± 1069      | 32.8 ± 16.2   |     100.000 |                    1.000 |
| h_TDM - MST term               | 0.000 ± 0.000 | 61469 ± 17931    | 844.0 ± 268.7 |     100.000 |                   26.400 |
| h_TDM - depot/capacity term    | 0.742 ± 0.042 | 10274 ± 4113     | 146.7 ± 70.9  |     100.000 |                    4.410 |
| h_TDM - exact oracle (LB maps) | 0.459 ± 0.025 | 20760 ± 6268     | 308.3 ± 113.7 |     100.000 |                    8.920 |
| h_TDM - tunnel awareness       | 0.486 ± 0.033 | 17704 ± 5950     | 261.2 ± 109.2 |      90.000 |                    7.600 |
| Farthest stop LB (baseline 2)  | 0.229 ± 0.028 | 54460 ± 15614    | 757.5 ± 253.1 |     100.000 |                   23.390 |
