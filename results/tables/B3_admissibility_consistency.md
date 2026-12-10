**Part B: exact admissibility (h <= h* on ALL reachable states) and consistency on ALL edges**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| heuristic                              |   states |   overestimates |   overestimate % |   max overestimate | admissible   |   mean h/h* |   edges |   consistency viol. | consistent   |
|:---------------------------------------|---------:|----------------:|-----------------:|-------------------:|:-------------|------------:|--------:|--------------------:|:-------------|
| Manhattan x c_min (baseline 1)         |   223992 |             461 |            0.206 |             95.000 | NO           |       0.163 |  679278 |                 550 | NO           |
| Tunnel-aware Manhattan                 |   223992 |               0 |            0.000 |              0.000 | yes          |       0.149 |  679278 |                   0 | yes          |
| Farthest stop LB (baseline 2)          |   223992 |               0 |            0.000 |              0.000 | yes          |       0.291 |  679278 |                   0 | yes          |
| h_TDM (ours)                           |   223992 |               0 |            0.000 |              0.000 | yes          |       0.932 |  679278 |                   0 | yes          |
| h_TDM - MST term                       |   223992 |               0 |            0.000 |              0.000 | yes          |       0.272 |  679278 |                   0 | yes          |
| h_TDM - depot/capacity term            |   223992 |               0 |            0.000 |              0.000 | yes          |       0.755 |  679278 |                   0 | yes          |
| h_TDM - exact oracle (LB maps)         |   223992 |               0 |            0.000 |              0.000 | yes          |       0.571 |  679278 |                   0 | yes          |
| h_TDM - tunnel awareness               |   223992 |             558 |            0.249 |             95.000 | NO           |       0.604 |  679278 |                 563 | NO           |
| Sum of oracle distances (inadmissible) |   223992 |           89570 |           39.988 |            495.000 | NO           |       0.958 |  679278 |              210316 | NO           |
