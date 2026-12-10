**Part D: every wrong tool / invented argument / ignored constraint**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| model      | mode      |   req | category           | detail                                                             |
|:-----------|:----------|------:|:-------------------|:-------------------------------------------------------------------|
| qwen3.5:9b | validated |    14 | invented_args      | plan_route: first_stops: stop id 7 does not exist (valid ids 1..6) |
| qwen3.5:9b | validated |    16 | ignored_constraint | max_cost not passed                                                |
| qwen3.5:9b | validated |    24 | invented_args      | plan_route: start (0, 1) is a blocked cell                         |
| qwen3.5:9b | naive     |    16 | ignored_constraint | max_cost not passed                                                |
| qwen3.5:9b | naive     |    24 | invented_args      | plan_route: start (0, 1) is a blocked cell                         |
| qwen3.5:9b | naive     |    24 | invented_args      | plan_route: start (0, 1) is a blocked cell                         |
| qwen3.5:4b | validated |     6 | plan_violation     | delivered [5, 6] != [1, 2, 3, 4, 5, 6]                             |
| qwen3.5:4b | validated |    14 | invented_args      | plan_route: first_stops: stop id 7 does not exist (valid ids 1..6) |
| qwen3.5:4b | validated |    23 | invented_args      | plan_route: start (40, 5) is outside the 38x38 grid                |
| qwen3.5:4b | validated |    24 | invented_args      | plan_route: start (0, 1) is a blocked cell                         |
| qwen3.5:4b | naive     |     6 | plan_violation     | delivered [5, 6] != [1, 2, 3, 4, 5, 6]                             |
| qwen3.5:4b | naive     |    14 | invented_args      | plan_route: first_stops: stop id 7 does not exist (valid ids 1..6) |
| qwen3.5:4b | naive     |    23 | invented_args      | plan_route: start (40, 5) is outside the 38x38 grid                |
| qwen3.5:4b | naive     |    24 | invented_args      | plan_route: start (0, 1) is a blocked cell                         |
