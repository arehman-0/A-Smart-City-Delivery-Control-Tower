**Task 4: fault injection - faulty tool arguments with and without the validation layer**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| tool       | arguments                                              | fault                                  | without validation    | with validation   |
|:-----------|:-------------------------------------------------------|:---------------------------------------|:----------------------|:------------------|
| plan_route | {"stops": [9, 2]}                                      | invented stop 9                        | crash                 | rejected          |
| plan_route | {"stops": [0, 2]}                                      | stop 0 (off-by-one) -> silently stop 6 | SILENT (wrong answer) | rejected          |
| plan_route | {"stops": [2, 4], "avoid_corridors": ["downtown"]}     | invented corridor                      | SILENT (wrong answer) | rejected          |
| query_risk | {"corridor": "east", "slot": 12}                       | slot outside the day                   | SILENT (wrong answer) | rejected          |
| query_risk | {"corridor": "east", "weather": "snowy"}               | unknown weather                        | crash                 | rejected          |
| reschedule | {"event": "vehicle_breakdown", "slot": 3, "target": 7} | van 7 does not exist                   | SILENT (wrong answer) | rejected          |
| reschedule | {"event": "flood", "slot": 3, "target": 1}             | unknown event type                     | SILENT (wrong answer) | rejected          |
| simulate   | {"config": "C3"}                                       | unknown configuration                  | crash                 | rejected          |
| plan_route | {"stops": [1, 2], "speed": "fast"}                     | unknown argument                       | crash                 | rejected          |
