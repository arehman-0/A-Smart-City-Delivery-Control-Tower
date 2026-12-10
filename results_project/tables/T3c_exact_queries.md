**Task 3: exact inference with pgmpy VariableElimination (Q5a -> Q5b/Q5c: explaining away)**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| id   | question                                                                        | evidence                                      | answer                                  |
|:-----|:--------------------------------------------------------------------------------|:----------------------------------------------|:----------------------------------------|
| Q1   | P(delay | rainy rush hour)                                                      | Weather=rain, RushHour=yes                    | no: 0.261, yes: 0.739                   |
| Q2   | P(delay | east corridor, rush hour, clear)  - 'is the east corridor risky now?' | Corridor=east, RushHour=yes, Weather=clear    | no: 0.177, yes: 0.823                   |
| Q3   | P(delay | tired driver, west, off-peak)                                         | DriverFatigue=yes, Corridor=west, RushHour=no | no: 0.571, yes: 0.429                   |
| Q4   | P(weather | delay)  (diagnostic)                                                | Delay=yes                                     | clear: 0.404, rain: 0.338, storm: 0.258 |
| Q5a  | P(congestion | delay)                                                           | Delay=yes                                     | low: 0.191, high: 0.809                 |
| Q5b  | P(congestion | delay, sensor outage)  - EXPLAINING AWAY                         | Delay=yes, SensorOutage=yes                   | low: 0.470, high: 0.530                 |
| Q5c  | P(congestion | delay, tired driver)  - EXPLAINING AWAY                          | Delay=yes, DriverFatigue=yes                  | low: 0.365, high: 0.635                 |
