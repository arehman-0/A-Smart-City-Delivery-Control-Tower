**Project instance and model parameters**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| item                      | value                                                                         | source                                |
|:--------------------------|:------------------------------------------------------------------------------|:--------------------------------------|
| instance id               | d30f67fa                                                                      | new_instance.py --project + 3 CMS IDs |
| city                      | 38x38, depot (25, 0), 6 stops                                                 | OEL instance                          |
| rival / slip              | chaser, depth 3 / 0.16                                                        | OEL instance                          |
| fleet / capacity          | 4 vans / 5 parcels                                                            | instance                              |
| capabilities              | V0: standard+hazmat; V1: standard; V2: standard+hazmat; V3: standard+fragile  | instance                              |
| parcels / stress test     | 35 / 107                                                                      | instance                              |
| slots / window width      | 10 / 2                                                                        | instance                              |
| charging bays             | 2                                                                             | instance                              |
| extra risk causes         | sensor_outage, driver_fatigue                                                 | instance                              |
| risk lambda               | 1.99                                                                          | instance                              |
| disruptions               | slot 2 rival_swarm (4); slot 6 depot_outage (2); slot 8 vehicle_breakdown (1) | instance                              |
| slot length / trip margin | 500 cost units / 0.85                                                         | ours                                  |
| battery                   | 1500 units = 3 slots                                                          | ours                                  |
| special-class share       | 20 %                                                                          | ours                                  |
| game window / van depth   | 7x7 / 4 plies                                                                 | ours                                  |
| engage / sense radius     | 5 / 7                                                                         | ours                                  |
| interception penalty      | 60 time units                                                                 | ours                                  |
