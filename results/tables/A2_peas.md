**Part A: PEAS description of our delivery agent**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| PEAS        | Description                                                                                                                                                                                                                                                          |
|:------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Performance | Deliver all 6 parcels; minimise total travel cost (road 3, grass 5, mud 7, ford 9; teleport 4); never be caught by the chaser; obey one-way streets; respect van capacity 3; few replans.                                                                            |
| Environment | 38x38 grid city (1151 free cells, obstacle density 0.198), depot (25, 0), stops [(22, 13), (20, 29), (10, 6), (12, 33), (28, 6), (28, 12)]; 3 teleport tunnel pairs, 84 one-way cells in 12 street segments; a chaser rival (search depth 3); slip probability 0.16. |
| Actuators   | Move N/S/E/W (legal only along one-way arrows), TELEPORT at a tunnel mouth, WAIT; deliver parcel (automatic at a stop), reload (automatic at the depot).                                                                                                             |
| Sensors     | GPS cell, parcels on board / delivered, rival position, terrain + one-way map, tunnel map, odometer (cost so far), slip detector (actual vs intended cell).                                                                                                          |
