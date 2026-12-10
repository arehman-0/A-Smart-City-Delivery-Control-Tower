**Task 3: P(Congestion | Weather, RushHour, Corridor) estimated by counting (105000 records, Laplace +1)**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| Weather   | RushHour   | Corridor   |   P(low) |   P(high) |   count |
|:----------|:-----------|:-----------|---------:|----------:|--------:|
| clear     | no         | north      |    0.996 |     0.004 |    7276 |
| clear     | no         | south      |    0.983 |     0.017 |    7360 |
| clear     | no         | east       |    0.842 |     0.158 |    6709 |
| clear     | no         | west       |    0.998 |     0.002 |    7258 |
| clear     | no         | centre     |    0.731 |     0.269 |    6607 |
| clear     | yes        | north      |    0.814 |     0.186 |    4912 |
| clear     | yes        | south      |    0.665 |     0.335 |    4947 |
| clear     | yes        | east       |    0.204 |     0.796 |    4545 |
| clear     | yes        | west       |    0.883 |     0.117 |    4741 |
| clear     | yes        | centre     |    0.109 |     0.891 |    4270 |
| rain      | no         | north      |    0.962 |     0.038 |    3756 |
| rain      | no         | south      |    0.925 |     0.075 |    4021 |
| rain      | no         | east       |    0.563 |     0.437 |    3666 |
| rain      | no         | west       |    0.988 |     0.012 |    3783 |
| rain      | no         | centre     |    0.405 |     0.595 |    3353 |
| rain      | yes        | north      |    0.502 |     0.498 |    2572 |
| rain      | yes        | south      |    0.329 |     0.671 |    2616 |
| rain      | yes        | east       |    0.044 |     0.956 |    2382 |
| rain      | yes        | west       |    0.645 |     0.355 |    2476 |
| rain      | yes        | centre     |    0.014 |     0.986 |    2175 |
| storm     | no         | north      |    0.802 |     0.198 |    2011 |
| storm     | no         | south      |    0.638 |     0.362 |    2037 |
| storm     | no         | east       |    0.203 |     0.797 |    1738 |
| storm     | no         | west       |    0.893 |     0.107 |    1857 |
| storm     | no         | centre     |    0.108 |     0.892 |    1662 |
| storm     | yes        | north      |    0.145 |     0.855 |    1333 |
| storm     | yes        | south      |    0.068 |     0.932 |    1333 |
| storm     | yes        | east       |    0.009 |     0.991 |    1174 |
| storm     | yes        | west       |    0.278 |     0.722 |    1315 |
| storm     | yes        | centre     |    0.001 |     0.999 |    1115 |
