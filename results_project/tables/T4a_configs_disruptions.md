**Task 4: configurations over 30 simulated days (with the 3 instance disruptions), mean +/- 95% CI**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| config   | description                             |   days | on-time rate %   | total route cost   | interceptions   | late      | early      | undelivered   | reschedules   |
|:---------|:----------------------------------------|-------:|:-----------------|:-------------------|:----------------|:----------|:-----------|:--------------|:--------------|
| C0       | OEL planner only (static tours, no CSP) |     30 | 16.0 ± 2.1       | 5906 ± 336         | 4.70 ± 0.78     | 1.1 ± 0.4 | 28.3 ± 0.9 | 0.0 ± 0.1     | 0.0 ± 0.0     |
| C1       | C0 + CSP scheduling                     |     30 | 79.4 ± 3.2       | 7213 ± 444         | 4.00 ± 0.91     | 6.3 ± 0.9 | 0.0 ± 0.0  | 0.9 ± 0.6     | 5.3 ± 0.4     |
| C2       | C1 + risk-aware costs                   |     30 | 79.7 ± 2.5       | 7262 ± 505         | 4.07 ± 0.85     | 6.4 ± 0.8 | 0.0 ± 0.0  | 0.7 ± 0.4     | 5.4 ± 0.4     |
