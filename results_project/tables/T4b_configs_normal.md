**Task 4: configurations over 30 simulated days (no disruptions), mean +/- 95% CI**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| config   | description                             |   days | on-time rate %   | total route cost   | interceptions   | late      | early      | undelivered   | reschedules   |
|:---------|:----------------------------------------|-------:|:-----------------|:-------------------|:----------------|:----------|:-----------|:--------------|:--------------|
| C0       | OEL planner only (static tours, no CSP) |     30 | 16.4 ± 2.1       | 5744 ± 351         | 2.53 ± 0.75     | 0.9 ± 0.4 | 28.4 ± 0.8 | 0.0 ± 0.0     | 0.0 ± 0.0     |
| C1       | C0 + CSP scheduling                     |     30 | 98.6 ± 1.4       | 8588 ± 527         | 4.07 ± 0.81     | 0.5 ± 0.5 | 0.0 ± 0.0  | 0.0 ± 0.0     | 4.1 ± 0.6     |
| C2       | C1 + risk-aware costs                   |     30 | 98.6 ± 0.8       | 8770 ± 594         | 3.83 ± 0.73     | 0.4 ± 0.3 | 0.0 ± 0.0  | 0.1 ± 0.1     | 4.1 ± 0.7     |
