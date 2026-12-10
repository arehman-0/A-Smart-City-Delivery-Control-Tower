**Task 2: assignments tried and run time (10 days / seeds per instance, mean +/- 95% CI; backtracking capped at 100,000 assignments or 60 s; every reported solution re-checked against all constraints)**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| instance             | method                        | solved               | assignments tried   | backtracks / steps   | run time (s)    | status                 |
|:---------------------|:------------------------------|:---------------------|:--------------------|:---------------------|:----------------|:-----------------------|
| daily (35 parcels)   | Backtracking (chronological)  | 100.0% [72.2, 100.0] | 35 ± 0              | 0 ± 0                | 0.001 ± 0.000   | ok                     |
| daily (35 parcels)   | Backtracking + MRV            | 100.0% [72.2, 100.0] | 35 ± 0              | 0 ± 0                | 0.002 ± 0.000   | ok                     |
| daily (35 parcels)   | Backtracking + MRV + FC       | 100.0% [72.2, 100.0] | 35 ± 0              | 0 ± 0                | 0.030 ± 0.001   | ok                     |
| daily (35 parcels)   | Backtracking + MRV + FC + LCV | 100.0% [72.2, 100.0] | 35 ± 0              | 0 ± 0                | 0.050 ± 0.004   | ok                     |
| daily (35 parcels)   | Min-conflicts (local search)  | 100.0% [72.2, 100.0] | 35 ± 0              | 0 ± 0                | 0.004 ± 0.000   | ok                     |
| stress (107 parcels) | Backtracking (chronological)  | 0.0% [0.0, 27.8]     | 100000 ± 0          | 100000 ± 0           | 2.549 ± 0.630   | limit                  |
| stress (107 parcels) | Backtracking + MRV            | 10.0% [1.8, 40.4]    | 73823 ± 30997       | 73812 ± 31004        | 1.774 ± 0.776   | limit,ok,unsatisfiable |
| stress (107 parcels) | Backtracking + MRV + FC       | 70.0% [39.7, 89.2]   | 8936 ± 19987        | 6264 ± 14141         | 6.126 ± 13.541  | limit,ok,unsatisfiable |
| stress (107 parcels) | Backtracking + MRV + FC + LCV | 80.0% [49.0, 94.3]   | 140 ± 99            | 38 ± 64              | 0.194 ± 0.060   | ok,unsatisfiable       |
| stress (107 parcels) | Min-conflicts (local search)  | 80.0% [49.0, 94.3]   | 55468 ± 73712       | 55276 ± 73583        | 15.659 ± 19.535 | not_converged,ok       |
