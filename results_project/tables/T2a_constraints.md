**Task 2: CSP model - variables X_p = (vehicle, slot), constraints (a)-(f)**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| rule   | name                       | constraint                                                                                    | arity                  | how enforced       |
|:-------|:---------------------------|:----------------------------------------------------------------------------------------------|:-----------------------|:-------------------|
| a      | time window                | earliest(p) <= t <= latest(p)                                                                 | unary                  | domain             |
| b      | special parcels            | class(p) in capabilities(v); ['hazmat', 'fragile'] only on V0, V2, V3                         | unary                  | domain             |
| c      | capacity                   | |T(v,t)| <= C = 5                                                                             | n-ary (count)          | FC + check         |
| d      | travel time                | pairs: cost(d,p)+cost(p,q)+cost(q,d) <= L'; trip: Held-Karp tour <= L' = 0.85 x 500           | binary + n-ary         | pair table + check |
| e      | depot charging bays        | K = 3 driven slots in a row -> next slot charging in a bay; <= B = 2 vans charging per slot   | n-ary (per van / slot) | check              |
| f      | tunnel exclusivity (twist) | same slot, different vans => need(p) and need(q) disjoint (a tunnel carries one van per slot) | binary                 | FC + check         |
| +      | disruptions                | depot outage removes slots; breakdown removes (v, t >= s)                                     | unary                  | domain             |
