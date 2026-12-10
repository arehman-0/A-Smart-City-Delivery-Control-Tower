**Part A: environment classification**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| Property      | Our environment           | Justification (twists)                                                                                                                     |
|:--------------|:--------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------|
| Observable    | Fully                     | The van sees the whole map, the one-way arrows, the tunnel pairs and the rival's cell (fog is not one of our twists).                      |
| Deterministic | Stochastic                | Moves slip sideways with p = 0.16; the rival's moves are not known in advance. Teleports and one-way rules themselves are deterministic.   |
| Episodic      | Sequential                | Every move changes position, load and the rival's distance; a wrong turn into a one-way street or a missed reload costs many future steps. |
| Static        | Dynamic                   | The chaser moves every turn while the van deliberates; the world state changes independently of the van.                                   |
| Discrete      | Discrete                  | Finite cells (38x38), finite actions (4 moves + teleport + wait), integer loads 0..3 and a 2^6 delivered-mask.                             |
| Agents        | Multi-agent (competitive) | The chaser is an adversary with opposite goals -> zero-sum game in Part C.                                                                 |
| Known         | Known                     | Terrain costs, tunnel pairs and one-way rules are given by the instance; only slips and the rival's choices are uncertain.                 |
