# Third twist proposal (for instructor approval)

**Group:** Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)
**Instance:** d30f67fa (assigned twists: teleport_tunnels, one_way_streets)

**Capacity-limited van with depot reloading.** The van carries at most **C = 3** parcels at a time. It starts at the depot with min(C, remaining) parcels. Entering a delivery stop with a non-empty van delivers that stop's parcel. Entering the depot reloads the van to min(C, parcels still undelivered). With 6 stops, at least one return trip to the depot is therefore needed. The twist changes three things:

- the **state space**: the state becomes (cell, delivered-set, load);
- the **transition model**: entering the depot reloads the van;
- the **planning problem**: the tour becomes a multi-trip vehicle-routing problem, where the order of stops and the timing of reloads interact.

Our heuristic h_TDM accounts for it with a depot term. If load < |undelivered| the depot joins the MST node set, and if load = 0 the depot must be the first node reached. The twist is still provably admissible. It also composes with the assigned twists: a tunnel near the depot shortens reload trips, and one-way streets can make the return trip longer than the outbound one. In the game against the chaser the depot is a safe zone the van can retreat to. The twist is controlled by `--capacity N` and `--no-twist van_capacity`.
