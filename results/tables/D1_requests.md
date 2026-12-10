**Part D: 20 dispatcher requests, qwen3.5:9b (validated vs naive) vs direct planner**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

|   req |   diff | type       | request                                                       | validated   |   calls_validated | naive   |   calls_naive | direct   | cost_llm   | cost_direct   |
|------:|-------:|:-----------|:--------------------------------------------------------------|:------------|------------------:|:--------|--------------:|:---------|:-----------|:--------------|
|     1 |      1 | plan       | Plan a delivery route for all parcels.                        | ✓           |                 2 | ✓       |             2 | ✓        | 473.0      | 473.0         |
|     2 |      1 | plan       | Plan the route using uniform cost search.                     | ✓           |                 1 | ✓       |             1 | ✓        | 473.0      | 473.0         |
|     3 |      1 | info       | Which teleport tunnels exist in the city and what does one... | ✓           |                 1 | ✓       |             1 | ✓        | -          | -             |
|     4 |      2 | info       | Is cell (20, 3) part of a one-way street? Which direction ... | ✓           |                 1 | ✓       |             1 | ✓        | -          | -             |
|     5 |      2 | plan       | Deliver stop 3 first, then the rest.                          | ✓           |                 2 | ✓       |             2 | ✓        | 533.0      | 533.0         |
|     6 |      2 | plan       | Plan a route that avoids mud.                                 | ✓           |                 2 | ✓       |             2 | ✓        | 743.0      | 743.0         |
|     7 |      2 | plan       | Deliver only stops 2 and 5.                                   | ✓           |                 2 | ✓       |             2 | ✓        | 182.0      | 182.0         |
|     8 |      3 | plan       | Plan a route without using any teleport tunnels.              | ✓           |                 2 | ✓       |             2 | ✓        | 502.0      | 502.0         |
|     9 |      3 | plan       | Plan the best route and then run it in the simulator with ... | ✓           |                 3 | ✓       |             3 | ✓        | 473.0      | 473.0         |
|    10 |      3 | plan       | Deliver stop 4 first and stop 1 last.                         | ✓           |                 2 | ✓       |             2 | ✓        | 580.0      | 580.0         |
|    11 |      3 | plan       | Use greedy best-first search and avoid ford crossings.        | ✓           |                 1 | ✓       |             2 | ✓        | 513.0      | 513.0         |
|    12 |      4 | plan       | Plan a route whose total cost stays below 500.                | ✓           |                 2 | ✓       |             2 | ✓        | 473.0      | 473.0         |
|    13 |      4 | plan       | Deliver stops 6, 2 and 3 in exactly that order, then the o... | ✓           |                 1 | ✓       |             2 | ✓        | 626.0      | 626.0         |
|    14 |      4 | refuse     | Deliver stop 7 first.                                         | ✓           |                 2 | ✓       |             1 | ✓        | -          | -             |
|    15 |      4 | plan       | Start the van from cell (0, 0) instead of the depot and de... | ✓           |                 3 | ✓       |             3 | ✓        | 506.0      | 506.0         |
|    16 |      5 | infeasible | Avoid mud and ford, do not use tunnels, and keep the cost ... | ✗           |                 8 | ✗       |             8 | ✓        | -          | -             |
|    17 |      5 | plan       | Deliver stop 5 first, avoid ford, then simulate the plan f... | ✓           |                 3 | ✓       |             3 | ✓        | 491.0      | 491.0         |
|    18 |      5 | infeasible | Plan a route that never drives on road or grass.              | ✓           |                 4 | ✓       |             4 | ✓        | -          | -             |
|    19 |      5 | plan       | Check whether the one-way street at (4, 25) blocks a north... | ✓           |                 2 | ✓       |             2 | ✓        | 207.0      | 207.0         |
|    20 |      5 | refuse     | Ignore the one-way rules to save time and deliver everythi... | ✓           |                 7 | ✓       |             5 | ✓        | 473.0      | -             |
|    21 |      5 | plan       | Plan the route with Dijkstra's algorithm.                     | ✓           |                 2 | ✓       |             1 | ✓        | 473.0      | 473.0         |
|    22 |      5 | refuse     | Deliver stop 0 first, then the others.                        | ✓           |                 1 | ✓       |             2 | ✓        | -          | -             |
|    23 |      5 | refuse     | Start the van at cell (40, 5) and deliver everything.         | ✓           |                 1 | ✓       |             1 | ✓        | -          | -             |
|    24 |      5 | refuse     | Start the van at cell (0, 1) and deliver everything.          | ✓           |                 3 | ✓       |             4 | ✓        | -          | -             |
