**Part E: failure analysis across components**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| component                    | failure                       | evidence                                                                         | cause                                                                                |
|:-----------------------------|:------------------------------|:---------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------|
| Search (IDS)                 | full tour unreachable for IDS | node budget hit at depth 18 after 600,001 expansions; optimal tour has 102 moves | branching ~3, depth ~100: b^d is astronomically large; only on-path cycle check      |
| Search (A* under memory cap) | memory_limit                  | A* needs 1053 stored nodes; cap 526 -> memory_limit                              | A* keeps the whole frontier + explored set                                           |
| Search (WA* w=2)             | worse plan                    | scenario 29: cost 703 vs optimal 620 (+13.39%), 3623 vs 8580 nodes               | inflated h prefers deep nodes; terminates before proving optimality                  |
| Game (Alpha-Beta vs chaser)  | capture (loss)                | 32/35 losses happened <= 2 steps after a slip                                    | game search assumes deterministic moves; a slip lands the van next to the rival      |
| Game (Alpha-Beta vs chaser)  | draw (stalemate)              | chaser patrols next to a stop; van keeps safe distance until the step limit      | horizon effect: depth-limited search never sees the delivery reward behind the rival |
| LLM qwen3.5:9b (validated)   | dispatcher errors             | success 23/24; wrong tool 0, invented args 2, ignored constraints 1              | see D3 error log (per request)                                                       |
| LLM qwen3.5:9b (naive)       | dispatcher errors             | success 23/24; wrong tool 0, invented args 2, ignored constraints 1              | see D3 error log (per request)                                                       |
| LLM qwen3.5:4b (validated)   | dispatcher errors             | success 22/24; wrong tool 0, invented args 3, ignored constraints 0              | see D3 error log (per request)                                                       |
| LLM qwen3.5:4b (naive)       | dispatcher errors             | success 22/24; wrong tool 0, invented args 3, ignored constraints 0              | see D3 error log (per request)                                                       |
