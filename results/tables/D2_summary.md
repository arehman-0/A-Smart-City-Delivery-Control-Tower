**Part D: LLM dispatcher vs direct planner (success with 95% Wilson CI)**

_Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)_

| agent                              | success              | succ_n   |   mean_tool_calls |   cost_gap_% |   wrong_tool |   invented_args |   ignored_constr |   mean_s |
|:-----------------------------------|:---------------------|:---------|------------------:|-------------:|-------------:|----------------:|-----------------:|---------:|
| LLM qwen3.5:9b (validated)         | 95.8% [79.8, 99.3]   | 23/24    |             2.420 |        0.000 |            0 |               2 |                1 |   31.600 |
| LLM qwen3.5:9b (naive)             | 95.8% [79.8, 99.3]   | 23/24    |             2.420 |        0.000 |            0 |               2 |                1 |   32.400 |
| LLM qwen3.5:4b (validated)         | 91.7% [74.2, 97.7]   | 22/24    |             2.080 |        0.000 |            0 |               3 |                0 |   17.000 |
| LLM qwen3.5:4b (naive)             | 91.7% [74.2, 97.7]   | 22/24    |             2.170 |        0.000 |            0 |               3 |                0 |   17.000 |
| Direct planner (ground-truth args) | 100.0% [86.2, 100.0] | 24/24    |             1.120 |        0.000 |            0 |               0 |                0 |    0.000 |
