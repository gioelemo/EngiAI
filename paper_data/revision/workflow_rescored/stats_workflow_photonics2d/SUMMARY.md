# STL-workflow statistics (photonics2d)

Cells: 12 | n per cell (seed+example_id): 15-15

## P4.1 -- uncertainty (bootstrap 95% CI on median composite)

- gemini-3-flash workflow-conditional: median 0.631 [0.619, 0.642] (n=15)
- gemini-3-flash workflow-distractor: median 0.574 [0.565, 0.583] (n=15)
- gemini-3-flash workflow-random: median 0.626 [0.620, 0.636] (n=15)
- gpt-5-mini workflow-conditional: median 0.585 [0.576, 0.618] (n=15)
- gpt-5-mini workflow-distractor: median 0.551 [0.534, 0.564] (n=15)
- gpt-5-mini workflow-random: median 0.556 [0.544, 0.569] (n=15)
- qwen3-4b workflow-conditional: median 0.569 [0.416, 0.578] (n=15)
- qwen3-4b workflow-distractor: median 0.544 [0.534, 0.556] (n=15)
- qwen3-4b workflow-random: median 0.581 [0.570, 0.586] (n=15)
- qwen3.5-4b workflow-conditional: median 0.583 [0.570, 0.619] (n=15)
- qwen3.5-4b workflow-distractor: median 0.577 [0.564, 0.634] (n=15)
- qwen3.5-4b workflow-random: median 0.576 [0.569, 0.584] (n=15)

## P4.1 -- difficulty trend (Page's L, decreasing = graded)

- gemini-3-flash [difficulty: workflow-random,workflow-distractor,workflow-conditional]: Page L=177.5, p=0.737; Friedman p=0.000207
- gpt-5-mini [difficulty: workflow-random,workflow-distractor,workflow-conditional]: Page L=168.0, p=0.99; Friedman p=0.02
- qwen3-4b [difficulty: workflow-random,workflow-distractor,workflow-conditional]: Page L=193.0, p=0.0105; Friedman p=0.0022
- qwen3.5-4b [difficulty: workflow-random,workflow-distractor,workflow-conditional]: Page L=173.5, p=0.914; Friedman p=0.416

## P4.1 -- pairwise (Wilcoxon signed-rank, BH-corrected)

- [model] gemini-3-flash vs gpt-5-mini / workflow-conditional: rank-biserial=+0.90, p=0.00286, q=0.00485 * (n=15)
- [model] gemini-3-flash vs gpt-5-mini / workflow-distractor: rank-biserial=+0.98, p=0.00187, q=0.00342 * (n=15)
- [model] gemini-3-flash vs gpt-5-mini / workflow-random: rank-biserial=+0.98, p=0.000803, q=0.00295 * (n=15)
- [model] gemini-3-flash vs qwen3-4b / workflow-conditional: rank-biserial=+1.00, p=6.1e-05, q=0.00134 * (n=15)
- [model] gemini-3-flash vs qwen3-4b / workflow-distractor: rank-biserial=+0.94, p=0.00187, q=0.00342 * (n=15)
- [model] gemini-3-flash vs qwen3-4b / workflow-random: rank-biserial=+0.96, p=0.00151, q=0.00332 * (n=15)
- [model] gemini-3-flash vs qwen3.5-4b / workflow-conditional: rank-biserial=+0.98, p=0.00122, q=0.00332 * (n=15)
- [model] gemini-3-flash vs qwen3.5-4b / workflow-distractor: rank-biserial=-0.35, p=0.245, q=0.284   (n=15)
- [model] gemini-3-flash vs qwen3.5-4b / workflow-random: rank-biserial=+0.98, p=0.000797, q=0.00295 * (n=15)
- [model] gpt-5-mini vs qwen3-4b / workflow-conditional: rank-biserial=+0.70, p=0.0219, q=0.0301 * (n=15)
- [model] gpt-5-mini vs qwen3-4b / workflow-distractor: rank-biserial=+0.45, p=0.182, q=0.223   (n=15)
- [model] gpt-5-mini vs qwen3-4b / workflow-random: rank-biserial=-0.98, p=0.000738, q=0.00295 * (n=15)
- [model] gpt-5-mini vs qwen3.5-4b / workflow-conditional: rank-biserial=-0.06, p=0.851, q=0.891   (n=15)
- [model] gpt-5-mini vs qwen3.5-4b / workflow-distractor: rank-biserial=-0.95, p=0.0012, q=0.00332 * (n=15)
- [model] gpt-5-mini vs qwen3.5-4b / workflow-random: rank-biserial=-1.00, p=0.00147, q=0.00332 * (n=15)
- [model] qwen3-4b vs qwen3.5-4b / workflow-conditional: rank-biserial=-0.87, p=0.00429, q=0.00673 * (n=15)
- [model] qwen3-4b vs qwen3.5-4b / workflow-distractor: rank-biserial=-1.00, p=0.000653, q=0.00295 * (n=15)
- [model] qwen3-4b vs qwen3.5-4b / workflow-random: rank-biserial=+0.12, p=0.701, q=0.771   (n=15)
- [tier] gemini-3-flash / workflow-distractor vs workflow-conditional: rank-biserial=-1.00, p=0.000635, q=0.00295 * (n=15)
- [tier] gpt-5-mini / workflow-distractor vs workflow-conditional: rank-biserial=-0.71, p=0.0186, q=0.0272 * (n=15)
- [tier] qwen3-4b / workflow-distractor vs workflow-conditional: rank-biserial=+0.40, p=0.172, q=0.223   (n=15)
- [tier] qwen3.5-4b / workflow-distractor vs workflow-conditional: rank-biserial=+0.02, p=0.965, q=0.965   (n=15)

## P4.1 -- discrimination (which sub-score carries the signal)

- gemini-3-flash stl_param_validation: pooled std=0.367, Friedman-across-tiers p=0.000912, saturated=False
- gemini-3-flash task_completion: pooled std=0.000, Friedman-across-tiers p=nan, saturated=True
- gpt-5-mini stl_param_validation: pooled std=0.405, Friedman-across-tiers p=0.000123, saturated=False
- gpt-5-mini task_completion: pooled std=0.149, Friedman-across-tiers p=0.368, saturated=False
- qwen3-4b stl_param_validation: pooled std=0.318, Friedman-across-tiers p=0.00674, saturated=False
- qwen3-4b task_completion: pooled std=0.367, Friedman-across-tiers p=0.000912, saturated=False
- qwen3.5-4b stl_param_validation: pooled std=0.387, Friedman-across-tiers p=0.000335, saturated=False
- qwen3.5-4b task_completion: pooled std=0.000, Friedman-across-tiers p=nan, saturated=True
