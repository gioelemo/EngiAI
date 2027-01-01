# STL-workflow statistics (beams2d)

Cells: 20 | n per cell (seed+example_id): 13-15

## P4.1 -- uncertainty (bootstrap 95% CI on median composite)

- gemini-3-flash workflow-conditional: median 0.741 [0.707, 0.882] (n=15)
- gemini-3-flash workflow-derived-params: median 0.709 [0.657, 0.808] (n=15)
- gemini-3-flash workflow-distractor: median 0.735 [0.659, 0.775] (n=15)
- gemini-3-flash workflow-multi-export: median 0.800 [0.709, 0.958] (n=15)
- gemini-3-flash workflow-random: median 0.714 [0.621, 0.785] (n=15)
- gpt-5-mini workflow-conditional: median 0.785 [0.714, 0.882] (n=15)
- gpt-5-mini workflow-derived-params: median 0.769 [0.664, 0.908] (n=15)
- gpt-5-mini workflow-distractor: median 0.720 [0.641, 0.878] (n=15)
- gpt-5-mini workflow-multi-export: median 0.800 [0.687, 0.865] (n=15)
- gpt-5-mini workflow-random: median 0.745 [0.661, 0.882] (n=15)
- qwen3-4b workflow-conditional: median 0.732 [0.570, 0.741] (n=15)
- qwen3-4b workflow-derived-params: median 0.653 [0.493, 0.673] (n=15)
- qwen3-4b workflow-distractor: median 0.720 [0.634, 0.808] (n=15)
- qwen3-4b workflow-multi-export: median 0.764 [0.683, 0.848] (n=15)
- qwen3-4b workflow-random: median 0.720 [0.643, 0.854] (n=15)
- qwen3.5-4b workflow-conditional: median 0.800 [0.709, 0.831] (n=15)
- qwen3.5-4b workflow-derived-params: median 0.754 [0.687, 0.932] (n=13)
- qwen3.5-4b workflow-distractor: median 0.741 [0.659, 0.908] (n=15)
- qwen3.5-4b workflow-multi-export: median 0.793 [0.711, 0.878] (n=14)
- qwen3.5-4b workflow-random: median 0.770 [0.716, 0.920] (n=14)

## P4.1 -- difficulty trend (Page's L, decreasing = graded)

- gemini-3-flash [difficulty: workflow-random,workflow-derived-params,workflow-distractor,workflow-conditional,workflow-multi-export]: Page L=608.5, p=1; Friedman p=2.58e-05
- gpt-5-mini [difficulty: workflow-random,workflow-derived-params,workflow-distractor,workflow-conditional,workflow-multi-export]: Page L=645.0, p=0.939; Friedman p=0.00619
- qwen3-4b [difficulty: workflow-random,workflow-derived-params,workflow-distractor,workflow-conditional,workflow-multi-export]: Page L=656.0, p=0.837; Friedman p=0.00156
- qwen3.5-4b [difficulty: workflow-random,workflow-derived-params,workflow-distractor,workflow-conditional,workflow-multi-export]: Page L=480.5, p=0.823; Friedman p=0.182

## P4.1 -- pairwise (Wilcoxon signed-rank, BH-corrected)

- [model] gemini-3-flash vs gpt-5-mini / workflow-conditional: rank-biserial=+0.11, p=0.721, q=0.79   (n=15)
- [model] gemini-3-flash vs gpt-5-mini / workflow-derived-params: rank-biserial=-0.32, p=0.446, q=0.641   (n=15)
- [model] gemini-3-flash vs gpt-5-mini / workflow-distractor: rank-biserial=+0.12, p=0.696, q=0.79   (n=15)
- [model] gemini-3-flash vs gpt-5-mini / workflow-multi-export: rank-biserial=+1.00, p=0.0114, q=0.0583   (n=15)
- [model] gemini-3-flash vs gpt-5-mini / workflow-random: rank-biserial=-0.29, p=0.362, q=0.542   (n=15)
- [model] gemini-3-flash vs qwen3-4b / workflow-conditional: rank-biserial=+0.67, p=0.0215, q=0.0615   (n=15)
- [model] gemini-3-flash vs qwen3-4b / workflow-derived-params: rank-biserial=+0.75, p=0.0106, q=0.0583   (n=15)
- [model] gemini-3-flash vs qwen3-4b / workflow-distractor: rank-biserial=+0.16, p=0.592, q=0.778   (n=15)
- [model] gemini-3-flash vs qwen3-4b / workflow-multi-export: rank-biserial=+0.75, p=0.0105, q=0.0583   (n=15)
- [model] gemini-3-flash vs qwen3-4b / workflow-random: rank-biserial=-0.05, p=0.861, q=0.9   (n=15)
- [model] gemini-3-flash vs qwen3.5-4b / workflow-conditional: rank-biserial=-0.36, p=0.326, q=0.518   (n=15)
- [model] gemini-3-flash vs qwen3.5-4b / workflow-derived-params: rank-biserial=-0.29, p=0.492, q=0.686   (n=13)
- [model] gemini-3-flash vs qwen3.5-4b / workflow-distractor: rank-biserial=-0.56, p=0.073, q=0.168   (n=15)
- [model] gemini-3-flash vs qwen3.5-4b / workflow-multi-export: rank-biserial=+0.33, p=0.655, q=0.79   (n=14)
- [model] gemini-3-flash vs qwen3.5-4b / workflow-random: rank-biserial=-0.55, p=0.109, q=0.237   (n=14)
- [model] gpt-5-mini vs qwen3-4b / workflow-conditional: rank-biserial=+0.72, p=0.0145, q=0.0605   (n=15)
- [model] gpt-5-mini vs qwen3-4b / workflow-derived-params: rank-biserial=+0.97, p=0.00209, q=0.0481 * (n=15)
- [model] gpt-5-mini vs qwen3-4b / workflow-distractor: rank-biserial=+0.50, p=0.207, q=0.381   (n=15)
- [model] gpt-5-mini vs qwen3-4b / workflow-multi-export: rank-biserial=+0.38, p=0.221, q=0.391   (n=15)
- [model] gpt-5-mini vs qwen3-4b / workflow-random: rank-biserial=+0.39, p=0.247, q=0.421   (n=15)
- [model] gpt-5-mini vs qwen3.5-4b / workflow-conditional: rank-biserial=-0.13, p=0.72, q=0.79   (n=15)
- [model] gpt-5-mini vs qwen3.5-4b / workflow-derived-params: rank-biserial=-0.35, p=0.365, q=0.542   (n=13)
- [model] gpt-5-mini vs qwen3.5-4b / workflow-distractor: rank-biserial=-0.60, p=0.054, q=0.131   (n=15)
- [model] gpt-5-mini vs qwen3.5-4b / workflow-multi-export: rank-biserial=-0.61, p=0.121, q=0.242   (n=14)
- [model] gpt-5-mini vs qwen3.5-4b / workflow-random: rank-biserial=-0.56, p=0.113, q=0.237   (n=14)
- [model] qwen3-4b vs qwen3.5-4b / workflow-conditional: rank-biserial=-0.92, p=0.00178, q=0.0481 * (n=15)
- [model] qwen3-4b vs qwen3.5-4b / workflow-derived-params: rank-biserial=-0.85, p=0.00464, q=0.0533   (n=13)
- [model] qwen3-4b vs qwen3.5-4b / workflow-distractor: rank-biserial=-0.72, p=0.0143, q=0.0605   (n=15)
- [model] qwen3-4b vs qwen3.5-4b / workflow-multi-export: rank-biserial=-0.71, p=0.0184, q=0.0605   (n=14)
- [model] qwen3-4b vs qwen3.5-4b / workflow-random: rank-biserial=-0.81, p=0.00747, q=0.0572   (n=14)
- [tier] gemini-3-flash / workflow-random vs workflow-derived-params: rank-biserial=-0.09, p=0.783, q=0.838   (n=15)
- [tier] gemini-3-flash / workflow-derived-params vs workflow-distractor: rank-biserial=+0.35, p=0.306, q=0.502   (n=15)
- [tier] gemini-3-flash / workflow-distractor vs workflow-conditional: rank-biserial=-0.71, p=0.0227, q=0.0615   (n=15)
- [tier] gemini-3-flash / workflow-conditional vs workflow-multi-export: rank-biserial=-0.89, p=0.0198, q=0.0606   (n=15)
- [tier] gpt-5-mini / workflow-random vs workflow-derived-params: rank-biserial=+0.12, p=0.695, q=0.79   (n=15)
- [tier] gpt-5-mini / workflow-derived-params vs workflow-distractor: rank-biserial=+0.79, p=0.0184, q=0.0605   (n=15)
- [tier] gpt-5-mini / workflow-distractor vs workflow-conditional: rank-biserial=-0.91, p=0.00744, q=0.0572   (n=15)
- [tier] gpt-5-mini / workflow-conditional vs workflow-multi-export: rank-biserial=-0.03, p=0.929, q=0.95   (n=15)
- [tier] qwen3-4b / workflow-random vs workflow-derived-params: rank-biserial=+0.95, p=0.00369, q=0.0533   (n=15)
- [tier] qwen3-4b / workflow-derived-params vs workflow-distractor: rank-biserial=-0.82, p=0.0161, q=0.0605   (n=15)
- [tier] qwen3-4b / workflow-distractor vs workflow-conditional: rank-biserial=+0.47, p=0.133, q=0.254   (n=15)
- [tier] qwen3-4b / workflow-conditional vs workflow-multi-export: rank-biserial=-0.65, p=0.0267, q=0.0682   (n=15)
- [tier] qwen3.5-4b / workflow-random vs workflow-derived-params: rank-biserial=+0.40, p=0.625, q=0.79   (n=12)
- [tier] qwen3.5-4b / workflow-derived-params vs workflow-distractor: rank-biserial=+0.22, p=0.586, q=0.778   (n=13)
- [tier] qwen3.5-4b / workflow-distractor vs workflow-conditional: rank-biserial=-0.17, p=0.674, q=0.79   (n=15)
- [tier] qwen3.5-4b / workflow-conditional vs workflow-multi-export: rank-biserial=+0.00, p=1, q=1   (n=14)

## P4.1 -- discrimination (which sub-score carries the signal)

- gemini-3-flash stl_param_validation: pooled std=0.162, Friedman-across-tiers p=0.0916, saturated=False
- gemini-3-flash task_completion: pooled std=0.115, Friedman-across-tiers p=0.406, saturated=False
- gpt-5-mini stl_param_validation: pooled std=0.162, Friedman-across-tiers p=0.558, saturated=False
- gpt-5-mini task_completion: pooled std=0.115, Friedman-across-tiers p=0.406, saturated=False
- qwen3-4b stl_param_validation: pooled std=0.381, Friedman-across-tiers p=0.000193, saturated=False
- qwen3-4b task_completion: pooled std=0.421, Friedman-across-tiers p=7.58e-06, saturated=False
- qwen3.5-4b stl_param_validation: pooled std=0.315, Friedman-across-tiers p=0.0436, saturated=False
- qwen3.5-4b task_completion: pooled std=0.229, Friedman-across-tiers p=0.255, saturated=False
