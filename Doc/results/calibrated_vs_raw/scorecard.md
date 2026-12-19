|           | benchmark                                   | original → calibrated                    | data             |
|:----------|:--------------------------------------------|:-----------------------------------------|:-----------------|
| Gain      | Whole-volume NLL                            | 0.01247 → 0.01145                        | 316, confirmed   |
| Gain      | Organ-region NLL                            | 1.013 → 0.869                            | 316, confirmed   |
| Gain      | Organ-region top-label ECE                  | 0.183 → 0.118                            | 316, confirmed   |
| Gain      | Organ-region tumor ECE                      | 0.114 → 0.095                            | 316, confirmed   |
| Gain      | Honesty gap, reviewer region                | 0.0324 → 0.0013                          | 49, exploratory  |
| Gain      | Tumor Dice over-estimate (bias)             | +0.151 → +0.010                          | 49, exploratory  |
| No change | Argmax Dice (kidney / tumor / cyst)         | identical in every patient               | 316, confirmed   |
| No change | Best achievable tumor Dice                  | 0.592 vs 0.593                           | 316, descriptive |
| No change | Precision at matched tumor recall (0.3–0.9) | Δ -0.012 to +0.038                       | 316, descriptive |
| No change | Ranking AURC, reviewer region               | 0.0282 vs 0.0269                         | 49, exploratory  |
| Cost      | Tumor recall at fixed cut-off 0.5           | 0.464 → 0.364 (needs lower cut-off)      | 316, descriptive |
| Cost      | Tumor recall / Dice at fixed cut-off 0.75   | recall 0.355 → 0.076, Dice 0.482 → 0.139 | 316, descriptive |
| Cost      | Whole-volume top-label / kidney ECE         | 0.00099 → 0.00106                        | 316, tiny        |
| Cost      | Kidney quality estimate MAE                 | 0.035 → 0.068 (pessimistic)              | 49, exploratory  |
| Cost      | Organ-region AURC (uses labels)             | 0.231 → 0.311 (confident misses)         | 49, exploratory  |
| Not fixed | Confident misses far from prediction        | outside the calibrated region by design  | 49, exploratory  |