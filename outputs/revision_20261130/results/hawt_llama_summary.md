# hawt_llama

counts: {'ref': 1608, 'cal': 804, 'test': 642}

| method | AUROC | 95% CI | paper AUROC | TPR@1%FPR | TPR@5%FPR |
|---|---|---|---|---|---|
| ms_rank | 0.947 | [0.931, 0.963] | 0.997 | 0.218 | 0.626 |
| ms_vote | 0.952 | [0.935, 0.967] | 0.999 | 0.000 | 0.720 |
| ms_logistic | 0.962 | [0.948, 0.975] | 0.997 | 0.492 | 0.710 |
| nsgk_kernel | 0.919 | [0.894, 0.942] | 0.984 | 0.084 | 0.377 |
| pooled_knn | 0.976 | [0.964, 0.986] | 1.000 | 0.670 | 0.763 |
| pooled_svm | 0.998 | [0.996, 0.999] | 1.000 | 0.944 | 0.981 |
| adjacent | 0.846 | [0.816, 0.877] | 0.938 | 0.115 | 0.302 |
| length_only | 0.898 | [0.869, 0.925] | 0.972 | 0.000 | 0.134 |

## length-matched AUROC

- experiments: pairs=16, ms_rank=0.902, ms_vote=0.840, ms_logistic=0.949, nsgk_kernel=0.855, pooled_knn=1.000, pooled_svm=1.000, adjacent=0.918, length_only=0.895
  overlap [350,736] words, 21H/107AI: ms_rank=0.923, ms_vote=0.887, ms_logistic=0.949, nsgk_kernel=0.903, pooled_knn=0.995, pooled_svm=0.998, adjacent=0.908, length_only=0.937
  length-decile stratified: ms_rank=0.889, ms_vote=0.920, ms_logistic=0.889, nsgk_kernel=0.811, pooled_knn=0.977, pooled_svm=0.990, adjacent=0.900, length_only=0.668
- introduction: pairs=27, ms_rank=0.771, ms_vote=0.800, ms_logistic=0.866, nsgk_kernel=0.679, pooled_knn=0.978, pooled_svm=0.997, adjacent=0.818, length_only=0.728
  overlap [350,584] words, 26H/107AI: ms_rank=0.881, ms_vote=0.866, ms_logistic=0.891, nsgk_kernel=0.880, pooled_knn=0.940, pooled_svm=0.994, adjacent=0.808, length_only=0.855
  length-decile stratified: ms_rank=0.893, ms_vote=0.869, ms_logistic=0.928, nsgk_kernel=0.775, pooled_knn=0.966, pooled_svm=0.994, adjacent=0.841, length_only=0.727
- method: pairs=22, ms_rank=0.760, ms_vote=0.798, ms_logistic=0.905, nsgk_kernel=0.655, pooled_knn=0.998, pooled_svm=1.000, adjacent=0.868, length_only=0.664
  overlap [354,886] words, 27H/107AI: ms_rank=0.915, ms_vote=0.913, ms_logistic=0.921, nsgk_kernel=0.892, pooled_knn=0.975, pooled_svm=1.000, adjacent=0.827, length_only=0.876
  length-decile stratified: ms_rank=0.942, ms_vote=0.992, ms_logistic=0.883, nsgk_kernel=0.617, pooled_knn=1.000, pooled_svm=1.000, adjacent=0.883, length_only=0.400