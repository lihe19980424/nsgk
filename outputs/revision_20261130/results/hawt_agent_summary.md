# hawt_agent

counts: {'ref': 1608, 'cal': 804, 'test': 642}

| method | AUROC | 95% CI | paper AUROC | TPR@1%FPR | TPR@5%FPR |
|---|---|---|---|---|---|
| ms_rank | 0.791 | [0.753, 0.832] | 0.904 | 0.006 | 0.072 |
| ms_vote | 0.852 | [0.823, 0.883] | 0.954 | 0.019 | 0.364 |
| nsgk_kernel | 0.869 | [0.837, 0.899] | 0.984 | 0.106 | 0.283 |
| pooled_knn | 0.998 | [0.995, 1.000] | 1.000 | 1.000 | 1.000 |
| pooled_svm | 1.000 | [1.000, 1.000] | 1.000 | 1.000 | 1.000 |
| adjacent | 0.714 | [0.673, 0.759] | 0.805 | 0.000 | 0.019 |
| length_only | 0.783 | [0.742, 0.824] | 0.926 | 0.000 | 0.000 |

## length-matched AUROC

- experiments: pairs=7, ms_rank=0.918, ms_vote=0.837, nsgk_kernel=1.000, pooled_knn=1.000, pooled_svm=1.000, adjacent=0.388, length_only=1.000
  overlap [552,639] words, 2H/107AI: ms_rank=0.696, ms_vote=0.650, nsgk_kernel=1.000, pooled_knn=1.000, pooled_svm=1.000, adjacent=0.640, length_only=1.000
  length-decile stratified: ms_rank=0.541, ms_vote=0.753, nsgk_kernel=0.600, pooled_knn=1.000, pooled_svm=1.000, adjacent=0.376, length_only=0.353
- introduction: pairs=26, ms_rank=0.615, ms_vote=0.729, nsgk_kernel=0.802, pooled_knn=0.981, pooled_svm=1.000, adjacent=0.842, length_only=0.692
  overlap [470,610] words, 21H/107AI: ms_rank=0.591, ms_vote=0.649, nsgk_kernel=0.779, pooled_knn=1.000, pooled_svm=1.000, adjacent=0.858, length_only=0.642
  length-decile stratified: ms_rank=0.739, ms_vote=0.761, nsgk_kernel=0.885, pooled_knn=1.000, pooled_svm=1.000, adjacent=0.786, length_only=0.827
- method: pairs=12, ms_rank=0.653, ms_vote=0.743, nsgk_kernel=0.479, pooled_knn=1.000, pooled_svm=1.000, adjacent=0.813, length_only=0.323
  overlap [584,680] words, 9H/107AI: ms_rank=0.618, ms_vote=0.763, nsgk_kernel=0.546, pooled_knn=1.000, pooled_svm=1.000, adjacent=0.833, length_only=0.341
  length-decile stratified: ms_rank=0.733, ms_vote=0.846, nsgk_kernel=0.817, pooled_knn=1.000, pooled_svm=1.000, adjacent=0.742, length_only=0.667
