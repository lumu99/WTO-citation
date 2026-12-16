# 模型比较与消融实验结果

这些数字全部来自已经过 C 核验的 39 组 val 预测。表头里的 split 是 val。它们不是测试集成绩。验证集在训练时还用于早停，所以不能当成没看过验证集的最终泛化结果。

五类支持数在 39 组里相同：ADOPT 47、DISTINGUISH 1、DEPART 2、RECITE 3、NEUTRAL 6。混淆矩阵在 `results/tables/week3_val_audit/confusion/`，每张合计 59。

单次模型的样本标准差写成 0，只因为没有第二个种子，不表示结果稳定。

## 主表

`results/tables/week3_analysis/B_main_val.csv`

`row_type=seed` 的每一行对应 `C_metrics_all.csv` 里的一组。`row_type=summary` 是三种子的均值和样本标准差，来自 `C_model_summary.csv`。逐类 F1、precision、recall 和支持数在 `results/tables/week3_analysis/B_per_class_val.csv`，同样只转写 C 的核验结果。summary 行里的逐类 F1 样本标准差，单一种子时为 0，不表示稳定。

| 模型 | 种子数 | val macro-F1 | val PR-AUC |
|---|---:|---:|---:|
| b0_logreg | 1 | 0.324 | 0.459 |
| b1_tfidf_svm | 1 | 0.260 | 0.333 |
| b2_bert | 3 | 0.209 ± 0.030 | 0.249 ± 0.021 |
| b2_roberta | 3 | 0.177 ± 0.000 | 0.224 ± 0.008 |
| b2_legalbert | 3 | 0.183 ± 0.008 | 0.225 ± 0.022 |
| b3_early_bert | 3 | 0.177 ± 0.001 | 0.255 ± 0.093 |
| b3_early_roberta | 3 | 0.178 ± 0.001 | 0.253 ± 0.028 |
| b3_early_legalbert | 3 | 0.217 ± 0.034 | 0.260 ± 0.067 |
| b3_late_bert | 3 | 0.327 ± 0.005 | 0.462 ± 0.003 |
| b3_late_roberta | 3 | 0.324 ± 0.000 | 0.459 |
| b3_late_legalbert | 3 | 0.327 ± 0.005 | 0.459 ± 0.006 |
| b4_fewshot | 1 | 0.177 | 不参与比较 |

B3 late 和 B0 接近。B2 和 B3 early 大多停在 0.18 附近。稀有类只有 1 到 3 条，macro-F1 会抖。

## 消融 A1–A4

`results/tables/week3_analysis/B_ablation_A1-A4_val.csv`

比较固定为同一个 seed 的 B3 early Legal-BERT：

- A1：去掉话语标记
- A2：去掉章节
- A3：去掉被引案件
- A4：同一套 early 融合里，Legal-BERT 减去普通 BERT

差值是全特征减去对照。三个种子的方向并不一致。A1 在 seed 2 上是负的，A2、A3、A4 在 seed 2 上是 0。不能据此说某一组特征稳定地有用，也不能据此在测试集上选模型。

## 融合

`results/tables/week3_analysis/B_fusion_val.csv`

每一行是同一骨干、同一 seed 的 late 减 early。9 行的 late 都高于 early，差值大约 0.09 到 0.16。这只是验证集上的描述。配对区间见 `B_paired_val.csv`，校正后没有一组成立为稳定差异。

## B4

B4 只保留硬标签 macro-F1，作为 few-shot 诊断。它的 `class_probs` 是脚本写死的占位分数，PR-AUC 不进入上表排名。
