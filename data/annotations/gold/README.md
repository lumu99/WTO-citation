# 正式 Gold（P0 终稿）

- `gold_350_v1.jsonl`：350 个原始锚点的最终状态；341 条 `in_scope` 有五类标签，9 条范围外标签为空。
- `gold_341_labeled_v1.jsonl`：仅包含 341 条有标签样本，供建模与评估。
- `gold_trainval_only_v3_v1.jsonl`：从当前 Gold 和冻结 split 派生的 train/val 输入，236+59=295 条；仅用于开发阶段，不替代正式 Gold。
- `gold_350_v1_manifest.json`：冻结 Gold 的数量、类别和哈希记录。

唯一正式范围及标签判据为 `docs/annotation_rules_gold_v1.md`；冻结划分为 `data/splits/split_dsgroup_v1.csv`。第一周试标表和模板已移至 `process/wto旧版本归档_2026-12-04/`，不用于当前训练。
