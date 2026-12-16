# 模型实现状态

- B0、B1、B2：项目原有实现。
- B3：`b3_fusion.py`，从 B任务3交付包迁入，使用 early/late 特征融合和 A1–A3 可配置消融。依赖当前 `b2_transformer.py` 的 tokenizer/编码接口、`common.py` 和 `src/features/structural.py`。
- B4：`b4_fewshot.py`，从 B任务3交付包迁入，few-shot 生成式分类实现。资源允许时运行；其固定占位 `class_probs` 不可用于模型间 PR-AUC 比较。

迁入来源：用户提供的 `B任务3交付.zip`。旧 `run_task3.py` 未迁入，因为它写死旧机器路径并将 test 作为默认最终评估。旧 ZIP 中预测和指标不是当前 Gold/split 结果。

第三周 val 候选有 39 组，C 已通过独立 ID、标签/概率、指标和混淆矩阵核验。运行模型应使用当前 `data/annotations/gold/gold_341_labeled_v1.jsonl`、`data/splits/split_dsgroup_v1.csv` 和 `exp/configs/` 配置；test 只有在协议签锁后才开放。
