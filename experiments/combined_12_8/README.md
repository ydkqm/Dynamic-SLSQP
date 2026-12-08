# 第三部分的合并测试结果计算

本目录针对原来的 1,432 条验证和 1,432 条测试预测，按验证集在前、测试集在后，逐样本计算合并后的指标。计算不重新拟合模型，不应把已参与过模型开发的样本称为未触碰的独立盲测。

`recalculate.py` 可从用户提供的完整《主模型结果文件12.4.zip》读取主模型、融合、消融、集成方案与基线的逐分子预测，核对 SMILES、目标和顺序后重新计算每组与合并指标。`calculate_additional.py` 从同一压缩包导出机器学习与集成方案的合并预测、指标及来源哈希。所有输出应写到新建或空目录。

```bash
python experiments/combined_12_8/recalculate.py --reference-results-zip /path/to/主模型结果文件12.4.zip --output-dir /path/to/new_metrics
python experiments/combined_12_8/calculate_additional.py --reference-results-zip /path/to/主模型结果文件12.4.zip --output-dir /path/to/new_predictions
```

两个脚本依赖 NumPy 和 pandas，路径由参数指定，不依赖特定用户桌面。未提供相应逐样本预测的章节不会被伪造或由分组指标平均代替；NYAN 等文献模型的旧验证集选模问题需独立重训或明确排除。
