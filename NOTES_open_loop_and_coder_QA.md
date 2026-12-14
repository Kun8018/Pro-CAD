# 答辩 / 报告补充说明：两个被问到的问题 + 2,469 数据集位置

> 对应 NLP 个人报告第 7 节。本文件是中文笔记，方便口头答辩和后续补实验。

## Q1. 有了 Spec Manager，为什么还需要 ProCAD-coder？不能把 Spec 直接转成 CadQuery 吗？

**核心：Spec 是"声明式意图"（要满足哪些尺寸），CadQuery 是"命令式拓扑构造"（B-rep 内核怎么一步步造出实体）。**

1. **拓扑查询与三维坐标变换无法靠固定模板编译**
   - Spec 只记录语义特征和定性位置（如 `hole_1` 在 `base_plate` 上、与 `flange_ring` 同心），不是完整 CSG 树。
   - CadQuery 需要：面/边选择（`.faces(">Z")`）、工作平面原点与法向（正/负拉伸）、布尔先后顺序、任意多边形草图的线段闭合（`.segment(...).assemble()`）。
   - 这些空间推理由在大量 CAD 程序上微调过的 Coder 完成。
2. **保持两种表示分离，验证才有意义**
   - 若 Spec Manager 直接输出可编译的代码树，它就变成了第二个代码生成器：澄清问答（语义级，如"孔半径改 7 mm"）无法在代码树上做干净的溯源合并。
   - L1（代码对规格）和 L2（B-rep 实测对规格）要求"契约 s"与"实现 c"是两份独立表示，否则是自己核对自己。

> 注意：这是设计层面的论证，不是消融实验结果。如果老师追问"有没有实测证明"，诚实的回答是：没有做"规则编译器 vs 神经 Coder"的对照实验。

## Q2. 只加 Spec Manager、开环时为什么不如原论文？

数据（`test80`，单位 ×10⁻³）：Spec-SFT 10.185；Pass 1 Hybrid 2.693；Pass 2（一轮闭环）1.013；Clean 上界 0.085。

可能原因（**以下是我们的分析判断，尚未逐条用实验隔离验证**）：

1. **Coder 冻结，没在结构化 Spec 上微调。** ProCAD-coder 训练时见的是自然语言改写；纯结构化输入分布偏移（执行率仅 53.8%）。Hybrid 提示把执行率拉回 98.8%，但里面仍含原始误导描述。
2. **均值被少数离群样本拉高。** Pass 1 的中位数 0.105，接近 Clean 上界 0.082；如 `underspec_k2` 中位数 0.079、均值 7.023。
3. **测试集构成不同。** `test80` 全是误导样本；原论文 2,469 条里有 1,000 条（40.5%）是干净样本，直接对比未加权均值不公平。另外我们的 7B 与 Coder 都是 4-bit 量化（量化影响未单独测量）。
4. **设计取舍。** 自由文本改写开环更顺，但不可验证；Spec 换来可机检的字段溯源（carryover 26.25% → 5.00%），并支撑闭环。

### 报告/答辩中需要谨慎的点
- "加了 Spec 至少不该比原来差"这个直觉合理。目前**没有**在同一 80 条上跑原 ProCAD 流水线（Clarifier 改写 → Coder）作为同条件基线。表里的 E0 是"未澄清"基线，不是原论文方法。
- 报告中的"加权等效值"（2.430 → 0.914）是用脚本里的分层权重外推的，**不是**真正跑完 2,469 条的结果。
- 26.25% 这个 carryover 基线我没在仓库里找到生成脚本，建议你确认出处。

## 2,469 数据集位置（已核实）

测试集在这两个目录（2,469 条、1,000 个 UID；underspec_k1 427、underspec_k2 638、conflict_k1 314、conflict_k2 90、干净 1,000）：

- `/Users/kun/Downloads/ProCAD_original_plus_spec/selected_misleading_samples_test`
- `/Users/kun/Downloads/ProCAD_original_plus_spec_provenance/selected_misleading_samples_test`（多一个 `spec_provenance` 字段）

同目录还有 `improved.json`（干净样本与真值代码）、`selected_misleading_samples_train`、`train_val_test.json`、`split_uid_manifest.json`。

`Pro-CAD/dataset/` 下目前**没有**这些文件（脚本默认读 `dataset/selected_misleading_samples_test`），跑全量前需要先复制，或设置 `MISLEADING_JSON` 环境变量。

## 后续待办（有空/有算力时）
1. 把测试集放到 `Pro-CAD/dataset/`，跑完整 2,469 条，替换报告里的"加权等效"数字。
2. 在同一批样本上补跑原 ProCAD 流水线（Clarifier → Coder），得到真正的同条件基线。
3. 可选：在结构化 Spec 上微调 Coder 做对照，验证"分布偏移"这一解释。
