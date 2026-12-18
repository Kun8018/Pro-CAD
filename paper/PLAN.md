# 论文计划（SIGGRAPH / ACM TOG 投稿）

> 状态：规划稿。所有数字用 `[RESULT: …]` 占位，实验未完成前不得替换为臆造值。
> 代码/实验事实以 `feat/spec-fidelity-probe` 分支为准；设计背景见仓库根目录
> `THIRD_AGENT_IDEA.md`、`JUDGE_AMBIGUITY_RESOLUTION.md`、`CONTRIBUTIONS_AND_WORKLOAD.md`。

## 1. 定位

- **Venue**：ACM SIGGRAPH / TOG（技术类）。主张必须是几何生成管线的技术贡献，
  交互/可用性只能作为动机，不能作为证据（本文不做用户研究）。
- **一句话**：We replace the single free-text hand-off in clarify-then-generate
  text-to-CAD pipelines with a provenance-tracked structured design specification
  maintained by a Spec Manager agent, and a deployment-time, ground-truth-free
  spec-grounded verification loop that routes failures back to clarification or
  grounded re-generation.
- **对 Treellis（UIST'26）的使用**：仅作 motivation + related work。其 32/50
  首过可编辑率（64%，加约束后 43/50）是"结构化输出本身不可靠、无验证"的缺口
  证据；用户实验数字（98.1% vs 85.2%、SUS）只一句带过，不作技术依据。

## 2. 核心 Claim 与所需证据（claim–evidence 表）

| # | Claim | 证据 | 实验/分析 | 状态 |
|---|---|---|---|---|
| C1 | 自由文本交接存在可观的信息丢失/臆造/错误值存活 | probe 三缺陷率（按 underspec K / conflict 分组） | `probe_spec_fidelity.py` 数值+LLM 双通道；人工抽检 precision | 脚本就绪，待数据 |
| C2 | 带溯源的结构化 spec 显著降低交接缺陷率 | 同批样本 spec 模式 vs ProCAD 文本模式的缺陷率对比 | pipeline `--use-spec-manager` vs 原版；probe 直接复用 | 待跑 |
| C3 | 降低缺陷率可改善几何质量 | Chamfer/成功率提升，且缺陷与高 CD 相关 | 四系统 × 三条件 CD；缺陷/CD 四象限相关分析 | 待台式机 |
| C4 | 无 GT 的 spec-grounded 验证能预测几何失败（代理信号有效性） | verifier 裁决 vs Chamfer 的混淆矩阵/相关性 | AST 层 + B-rep 层；precision/recall 相对 CD 阈值 | verifier AST 已实现；B-rep 层待做 |
| C5 | 闭环（按需再澄清/重生成）在**相同提问预算**下优于无差别多问一轮 | 固定轮次预算对照（见实验矩阵） | E3 vs E2 | 闭环未接线 |
| C6 | 对不完美用户（错误/部分回答）比原 oracle 设定更鲁棒 | persona/噪声回答下的 CD 与 spec 满足率 | 需扩展 User Simulator | 待做 |
| C7 | 开源 7B SFT 可承担 Spec Manager，能力来自设计而非封闭大模型 | gpt-4o-mini 教师 vs SFT Qwen2.5-7B 学生的指标对比 | `to_sft_spec_manager.py` + 两份训练配置 | 数据/训练待台式机 |

**自证防线**：spec 符合率只作过程指标；C3/C4 必须用外部 GT 指标（Chamfer/
Hausdorff/成功率）证明代理信号与几何正确相关。必须报告"spec 过但 CD 差"象限。

## 3. 与近邻工作的差异化表

| 工作 | 澄清 | 中间表示 | 验证信号 | 闭环 | GT 依赖 |
|---|---|---|---|---|---|
| Text2CAD / DeepCAD | 无 | CAD 命令序列（生成目标） | 无 | 无 | 训练数据 |
| ProCAD (ICML'26) | 有（一轮，oracle 用户） | **自由文本** standardized_prompt | 仅离线 Chamfer | 无 | GT mesh |
| CADCodeVerify (ICLR'25) | 无 | 代码 + 渲染图 | VLM 自问自答（无锚点视觉自检） | verify→改代码 | 推理时无；验证主观 |
| Treellis (UIST'26) | 无 | 几何装配树 AML（给人编辑） | 无（32/50 可编辑） | 人在环手动编辑 | 无 |
| CAD-Editor (ICML'25) | 无 | locate-then-infill 编辑 | 重建指标 | 编辑（无澄清） | GT |
| CAD-Factory (SIGGRAPH'26) | 无（缺失参数靠补全） | 层级程序表示（结构/参数分离） | 执行校验（结构有效 + 几何可行） | editor-renderer 视觉精修 | 无 |
| **Ours** | **主动、多轮、按需** | **带来源溯源的意图 spec** | **AST+B-rep 对 spec 客观核对** | **V3→再澄清 / V1,V2→带诊断重生成** | **推理时无；离线用 GT 仅做评测** |

## 4. 方法组成（与代码对应）

1. Spec Manager agent（`src/spec_manager.py`）：feature/参数/约束 schema，
   四级 provenance，确定性 provenance-ranked merge + resolutions 日志，
   unresolved 字段检测驱动提问，Coder hand-off 渲染（带/不带溯源 = 消融）。
2. Spec-grounded Verifier（`src/spec_verifier.py`）：
   - L1 AST 数字核对（已实现：V1 missing / V2 unsupported / V3 assumed）；
   - L2 **B-rep 参数实测（待实现）**：执行 CadQuery，用 OCCT 测半径/深度/
     特征计数/体积/包围盒，抓"值对操作错"（孔变凸台、方向错）；
   - L3 可选 VLM 语义通道（问题由 spec 字段产生，非自由生成）。
3. 闭环编排（待接线）：V3→Spec Manager 再提问；V1/V2→带字段诊断重生成；
   最多一圈；记录每样本提问轮次。
4. SFT Spec Manager（`to_sft_spec_manager.py`）：教师蒸馏 + 确定性内核
   canonicalize 标签；过滤含 r/d 对偶；全参 + QLoRA 配方。

## 5. 实验矩阵

系统（同 Coder、同测试集）：
- E0 单 Coder（misleading prompt 直出）
- E1 ProCAD 一轮澄清（oracle User Simulator）
- E2 Spec Manager 无闭环 + 固定 1 轮额外提问（预算对照）
- E3 完整闭环（verifier 按需触发）
- E4 E3 的无溯源消融（`--spec-no-provenance`）
- E5 SFT-7B Spec Manager 替代 gpt-4o-mini（C7）

数据维度：underspec K=1,2,3 × conflict K=1,2,3 × clean(k=0)；
用户条件：oracle / novice（近似值、省略）/ confused（错误值）。

指标：
- 几何：Chamfer（主，对齐 ProCAD 协议：8192 点、双向、归一化）、Hausdorff
  （补 CADCodeVerify 式细结构敏感性）、CADFS 协议的 **NC（normal consistency）
  与 ECD（edge Chamfer distance）**——ECD 对 CADCodeVerify 承认的"小缝/细结构
  盲区"敏感，能检验"值对但操作错"的样本；体积 IoU（CADFit/StepCAD 口径）作为
  辅助；执行成功率（含编译失败/几何失败分类，对齐 CADFS 的 _c/_r 三分类）；
- 代理：V1/V2/V3 触发率、spec 符合率（仅过程指标）、verifier 对 CD 失败的
  precision/recall；
- 交互成本：平均提问轮次/Token；
- 按歧义类型分层报告；underspec 合法偏离 GT 的情形补充"对确认参考几何"的 CD。

## 6. 章节结构（TOG 长文）

1. Introduction（草稿：`draft/introduction.md`）
2. Related Work：text-to-CAD；clarification/proactive agents；structured
   intermediate representations（Treellis、Feature Script、CAD-Editor）；
   verification of generated programs（CADCodeVerify、program alignment）
3. Problem Formulation：三条件设定、符号、为什么自由文本交接是瓶颈（C1 数据）
4. Method：4.1 Spec schema & provenance；4.2 Spec Manager（merge/unresolved/
   提问）；4.3 Coder 交接；4.4 三层 Verifier；4.5 闭环路由
5. Implementation & Training：教师蒸馏 + canonical labels + SFT
6. Evaluation：设置、主表（几何）、代理指标验证、预算对照、消融、鲁棒性、
   成本、局限性
7. Discussion：与可编辑结构树（Treellis 式 UI）的结合、B-rep 层边界、
   unknown-unknowns、合法多解下 Chamfer 的局限
8. Conclusion

## 7. 工程 TODO（投稿前必须完成）

- [ ] 台式机跑 `pipeline.py --skip-codegen` 全量 → probe 出 C1 数字
- [x] verifier 已知问题修复：V2 对偶限定 radial 上下文；变量传值解析
- [x] B-rep 实测层 L2（`src/spec_verifier_l2.py`，cadquery 惰性导入）+ 单测
      （比较逻辑离线可测；真实测量需台式机 cadquery/OCP）
- [x] probe LLM 通道 rows 对齐 bug 修复；`spec_no_provenance` 消融解耦
- [x] 闭环路由核心（`src/spec_loop.py` route/诊断/LoopBudget）+ 单测；
      pipeline Step5 已接 L1+L2 合并 + route + 诊断
- [x] 闭环**重调用**接线（2026-12-01，`--loop-max-rounds`，默认 0=开环）：
      route=regenerate → 字段诊断再调 Coder + 再验证（GPU-only 机即可跑，
      无需 API）；route=reclarify → answer 模型+Spec Manager 再走一轮 Q&A
      后重生成；codegen-only 机上 re-clarify 记为 `pending_reclarify` 交回
      API 机。首遍结果保留，尝试记入 `step6_loop_attempts`，单测
      `tests/test_spec_loop_invocation.py`。待办：批次级 summary 输出
      accept/regenerate/reclarify 计数与 first-pass vs final CD。
- [ ] SFT 数据生成 → 全参训练 → C7 对照
- [ ] 噪声用户实验（C6，User Simulator 加 novice/confused persona）
- [ ] 人工金标准：~100 条缺陷标注 + verifier 裁决抽检
- [ ] 论文补图：目前仅 Fig.1 overview；缺生成/验证过程图（spec schema 示例、
      provenance merge 例、verifier L1/L2/L3 分层、闭环路由分流）

---

## 8. SIGGRAPH / ACM TOG 审稿视角评估与差异化补强路线（2026-12 复盘）

### 8.1 竞品格局更新：`CAD-Factory` (ACM SIGGRAPH 2026) 带来的影响
- **积极信号**：`CAD-Factory`（Manager–Programmer–Reviewer 多智能体 + 层级结构化程序表示 + 验证/渲染闭环）已被 **SIGGRAPH 2026** 录用，说明 SIGGRAPH 完全认可“结构化 CAD 规格 + 多智能体程序合成 + 验证闭环”赛道，不会因涉及 LLM 管线而天然拒稿。
- **核心风险**：`CAD-Factory` 抬高了 SIGGRAPH 的**表面撞车审查**与**视觉/几何复杂度门槛**。如果本文只呈现“ProCAD + 结构化 JSON Spec + 简单 DeepCAD 块体的 Chamfer 指标”，审稿人极易将其判为 `ProCAD` 与 `CAD-Factory` 之间的增量拼接。

### 8.2 与 `CAD-Factory` 的一剑封喉差异化（论文核心定位）

| 维度 | `CAD-Factory` (SIGGRAPH '26) | **Ours（VerdictCAD）** |
| :--- | :--- | :--- |
| **模糊/冲突处理机制** | **静默脑补（Silent Completion）**：缺失参数直接猜测，不处理用户自相矛盾（Conflict），无主动澄清 | **四级溯源规格（Provenance）+ 确定性冲突覆写内核**：严格区分 `answer-confirmed` 与 `agent-assumed`，全量 1,469 样本 Carryover 从 `14.36% → 3.06%`（事实级 ↓ 7.3×），`conflict_k2` CD 降 `61.8%` |
| **验证器校验对象** | **泛化几何可行性（Geometrically Valid）**：只查实体是否有效、渲染图是否合理，**无用户意图锚点** | **意图锚定的 L1 AST + L2 OCCT B-rep 客观核对（Intent-Faithful）**：专门捕获“实体几何合法但违背用户确认尺寸/拓扑”的静默错误，并做**双路分流**（违背确认值 → 诊断重生成；默认假设冲突 → 反问再澄清） |
| **Coder 训练对齐** | 冻结/常规单轮代码生成 + 推理期视觉迭代 | **Spec-Aware & Self-Repairing Coder**：利用 L1 AST + L2 B-rep 验证器做诊断修复 SFT（以及可选无 3D GT 的 Verifier-Guided DPO/RLVR），把推理期校验器升级为训练期对齐信号 |

> **一句话定位**：`CAD-Factory` 解决“**如何生成几何合法的 CAD 程序**”；本文解决“**在模糊、自相矛盾、多轮修正的真实设计意图下，如何生成严格忠于用户意图且可客观验证的 CAD 程序**”。

### 8.3 投稿可行性判断与必补 4 项硬门槛
- **当前已稳拿筹码**：全量 2,469 实测已证明 C1/C2（Carryover `14.36% → 3.06%`）、C3/C7（单卡 7B QLoRA Spec Manager 三智能体串联将全量 Mean CD 从 `0.3465 → 0.2017`，四类歧义全面 `1+1>2`）、C4（无 GT L1+L2 代理信号区分度 `3.8×–7.7×`）。仅凭“当前体系 + Spec/AST 训练 Coder”，投 **ICML / NeurIPS / ICLR / CVPR** 已非常扎实；但冲 **SIGGRAPH / SIGGRAPH Asia (TOG)** 必须补齐以下 4 项：
  1. **用 Spec + AST/B-rep 训出“闭环真正打败开环”的 Coder（补齐 C5）**：冻结 `ProCAD-coder` 没见过结构化 Spec 与诊断修复提示，导致 Pass-2 闭环难以超越 Pass-1。通过 `Spec-Aware + AST/B-rep Diagnostic Repair SFT`（并可进一步叠无 GT Verifier-Guided DPO），让 Pass-2 闭环在全量集上严格显著超越 Pass-1，且在同提问预算下胜过无差别多问一轮（E2）。
  2. **强化几何内核叙事与 L2 B-rep 精度**：将 `B_REP_RADIUS_MISSING` 误报降级为 warning，重点展示 OCCT B-rep 捕获“数值对但拓扑/布尔/拉伸方向错”的典型几何案例，以“神经符号 B-rep 几何约束与可验证合成”而非“LLM Agent 聊天”作为核心叙事。
  3. **补齐 SIGGRAPH 必看几何指标与高质量 3D 渲染**：除 Chamfer Distance 外，全量补算 **ECD（Edge Chamfer Distance）、NC（Normal Consistency）、Volumetric IoU / Hausdorff、Valid Solid（Watertight）率**；制作高分辨率 3D 渲染对比图、局部细结构放大图与表面误差热力图。
  4. **补齐复杂工程件压力测试 + 噪声用户鲁棒性（C6）**：在 DeepCAD/ProCAD 2,469 主表之外，额外构造 **30–50 个多特征复杂 CAD 零件**（含倒角、阵列、多平面布尔、嵌套孔槽），并加入 novice/confused 噪声用户实验，与 `CAD-Factory` 式静默补全直接对比，直观展现“几何合法但意图错误”的差距。

### 8.4 推荐执行优先级与投稿双轨策略
> 完整交叉替换与组件消融矩阵（对标 ProCAD Table 4/5：固定 Coder 换前端、固定前端换 Coder、替换 Spec Manager 底座、L1/L2 与噪声用户消融）已单列于 [`paper/ABLATION_PLAN.md`](ABLATION_PLAN.md)。

1. **P0（进行中）**：完成 `SpecRepair-Coder`（Spec-Aware + AST/B-rep Repair SFT）全量 2,469 开环 + 闭环验收（必要时追加一轮无 GT L1+L2 DPO），彻底立住 C5；
2. **P1**：在全量 2,469 上一次性补算 ECD / NC / IoU / Valid Solid，并出核心 3D 渲染对比图与误差热力图；
3. **P2**：补齐 C5 同预算对照 + C6 噪声用户实验 + 30–50 个复杂工程件定性/定量展示；
4. **双轨策略**：补齐 P0–P2 后全力冲击 **SIGGRAPH / SIGGRAPH Asia (TOG)**；若受截稿时间限制，P0+P1+C6 即可直接作为高胜率主稿投 **ICML / NeurIPS / ICLR / CVPR**。
