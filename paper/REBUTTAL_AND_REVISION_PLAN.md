# SIGGRAPH / ACM TOG 审稿意见改进与 Rebuttal 总规划

**稿件标题（拟修订）**：*Grounded Before Drawn: Provenance-Tracked Specifications and Ground-Truth-Free Verification for Text-to-CAD Systems*  
**当前审稿结论**：`Weak Reject`（Confidence: 4/5）  
**核心目标**：精准击穿审稿人指出的三大“翻盘门槛（Weak Reject → Weak Accept / Accept）”，同步逐条回复 Q1–Q5 与 9 项 Minor Issues。

---

## 0. 审稿意见全景诊断与现有资产盘点

审稿人高度认可问题重要性（4/5）、确定性 Spec 管理设计、2,469 样本评测规模与可复现性（4/5），但给出了 3 个决定性的 **Gatekeepers（翻盘必要条件）**：
1. **更严谨的验证算法与理论形式化（W1, W2, Q1, Q3, Q4）**：建立结构化设计意图 $S$ 与执行后 B-rep 实体 $G$ 之间的**特征级语义对应算法 $\phi: S \to \mathcal{E}(G)$**（不仅是全局维度检查），升级 L1 AST 数据流分析并量化覆盖率与 `Uncertain` 比例。
2. **更强的几何可视化、失败分类与基线对照（W4, W5, W6, Q5）**：补充高质量 3D 渲染与失败案例分类图（含 L1/L2 互补案例）、补齐强基线（无溯源 IR、JSON+LLM Reviewer、执行反馈修复、无条件重生成）以及主表与闭环增益的配对统计显著性检验和推理耗时/显存开销表。
3. **真实不完美/对抗用户交互与概念边界澄清（W3, W7, W8, W9, Q2）**：走出 Gold-Answer 协议，测试漏答、模糊/单位换算、误报与对抗/物理矛盾确认；明确区分**规范保真度、用户意图保真度、工程物理合理性与几何相似度**。

### 已有可直接纳入的新资产（审稿人审阅的 `main.pdf` 中尚未包含）
| 已有资产 | 路径 | 对应解决的审稿点 |
| :--- | :--- | :--- |
| **W1 不完美在线用户评测**（`gpt-6.3-astra`, 400×4=1,600 对话，含 Bootstrap 95% CI 与 `Corr%` 审计） | `saves/eval_results/w1_imperfect_user/w1_imperfect_user_summary.json` & `.tex` | **直接解决 W3 / Q2 的 80%**（`cooperative`/`vague`/`missing`/`erroneous` 四类画像） |
| **5×10 首页 3D CAD Teaser 对比图** | `paper/figures/fig_teaser_cad.{png,pdf}` | **部分解决 W5**（视觉证据与首页图形学呈现） |
| **L1 语义 AST + L2 OCCT B-rep 架构图（含真实 3D 渲染）** | `paper/figures/fig_ast_verifier_pipeline.{png,pdf}` | **部分解决 W2 / W5** |
| **Track A1/A2 消融**（`SpecRepair-Coder` 交叉替换 + L1 vs L2 vs L1+L2 离线消融 N=1,469） | `saves/eval_results/track_a_ablations_2469/` & `track_a_l1_l2_ablation.json` | **支撑 W2 / W4** |

---

## 1. 分阶段改进执行计划（按 ROI 与优先级排序）

### Phase 1（P0，立即执行，零/极低 API 成本）：核心算法升级与形式化（攻克 W1, W2, Q1, Q3, Q4）

#### 1.1 形式化特征级语义对应算法 $\phi: S \to \mathcal{E}(G)$（攻克 W1, W2 Problem A/B, Q1）
- **理论定义（写入 `formulation.tex` / `method.tex`）**：
  - 将确认规范定义为有向特征约束图 $S = (V_S, E_S)$，其中每个特征节点 $f_i = (\tau_i, \{ (p_{ij}, v_{ij}, \pi_{ij}) \}, \mathbf{c}_i^{\text{ref}}, \sigma_i)$ 包含特征类型 $\tau_i$、带溯源参数集合、相对空间锚点 $\mathbf{c}_i^{\text{ref}}$ 及布尔极性 $\sigma_i \in \{+1\text{ (additive)}, -1\text{ (subtractive)}\}$，边 $E_S$ 编码父子依附、同心/对称/偏移与参数依赖关系。
  - 将 L2 执行结果 $G$ 解析为 B-rep 特征实体集 $\mathcal{E}(G) = \{e_k\}$，每个实体由 OCCT 拓扑与几何属性刻画：（类型、尺寸签名、3D 质心相对局部坐标系偏移 $\hat{\mathbf{c}}_k$、由面法向与实体内外测试确定的布尔极性 $\hat{\sigma}_k$）。
  - 将验证建模为**带类型与极性约束的最小代价二分图匹配（Hungarian / Min-Cost Assignment）**：
    $$\phi^* = \arg\min_{\phi \in \mathcal{M}(V_S, \mathcal{E}(G))} \sum_{i} \left( \lambda_d \cdot \delta_{\text{dim}}(f_i, \phi(f_i)) + \lambda_p \cdot \delta_{\text{pos}}(\mathbf{c}_i^{\text{ref}}, \hat{\mathbf{c}}_{\phi(f_i)}) + \lambda_b \cdot \mathbb{I}[\sigma_i \neq \hat{\sigma}_{\phi(f_i)}] \right)$$
  - 当存在多个近等代价匹配（$\Delta \text{cost} < \epsilon_{\text{amb}}$）时，显式触发**多特征歧义（Multi-Feature Ambiguity）→ `Uncertain`**，而非盲目位置回退（直接回应 Section 5 的 Feature identity fallback）。
- **代码实现（升级 `src/spec_verifier_l2.py`）**：
  - 在 OCCT B-rep 提取中新增：① 每个圆柱/孔/凸台面的 3D 质心与归一化相对位置（相对主基座包围盒中心/边界的距离）；② 圆柱面/槽面法向点积判定布尔极性（凸台 `+1` vs 孔洞 `-1`）；③ `scipy.optimize.linear_sum_assignment` 二分图匹配与歧义检测。
- **特征级对应评测实验（回应 Q1 要求）**：
  - 构造 **200 样本可控几何扰动基准（Synthetic Feature-Correspondence Benchmark）**，包含 5 类精确扰动：① **孔位互换**（尺寸全对、位置互换 — 审稿人 Problem A 原题）；② **布尔极性反转**（拉伸加料误写成切除，尺寸全对 — W5 审稿人示例）；③ **单特征尺寸偏移**；④ **特征数量增删**；⑤ **等价不同建模顺序（Valid Alternative Construction）**（检验误报率 FPR）。
  - 报告 **Feature-Level Precision / Recall / F1**，并与“仅全局维度审计（No-Correspondence Baseline）”对照。

#### 1.2 L1 AST 符号常量折叠与数据流传播 + 全量覆盖率统计（攻克 W2 Problem C, Q4, Section 5）
- **代码升级（`src/spec_verifier.py`）**：
  - 新增轻量级过程内 **符号环境与常量折叠（Intra-procedural Def-Use & Constant Folding）**：追踪赋值链（如 `plate_width = 100; hole_diameter = plate_width / 8`）、变量别名、简单表达式（`+ - * / **`）、元组解包及无副作用简单辅助函数参数替换。
  - 明确划定不支持语法边界（动态循环变量、条件分支未定、外部库数值计算）并标记具体 `Uncertain` 原因码。
- **全量统计实验（回应 Q4 & Section 5）**：
  - 在全部 2,469 条生成代码（以及升级前后对比）上统计：① **AST 参数解析覆盖率**（升级前 vs 升级后）；② **`Uncertain` 触发率**及其按构造类型（变量别名、算术表达式、循环、条件、辅助函数）的分布；③ 按模型复杂度（特征数/代码行数）分层的 `Uncertain` 分布；④ `Uncertain` 导致的有效程序误拒率（确认不误拒合法程序）。

#### 1.3 理论性质与四层概念体系（攻克 W1, W7, Q3）
- 在 `formulation.tex` 新增 **Proposition 1（Monotonic Provenance Dominance & Auditability）** 与 **Proposition 2（Soundness-with-Abstention under Ground-Truth-Free Verification）**，形式化论证在已知特征对应且无 `Uncertain` 弃权时，L1+L2 联合验证对已确认参数违约的检出下界。
- 明确定义并全文统一四层概念（回应 W7 & Minor #3）：
  1. **Specification Fidelity**（规范保真度：代码/B-rep 是否忠实于最终 Spec）；
  2. **User-Intent Fidelity**（用户意图保真度：最终 Spec 是否准确反映真实用户意图）；
  3. **Engineering / Physical Validity**（工程物理合理性：几何是否无自交、无超界孔洞、可制造）；
  4. **Geometric Similarity**（几何相似度：与 GT 的 Chamfer Distance）。

---

### Phase 2（P0，低成本/快速）：统计严谨性、误差分析与运行时开销（攻克 W6, Q5, Section 6）

#### 2.1 全量 2,469 统计显著性检验与分层误差分析（回应 W6, Q5, Minor #5）
- 编写零 API 脚本对现有 2,469 JSONL 缓存计算：
  - 主表所有核心对比（`Three-Agent` vs `ProCAD-clarifier`、`Spec Manager` vs `ProCAD`、Pass-1 vs Pass-2）的 **Paired Bootstrap 95% CI（10,000 resamples）** 与 **Wilcoxon Signed-Rank Test $p$-value**。
  - 闭环修复（Pass-2）的 **逐样本 CD 分布（箱线/ECDF）**、净胜率 95% CI、**退化案例（Regressions）归因分析**，以及与 **无条件全量 Pass-2 重生成** 和 **随机修复** 基线的对比（回应 W6）。
  - 专门分析 **`clean_k0`（1,000 条无歧义样本）** 与 **`underspec_k1/k2`** 上 standalone Spec Manager 弱于 ProCAD-clarifier 的原因（结构化压缩丢失冻结 Coder 依赖的叙述性上下文分布），并展示 Three-Agent Cascade 如何完全消除该退化（回应 Q5）。

#### 2.2 完整推理耗时、Token 与显存开销表（回应 Section 6）
- 在 RTX 3080 (10 GB) + CPU 环境下实测并制表报告：
  - 单样本平均 / P50 / P95 延迟拆分：**Spec Manager 推理**、**L1 AST 静态验证（ms 级）**、**L2 OCCT 执行与 B-rep 匹配**、**Coder 生成**、**总端到端延迟**；
  - LLM 调用次数、平均输入/输出 Token 数、峰值 GPU 显存（VRAM）、CPU 型号与精确 **CadQuery / OCCT 版本**（同步解决 Minor #7）。

---

### Phase 3（P1，使用现有 `gpt-6.3-astra` API）：补齐强基线与对抗用户实验（攻克 W3, W4, W7, Q2）

#### 3.1 W1 不完美用户评测集成 + 对抗/物理矛盾确认实验（回应 W3, W7, Q2）
- 将已完成的 **1,600 场 `gpt-6.3-astra` 不完美用户评测**（`cooperative` / `vague` / `missing` / `erroneous`）直接纳入主文新章节。
- **新增第 5 类画像：`adversarial`（100 样本对抗/物理矛盾确认）**：模拟用户给出违反物理常识或自相矛盾的确认（例如确认孔径大于板宽、切除深度大于厚度的 10 倍、或前后两轮自相矛盾）。
- **新增轻量化 Engineering Sanity Guard（物理合理性护栏）**：在 Provenance 合并层之后增加非破坏性物理边界检查（如 `hole_diameter < host_min_span`、`cut_depth <= host_thickness` 等）。当最高优先级的 `Answer-confirmed` 值触发物理违约时，**不静默采纳，而是降级为 `Conflict-Flagged` 并触发二次确认**——直接回应审稿人 Q2 与 W7 最尖锐的追问（“错误的用户确认如何不成为权威错误规范”）。
- **Adaptive Routing（可选加分项）**：在 Three-Agent 中加入 Clarifier 输出完整度检测，当 `missing` 画像下 Clarifier 输出残缺/乱码时自动回退至 Spec Manager 独立路径，进一步拉高 `ALL_PERSONAS` 表现。

#### 3.2 补齐 W4 要求的 4 个强对比基线（在 `stratified400` 同口径下）
| 新增基线 | 目的（对应 W4 要求） | 预计成本 |
| :--- | :--- | :--- |
| **B1. Structured-IR without Provenance**（扩充至 `stratified400`） | 严格隔离“确定性溯源合并”与“结构化上下文”各自贡献 | 仅本地 GPU |
| **B2. JSON Spec + LLM-as-Reviewer (`gpt-6.3-astra`)** | 证明我们的确定性 L1+L2 零 API 验证器在检出精度、延迟和成本上优于前沿 LLM 审阅器 | ~400 API calls |
| **B3. Execution-Feedback-Only Repair** | 证明 Spec 驱动的语义修复显著优于仅靠 Python/OCCT 报错信息的传统自修复 | 仅本地 GPU |
| **B4. Stronger Frontier CAD Agent (`gpt-6.3-astra` Coder / Clarifier, Track B)** | 同等交互预算下对比前沿闭源大模型，证明开源 7B + Spec 架构的竞争力与可迁移性 | ~400–800 API calls |

---

### Phase 4（P1，图形学视觉与泛化补强）：高质量可视化与泛化探测（攻克 W5, W8, W9, Section 7）

#### 4.1 审稿人点名要求的“端到端定性对比与失败分类图”（攻克 W5 & Section 7）
- 制作 **2 张 SIGGRAPH 级高质量视觉图**：
  1. **Page-1 Teaser**：将已生成的 `fig_teaser_cad.pdf`（5×10 对比图）正式放入 `main.tex` 首页。
  2. **Verifier Capability & Failure Taxonomy Figure（新增）**：按审稿人 Section 7 要求的完整链路（Prompt → Q&A → Spec → CadQuery 片段 → 3D 渲染 B-rep → L1/L2 Verdict → GT 对比），展示 6 个典型案例：
     - Case 1：**L1 Pass / L2 Catch**（尺寸数字正确但空间位置错误或布尔极性错误）；
     - Case 2：**L2 Pass / L1 Catch**（代码变量绑定错误但碰巧几何包围盒近似，或参数语义错配）；
     - Case 3：**Feature-Position Swap**（新二分图匹配成功检出）；
     - Case 4：**Multi-Feature Ambiguity**（触发 `Uncertain` 安全弃权）；
     - Case 5：**Imperfect/Vague User Closed-Loop Rescue**（单位换算错误经闭环修复）；
     - Case 6：**Honest Failure Mode**（用户未声明特征错误或复杂自由曲面超出支持范围）。
- 同步撰写系统性 **Failure-Case Taxonomy** 表格（覆盖审稿人 Section 7 列出的全部 8 类失败模式及占比）。

#### 4.2 复杂 CAD 与域外泛化探测 + 诚实边界收紧（攻克 W8, W9）
- 构建 **30–50 个复杂 CadQuery 样本探测集**（含 `fillet`/`chamfer`、`loft`/`sweep`、循环阵列 `for`、辅助函数、多特征复杂零件，且采用与 ProCAD 显著不同的自然语言描述），评估：① 蒸馏 7B Spec Manager 在域外表达上的提取准确率；② L1+L2 验证器的覆盖率与 `Uncertain` 优雅降级率。
- 在摘要、引言与局限性章节**主动收紧声称边界**（明确限定当前 B-rep 匹配针对参数化机械特征/草图-拉伸/孔洞/倒角实体，多体装配与自由曲面为未来工作），消除审稿人“overclaim”反感。
- **可选加分**：制作 2 分钟 **Supplemental Video**（展示交互式澄清 → Spec 溯源追踪 → L1/L2 实时验证高亮报错 → 闭环修复的 3D 变化过程），直接补齐审稿人提到的“No supplemental video”。

---

### Phase 5（P0，文本精修）：9 项 Minor Issues & Typos 清零

1. **标题**：改为 *Grounded Before Drawn: Provenance-Tracked Specifications and Ground-Truth-Free Verification for Text-to-CAD Systems*。
2. **术语格式**：正文彻底清除 `answeR-confiRmed`、`ConfiRmedValueMissing`、`UnsuppoRtedLiteRal` 等异常大小写标识符，正文用自然学术术语（如 *answer-confirmed*, *confirmed-value missing*），仅在附录代码清单中使用代码标识符。
3. **概念统一**：严格区分并统一 *specification fidelity*、*user-intent fidelity*、*engineering validity*、*geometric similarity*。
4. **Feature Graph 数学化**：在 Section 4.1 明确定义图结构 $S=(V_S, E_S)$、边类型与不变量，以及同级溯源更新的时间戳/冲突语义与单位换算容差策略（回应 Section 5）。
5. **主表置信区间**：为所有核心 Chamfer Distance 改进补充 95% Bootstrap CI 与配对检验 $p$ 值。
6. **Table 6 分母一致性**：显式说明 Pass-1（1,454 有效 + 15 失败 = 1,469）与 Pass-2 挽救 1 例后（1,455 有效）的对应关系，修正 `2,454` vs `2,469` 笔误。
7. **环境与复现细节**：列出精确 OCCT / CadQuery 版本、Python/PyTorch 版本、GPU/CPU 型号及推理超参数。
8. **参考文献**：核查所有 2026 文献发表状态并补充稳定 arXiv/DOI 链接。
9. **Limitations 扩展**：明确讨论“溯源正确 $\neq$ 工程物理正确”的边界及 Engineering Sanity Guard 的作用范围。

---

## 2. Rebuttal 逐题应答策略（Q1–Q5 话术框架）

| 审稿问题 | 核心回复策略（用新算法 + 新数据直接闭环） |
| :--- | :--- |
| **Q1. 特征级几何对应算法** | 给出新形式化的**带类型/位置/布尔极性约束的最小代价二分图匹配 $\phi: S \to \mathcal{E}(G)$** 及歧义 `Uncertain` 机制；附上 **200 样本可控扰动基准**（含孔位互换、布尔反转、等价建模顺序）的 Feature-Level Precision/Recall/F1 表格，直接正面回答 Problem A/B。 |
| **Q2. 不完美/错误用户回答** | 呈现已完成的 **1,600 场 `gpt-6.3-astra` 四画像在线用户评测**（`cooperative` ↓47.2%，`vague` 闭环 ↓64.3% 且轮次更少，`missing` Spec Manager 7.89× 碾压 ProCAD，`Corr%` 降 16.6×）；并呈现新增的 **`adversarial` 物理矛盾确认实验 + Engineering Sanity Guard**，证明错误确认会被拦截而非盲目成为权威规范。 |
| **Q3. 超越工程集成的算法贡献** | 提炼三大不可约简的算法贡献：① **带溯源格与物理护栏的确定性规范合并演算**（形式化单调溯源支配性）；② **无真值特征级语义对应 $\phi: S \to \mathcal{E}(G)$ 与 `Uncertain` 弃权健全性**（将“规范保真度”转化为可计算的部署期几何可靠性代理）；③ **故障归因闭环路由**（在信息缺失与代码实现错误间做因果分流）。并坦诚收紧定位。 |
| **Q4. 真实 CadQuery 泛化与 AST 覆盖率** | 汇报 L1 AST 升级（常量折叠 + 过程内数据流传播）前后的 **2,469 全量解析覆盖率与 `Uncertain` 分层统计**，以及 **30–50 复杂 CAD（循环/辅助函数/倒角/放样）探测集**结果，量化展示高覆盖率与低误拒率。 |
| **Q5. 统计显著性与分层误差分析** | 给出主表与闭环修复的 **10,000 次 Paired Bootstrap 95% CI 与 Wilcoxon $p$ 值**、Pass-2 退化案例拆解、以及 `clean_k0` 与 `underspec` 误差根因分析（解释为何 standalone 失分而 Three-Agent 全胜）。 |

---

## 3. 建议执行顺序（预计 2–3 天可全部闭环）

1. **Step 1（立即）**：跑零 API 统计脚本（Phase 2.1 + 2.2：Bootstrap CI、Wilcoxon、分层误差、耗时/显存基准）+ 统计当前 L1 AST 覆盖率基线。
2. **Step 2（核心算法）**：升级 `src/spec_verifier.py`（数据流/常量折叠）和 `src/spec_verifier_l2.py`（质心/布尔极性/二分图匹配 $\phi$）+ 跑 200 样本特征对应扰动基准（Phase 1.1 + 1.2）。
3. **Step 3（API 基线 & 对抗测试）**：用现有 `gpt-6.3-astra` API 跑 `adversarial` 100 样本 + Engineering Sanity Guard（Phase 3.1）以及 `JSON+LLM Reviewer` / `No-Prov` / `Exec-Only` / `Track B` 对比（Phase 3.2）。
4. **Step 4（视觉 & 泛化）**：生成 Verifier 失败分类与 L1/L2 互补图 + 跑 30–50 复杂 CAD 泛化探测（Phase 4）。
5. **Step 5（改稿 & Rebuttal 定稿）**：按 Phase 5 逐条修改 `paper/tex/` 并编译校验，输出最终逐条 Rebuttal 文本。
