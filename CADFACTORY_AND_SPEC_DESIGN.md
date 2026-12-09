# CAD-Factory 对照与 Spec 设计结论

> 记录日期：2026-12-03
> 来源：`~/Downloads/cad-factory-appendix.pdf`（CAD-Factory，SIGGRAPH 2026，"Multi-Agent CAD Code Generation" 附录）
> 关联文档：[[THIRD_AGENT_IDEA]]（Spec Manager 研究路线）、[[training/SPEC_MANAGER_TRAINING]]

本文沉淀本次讨论达成的几个结论：(1) 数据集溯源，(2) Spec 真值来源决策，
(3) CAD-Factory AST 与 Spec Manager 的对照与可复用设计。

---

## 1. 数据溯源结论

`dataset/` 下四个文件的来源分工：

| 组件 | 来源 | 说明 |
|---|---|---|
| 文本 prompt（`original_prompt`） | **Text2CAD** | 专家级分步描述；`data_loader.py` 读 `text2cad/*.pkl` |
| CAD 几何 / GT mesh / GT code | **DeepCAD** | `preprocessing.py` 从 DeepCAD JSON（`cadlib.extrude.CADSequence`）生成 STL |
| 数据划分（train/test split） | **Text2CAD** | train/test.pkl |
| 误导样本（`selected_misleading_*`） | **ProCAD 自己** | `generate_misleading.py` 人为"投毒"（underspec/conflict） |

一句话：**描述是 Text2CAD 的，形状是 DeepCAD 的，误导是 ProCAD 自己加的。**

⚠️ 注意加工层次：误导样本里的 `original_prompt` 不是 Text2CAD 原始文本，而是
`improved.json` 里改写后的 `final_modified_prompt`（隔了一层）。三层：

```
Text2CAD 原始 prompt  ("Start by creating a new coordinate system...")
   → improved.json final_modified_prompt  ("This is a stepped vertical block...")
        → misleading_description  (投毒版)
```

---

## 2. Spec 真值来源决策

Spec 在 Text2CAD / DeepCAD 里都**不存在现成版本**，是 Spec Manager 新造的中间表示。
要分开两层：

**输入侧**（spec 从哪段文本抽取）：绕不开 Text2CAD，但实际输入是"Text2CAD → 改写"的
`final_modified_prompt`。

**真值侧**（spec 对错拿什么判）：只能从三个锚点拼——

| 锚点 | 判什么 |
|---|---|
| `original_prompt`（干净描述） | `user-stated` 字段 |
| `answer_to_questions` | `answer-confirmed` 字段 |
| `ground_truth_code` / DeepCAD CAD JSON | **真实几何**（正确尺寸/特征/约束） |

当前 `to_sft_spec_manager.py` 只锚前两个（教师 LLM + 确定性内核 canonicalize），
**没用 DeepCAD 几何**。

**决策**：
- **训练监督**继续锚 Text2CAD 改写文本（任务定义 = 文本→结构化）。
- **"正确 spec" ground truth** 应从 DeepCAD 命令序列反解，专用于端到端评估和 Verifier 几何核对。
- 理由：Text2CAD 文本可能歧义/错误，不能当几何真值；DeepCAD 命令序列是唯一权威。

---

## 3. CAD-Factory 机制速览

核心：**"参数无关的 CAD AST" 作为中间表示，把 text→CAD 拆成三段式多 agent**。

```
Text → [Manager/规划] → CAD AST(无参数) → [Programmer/编码] → 带参数 CAD 代码
                              └→ [Editor/编辑] 处理增删改指令
```

三 agent 都是 LLaMA-3.2-3B 微调，共享 backbone + 扩展 tokenizer（+21 token）。

关键设计：Manager 输出的 AST **不含任何数字**——只编码结构（几个 part、sketch 里几个
loop、loop 是 circle 还是 line+arc、布尔操作类型）。数值全部留到 Programmer 阶段填。

动机（附录 E.2）：text→CAD 本质欠约束，直接 text→code 要"同时推断结构 + 参数"，
耦合太紧。引入中间表示后**先解决高层组织，再 commit 低层几何细节**。

数据：GPT-4o MLLM 标注（parameter-free 160M + parameter-partial 170M + editing 30M tokens）。
指标：`ACCast`（AST token 准确率）+ F1 / MCD / MMD / JSD。

---

## 4. CAD-Factory 的 21 个 token 定义 + 关键词映射（Table 2）

AST 层次：

```
<|SOC|>
└─ <|part|>
   ├─ <|coord|>   → <|euler|> (旋转) + <|trans|> (平移)
   ├─ <|sketch|>  → <|face|> → <|loop|> → <|line|>/<|arc|>/<|circle|>
   └─ <|extrusion|> → <|e_t|> <|e_o|> <|size|> <|operation|>(New/Join/Cut/Inter)
<|EOC|>
```

| Token | Keywords（embedding 初始化用） | Token | Keywords |
|---|---|---|---|
| `<\|SOC\|>` | start, beginning, CAD, geometry | `<\|EOC\|>` | end, completion, CAD, geometry |
| `<\|part\|>` | part, component, element, CAD | `<\|coord\|>` | coordinate, position, reference, spatial |
| `<\|euler\|>` | rotation, orientation, angle, euler, transform | `<\|trans\|>` | translation, position, offset, displacement, move |
| `<\|sketch\|>` | sketch, profile, outline, design, drawing | `<\|face\|>` | face, surface, plane, region, boundary |
| `<\|loop\|>` | loop, contour, boundary, closed, path | `<\|line\|>` | line, straight, geometry, primitive |
| `<\|circle\|>` | circle, round, geometry, primitive | `<\|arc\|>` | arc, circular, geometry, primitive |
| `<\|extrusion\|>` | extrusion, extend, operation, volume | `<\|e_t\|>` | extrude, towards, normal, direction, positive |
| `<\|e_o\|>` | extrude, opposite, normal, direction, negative | `<\|size\|>` | size, scale, dimension, magnitude |
| `<\|operation\|>` | geometric, action, process, boolean, operation | `<\|New\|>` | new, create, base, boolean, operation |
| `<\|Cut\|>` | cut, subtract, remove, boolean, operation | `<\|Join\|>` | join, merge, combine, boolean, operation |
| `<\|Inter\|>` | intersect, union, overlap, boolean, operation | | |

---

## 5. 逐字段对照：CAD-Factory AST vs Spec Manager schema

| CAD-Factory token / 层次 | Spec 字段 | 对应关系 |
|---|---|---|
| `<\|SOC\|>` / `<\|EOC\|>` | 无 | 无包裹 token |
| `<\|part\|>` | `features[]` 的每一项 | **粒度不同**：part = 一个 coord+sketch+extrude 块；feature = 语义特征 |
| `<\|coord\|>` + `<\|euler\|>` + `<\|trans\|>` | `placement[]` | **部分对应**：你只有相对关系 `kind/target`，无绝对位姿 |
| `<\|sketch\|>` → `<\|face\|>` → `<\|loop\|>` | 无 | 隐式藏在 `type`（box/hole/cylinder）里 |
| `<\|line\|>` / `<\|arc\|>` / `<\|circle\|>` | 无 | 曲线级信息被 `type` 抽象掉了 |
| `<\|extrusion\|>` + `<\|e_t\|>` / `<\|e_o\|>` / `<\|size\|>` | `parameters` 的 `height/depth/thickness` 等 | 语义参数名 vs 方向性 e_t/e_o |
| `<\|operation\|>` (New/Join/Cut/Inter) | `operation` (add/subtract) | 4 值 → 2 值（New/Join≈add，Cut≈subtract，**Inter 丢失**） |
| 无 | `parameters[].source` + `evidence` | **Spec 独有**：四级溯源 |
| 无 | `constraints[]` | **Spec 独有**：显式约束 |
| 数值量化到 [0,255] | 物理 mm + `unit` | **Spec 更优**：无损、可换算 |

## 6. 设计维度对照

| 维度 | CAD-Factory AST | Spec Manager |
|---|---|---|
| 抽象层级 | **建模操作级**（逐条曲线 line/arc/circle） | **语义特征级**（box/hole/cylinder…） |
| 是否带数值 | 参数无关（结构 only） | 参数齐全（value+unit） |
| 溯源 | 无 | 四级 provenance + evidence |
| 主动澄清 | 无 | unresolved 字段驱动提问 |
| 结构来源 | LLM 直接生成 AST | LLM 抽取 + **确定性内核** canonicalize |
| 单位 | 量化 [0,255] | 物理 mm + 每参数 unit |

关键架构洞察——**三个抽象层**：

```
文本 (Text2CAD prompt)
  └─ 语义 spec (Spec Manager)                 ← feature 图，box/hole/cylinder
        └─ 命令序列 (DeepCAD JSON = CAD-Factory AST)  ← curve/op 级，line/arc/circle
              └─ 代码 (CadQuery)
```

CAD-Factory 把 AST 和代码做成 **1:1 token 填空**；Spec 是更高一层的语义图，和命令序列
之间没有显式映射。这是 Spec 创新来源（provenance 活在语义层），也是 Verifier 只能查
字面量、查不了真实几何的根因。

---

## 7. 核心复用决策：结构/参数分离

**结论：可借用 CAD-Factory 的"结构/参数分离"，但不要照搬"参数无关"。**

CAD-Factory 分离动机 = text→CAD 欠约束，结构（拓扑）和参数（数值）耦合太紧。
当前 Spec 的 `extract_spec` 是**一次 LLM 调用同时输出结构 + 数值 + 溯源**——正好命中
ACL SRW 结论"输出越长 parseability 越差"（[[acl-srw-structured-output-parseability]]）。

### 7.1 两趟抽取方案

把 `extract_spec` 拆成两趟（或一趟内两阶段）：

1. **结构趟**：只抽 `features[]` 的 `id/type/operation/count/placement` + `constraints`
   拓扑，**参数值留空**。
2. **参数趟**：按结构逐特征填 `value/unit/source/evidence`。

好处（与现有设计对齐）：
- **parseability 直接受益**：结构趟输出短且稳定（特征名基本显式在 prompt 里，可规则
  兜底），参数趟是 targeted 抽取（ACL SRW 效应最大的一招，Cramér V=0.42）。
- **与 `unresolved_fields` 只关心参数的设计对齐**：结构确定性，歧义只在参数值。
- **Verifier 有据可查**：结构是确定性产物，参数是唯一核对对象。

代价：每样本多一次 LLM 调用（结构趟很短，成本可忽略）。

### 7.2 pose 字段（可选扩展，补绝对位姿）

`placement` 只有相对关系，无绝对位姿（CAD-Factory 有 `coord/euler/trans`）。
这是 Verifier "只能查字面量、查不了几何"的缺口。可给每个 feature 加：

```json
"pose": {
  "euler": {"value": [0, 0, 0], "unit": "deg", "source": "user-stated", "evidence": "..."},
  "trans": {"value": [0, 0, 0], "unit": "mm", "source": "user-stated", "evidence": "..."}
}
```

直接复用 DeepCAD 坐标约定，使 spec 能和命令序列/CadQuery 精确对齐，Verifier 可从
"查字面量"升级到"查位姿"。

---

## 8. 不要照搬的坑

1. **不要学 [0,255] 量化**。它是为 token 序列生成服务的、有损的；物理 mm + unit 换算
   对 CAD 精确性必须保留。
2. **不要学"参数无关作为最终交接"**。Spec 的卖点就是"参数带溯源、歧义要澄清"；
   分离的目的是让参数**更聚焦地被溯源和澄清**，不是把参数扔掉。

---

## 9. 论文定位（related work 角度）

CAD-Factory 是可引用的**最强论据 + 差异化锚点**：

1. **外部背书**：它用 AST + `ACCast` 硬指标证明了"结构化中间表示优于自由文本"，
   直接回击"换个结构化 prompt 也能实现"的质疑。
2. **差异化**：它的 AST 恰恰**没有溯源、没有澄清闭环**。其失败案例（附录 E.1）自认：
   "失败源于自然语言描述的**歧义和缺失信息**"。这正是 Spec Manager + Clarifier 要解决的。
3. **正交性**：CAD-Factory 解决"结构 vs 参数"解耦；Spec 解决"信息从哪来、缺了怎么办"的
   保真。两者正交，可叠加。定位句：

   > "CAD-Factory 用无参数 AST 解耦结构与参数；我们用带溯源的 spec 解决信息保真与
   > 澄清闭环。"

---

## 10. 可复用指标：ACCast

CAD-Factory 新增 `ACCast`（AST token 准确率）：

```
ACCast = (1/N) Σ I(T_pred_i = T_gt_i)
```

Spec 可对标引入 **spec 字段级准确率**（与 parseability ρ(D) 并列）：
- 结构字段准确率（feature type / operation / placement kind）
- 参数值准确率（数值 + 单位）
- provenance 准确率（source 标签是否判对）

这样审稿人可直接和 CAD-Factory 的 ACCast 对齐比较。

---

## 11. TODO

- [ ] `src/spec_manager.py` 把 `extract_spec` 拆成结构趟 + 参数趟（可切换）
- [ ] 加 `pose` 字段（euler/trans，走溯源）
- [ ] 从 DeepCAD 命令序列反解"正确 spec"，用于端到端评估 + Verifier 几何核对
- [ ] 引入 spec 字段级准确率指标（对标 ACCast）
- [ ] 论文 related work 加 CAD-Factory，用第 9 节定位句
