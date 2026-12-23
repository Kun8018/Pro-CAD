# W1 实验设计方案与执行手册：非完美用户回答鲁棒性（Imperfect Online User Simulator）

> **目标：** 正面回应审稿意见 **Weakness 1**（*“关键结果依赖 Gold-Answer 协议，部署场景证据有限；需增加非 oracle 用户回答实验，覆盖回答缺失、回答含糊和回答错误，并报告澄清次数、错误传播率及几何结果”*），同时验证 [`PLAN.md`](PLAN.md) 中的 **Claim C5（同提问预算下按需路由优于无差别多问一轮）** 与 **Claim C6（噪声用户鲁棒性）**。

---

## 1. 为什么这样设计最能说服顶会审稿人？

1. **直接复用 GPT / Gemini 在线模拟用户，兼容原版 ProCAD 协议并消除三大隐患：**
   - **隐患 1（原始字段真值泄漏）**：`selected_misleading_samples_test` 的 `questions_to_ask` 字段末尾经常拼着 `\n\n5) ANSWER_TO_QUESTIONS\n- ...`。`src/imperfect_user.py` 中的 `clean_questions_list()` 强制在送入模拟器与澄清器前剥离该后缀，彻底杜绝隐性泄漏。
   - **隐患 2（不同系统遇到不同随机采样）**：Phase 1 先用 GPT 或 Gemini 为每个 `(uid, config_name, persona)` 生成并缓存唯一确定的首轮用户回复（`w1_user_sim_cache.jsonl`），并做自动合规校验（不达标自动追加 1 轮修正提示），保证五个受测系统面对**逐字完全相同**的用户首轮回答。
   - **隐患 3（多问一轮的不公平质疑）**：专门加入 **`ProCAD (2-round equal budget)`** 双轮自由文本基线——给原版 `ProCAD-clarifier` 同样开放第 2 轮追问预算，直接证明收益来自**四级溯源 + 差异化闭环路由（`RECLARIFY` / `REGENERATE`）**，而非多占了一轮对话。

---

## 2. 四类在线用户画像（User Personas）定义

| 画像代号 | 真实部署对应场景 | GPT / Gemini 模拟规则与合规校验 | 核心科学检验点 |
| :--- | :--- | :--- | :--- |
| **`cooperative`** | 标准配合型用户（对标 ProCAD ICML'26 原协议） | 依据 `original_prompt` 准确、简洁回答所有澄清问题 | 验证从离线 Gold Answer 切换到在线 LLM 模拟器后，三智能体级联是否保持显著领先 |
| **`missing`** | 回答缺失 / 推迟回答用户 | 双问题样本确定性漏答 1 问，单问题样本拒给具体数字（如 *"手头没这个尺寸，先按常规默认或稍后跟我确认"*），严禁泄露被省数字 | `ProCAD` 自由文本被迫静默脑补或保留旧错值；`VerdictCAD` 保持未答项为 `agent-assumed` / `unresolved`（绝不写进 `[answer-confirmed]` 覆写块），并由验证器精准触发 **`RECLARIFY`** 仅补问缺失项 |
| **`vague`** | 回答含糊 / 口语换单位新手用户 | 底层目标尺寸忠于 `original_prompt`，但改用 `cm` / `inch` 单位、直径/半径换算表达、口语词汇及近似词（*"roughly 2 cm"*、*"around 12 mm across"*） | 检验语义抽取 + 确定性内核单位归一化（`cm/in → mm`）与 $2\times$ 径向对偶合并相对自由文本改写的抗漂移能力 |
| **`erroneous`** | 回答错误 / 看错图纸混淆用户 | 在指定 1 个问题上给出错误数值（附和误导描述中的错值，或偏离真值 $+30\%\sim +50\%$），其余问题正常作答，并在 JSON 元数据中记录 `(true_value_mm, stated_value_mm_equiv)` | 定量统计**错误传播率**（① 原文 Carryover 率、② 用户错答存活率、③ 多问样本中**正确回答被连带污染率**）及 `L1+L2` 闭环重验恢复能力 |

---

## 3. 同台对比的 5 个系统与汇报指标

### 3.1 受测系统（统一固定下游 `BBexist/ProCAD-coder`，也可切换 `--coder-path saves/spec_repair_coder_merged`）
1. **`ProCAD (1-round)`**：原版单轮澄清改写 → Coder。
2. **`ProCAD (2-round equal budget)`**：原版澄清器在首轮改写后再自检一次，若判定仍有歧义则向同一 GPT/Gemini 追问模拟器发起第 2 轮问答 → Coder。
3. **`Spec Manager (standalone)`**：7B QLoRA Spec Manager 确定性溯源合并（Hybrid 交接）→ Coder。
4. **`Three-Agent Cascade (Pass-1)`**：`ProCAD` 改写散文 + `Spec Manager` 仅提取 `[answer-confirmed]` 的精简覆写块（未确认默认项显式标为 `[ASSUMED DEFAULT - NOT CONFIRMED BY USER]`，绝不冒充确认值覆写）→ Coder。
5. **`Three-Agent + Closed-Loop`**：在 `LoopBudget(max_rounds=1)` 下执行无 GT 差异化路由：
   - 存在 `unresolved` / `agent-assumed` 未决项 → 路由至 **`RECLARIFY`**（向 GPT/Gemini 模拟器仅追问未确认字段，更新 Spec 后重生成）；
   - 无未决项但校准后 `L1+L2` 检出 $\ge 1$ 个阻塞违约 → 路由至 **`REGENERATE`**（注入字段级诊断重生成，按 `rescue_or_zero_blocking` 无 GT 门控择优）；
   - 其余 → **`ACCEPT`**（0 额外轮次）。

### 3.2 审稿人指定汇报指标（`p4_report` 自动输出 JSON + LaTeX 表 `w1_imperfect_user_table.tex`）
- **交互成本**：平均澄清轮次（`Rounds`）、平均累计提问数（`Qs`）；
- **错误传播率（三项拆解）**：
  1. `Carryover %`：初始误导 prompt 中的错误尺寸存活到最终 Coder 输入的比例；
  2. `Err. Surv. %`（`erroneous` 画像专属）：用户口误给出的错误尺寸未被拦截/修正而存活到最终输入的比例；
  3. `Clean Answer Corruption %`：多问题样本中，用户答对的另一题在合并/改写时被连带丢弃或改坏的比例；
- **三维几何结果**：**Mean CD ($\times 10^{-3}$) + 1,000 次 Bootstrap 95% 置信区间**、**Median CD**、**Good % ($\text{CD} < 0.5\times 10^{-3}$)**、**InvR %（执行失败率）**。

---

## 4. 分机分步执行指南（本机无卡生成用户回答 + GPU 机跑模型与几何评分）

代码位置：
- 核心模拟器与审计模块：[`src/imperfect_user.py`](../src/imperfect_user.py)
- 四阶段断点续跑主脚本：[`saves/eval_scripts/run_w1_imperfect_user_eval.py`](../saves/eval_scripts/run_w1_imperfect_user_eval.py)
- 离线单元测试：[`tests/test_w1_imperfect_user.py`](../tests/test_w1_imperfect_user.py)

### 第一步：在本机（Mac，无需显卡）或任意联网机器上跑 Phase 1 生成 GPT / Gemini 用户回答
先在 `config/config.yaml` 中配好你的 GPT（如 `gpt-6.3-astra` / `gpt-5-mini-2025-08-07`）或 Gemini（如 `gemini-2.5-flash`，走 OpenAI 兼容 endpoint `https://generativelanguage.googleapis.com/v1beta/openai/`）API Key：

```bash
# 推荐规模：stratified400（400 条分层均衡误导样本 × 4 类画像 = 1,600 条模拟对话，含全部 90 条 conflict_k2）
# 若想先小规模冒烟测试可传 --subset test80；若冲全量最终版可传 --subset full1469
python saves/eval_scripts/run_w1_imperfect_user_eval.py \
  --phase p1_sim \
  --subset stratified400 \
  --sim-model gpt-6.3-astra \
  --test-json /Users/kun/Downloads/ProCAD_original_plus_spec/selected_misleading_samples_test
```
> **断点续跑**：每批结果实时追加写入 `saves/eval_results/w1_imperfect_user/w1_user_sim_cache.jsonl`，中断重跑零浪费。

### 第二步：在带显卡的 Linux 机器上（10 GB RTX 3080 即可）一键跑完 Phase 2–4
把仓库与 `w1_user_sim_cache.jsonl` 同步到 GPU 机器（如果直接在 GPU 机上配了 API Key，直接跑 `--phase all_gpu` 也会自动包含 Phase 1）：

```bash
export LLAMAFACTORY_PYTHON=/home/amdin/miniconda3/envs/llamafactory/bin/python
export CAD_AGENT_PYTHON=/home/amdin/miniconda3/envs/cad-agent/bin/python
export SPEC_MODEL_PATH=/home/amdin/Pro-CAD/saves/spec_manager_merged
export CLARIFIER_PATH=BBexist/ProCAD-clarifier
export CODER_PATH=/home/amdin/Pro-CAD/models/ProCAD-coder
export GT_MESH_DIR=/home/amdin/Pro-CAD/data/text2cad/deepcad_mesh
export MISLEADING_JSON=/home/amdin/Pro-CAD/dataset/selected_misleading_samples_test

$LLAMAFACTORY_PYTHON saves/eval_scripts/run_w1_imperfect_user_eval.py \
  --phase all_gpu \
  --subset stratified400 \
  --sim-model gpt-6.3-astra
```

跑完后会直接生成：
- `saves/eval_results/w1_imperfect_user/w1_imperfect_user_summary.json`（完整分层指标 + 95% CI）
- `saves/eval_results/w1_imperfect_user/w1_imperfect_user_table.tex`（可直接 `\input` 进 `paper/tex/sections/evaluation.tex` 的双栏 LaTeX 主表）
