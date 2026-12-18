# 论文完整消融与交叉替换实验计划（Ablation & Cross-Replacement Study）

> **设计依据：** 对标原论文 *ProCAD (ICML 2026)* Table 4 & Table 5 的双因素交叉替换范式（固定下游 Coder 替换上游澄清器；固定上游澄清器替换下游 Coder），并将其扩展到本工作的 **双新模型（`ProCAD-spec-manager` + `ProCAD-spec-repair-coder`）** 与 **三大核心机制（四级溯源、L1 AST + L2 B-rep 验证、双路闭环路由）**。
>
> **已有实测基准汇总：** [`SPEC_MANAGER_EVAL_RESULTS.md`](../SPEC_MANAGER_EVAL_RESULTS.md)

---

## 一、实验设计总览（为什么必须做交叉替换？）

在多智能体 CAD 生成管线中，单看端到端总分会被审稿人质疑：“提升究竟来自 **Spec Manager**、**Coder 微调**，还是仅仅因为换了更强的闭源大模型？”  
因此我们设计 **4 组正交消融矩阵**：
1. **矩阵 1（固定 Coder，替换前端）**：证明 `Spec Manager` 与三智能体协同无论搭配开源 7B Coder 还是最新一代闭源旗舰 Coder（**`Claude Sonnet 5.5`** / **`GPT-6.3 Astra`** / **`Gemini 4 Neon`**），都能稳定带来显著增益；
2. **矩阵 2（固定前端，替换 Coder）**：证明 `ProCAD-coder` / `SpecRepair-Coder` 在结构化 Spec 与冲突覆写场景下相对通用 7B 与最新闭源旗舰 API 的优势与性价比（尤其在 `conflict_k2` 上的 5.8× 降幅）；
3. **矩阵 3（固定架构，替换 Spec Manager 底座）**：证明能力来自**四级溯源 + 确定性合并内核**而非闭源大模型规模（直接验证 **Claim C7**：7B QLoRA 学生追平/超越 `GPT-6.3 Astra` / `Claude Sonnet 5.5` / `GPT-4o-mini` 教师）；
4. **矩阵 4（组件与验证器消融 + 跨用户模拟器鲁棒性）**：拆解 Provenance 标签、交接格式、L1 vs L2 验证器、择优门控以及最新跨模拟器（`GPT-6.1 Sol` / `Claude Haiku 5.5` / `Novice` / `Confused`）的影响。

---

## 二、Track A：纯本地零 API 消融（本机 RTX 3080 立刻可跑）

### A1. 本地前端 × 本地 Coder 完整交叉表（全量 2,469 样本，同口径真值回答）

| 前端模块（Clarification / Spec） | 下游 Coder | `FULL_2469` Mean CD ↓ | `MISLEADING_ALL` Mean CD ↓ | `conflict_k1 / k2` ↓ | `underspec_k1 / k2` ↓ | `IR %` ↓ | 状态 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| E0 无澄清（下界参考） | `ProCAD-coder` | `11.6295` | `20.1193` | `1.4506 / 1.0706` | `26.476 / 29.132` | `4.37%` | ✅ 已完成 |
| `ProCAD-clarifier`（原版） | `ProCAD-coder` | `0.3465` | `0.5319` | `0.4927 / 1.2999` | `0.3069 / 0.5934` | `0.16%` | ✅ 已完成 |
| **`ProCAD-clarifier`（原版）** | **`SpecRepair-Coder`（Ours）** | **`0.3146`** *(↓ 9.2%)* | **`0.4793`** *(↓ 9.9%)* | **`0.2158 / 0.4753`** *(↓ 2.3–2.7×)* | `0.3691 / 0.6853` | `0.53%` | ✅ 已完成（证明新 Coder 独立更优！） |
| `ProCAD-spec-manager`（单用 Hybrid） | `ProCAD-coder` | `0.6179` | `0.9914` | `0.2462 / 0.5123` | `0.8499 / 1.5267` | `0.61%` | ✅ 已完成 |
| `ProCAD-spec-manager`（单用 Hybrid） | `SpecRepair-Coder`（Ours） | `0.8696` | `1.4172` | `0.2803 / `**`0.4701`** | `1.0568 / 2.3564` | `0.73%` | ✅ 已完成 |
| `ProCAD-spec-manager`（单用 Pure Spec） | `ProCAD-coder`（冻结） | — | `~10.18` *(80条)* | — | — | `46.2%` | ✅ 80条完成 |
| **`ProCAD-spec-manager`（单用 Pure Spec）** | **`SpecRepair-Coder`（Ours）** | **`2.4235`** | **`4.0612`** *(Med `0.097`)* | `2.2697 / 1.3544` | `2.8523 / 6.1738` | **`1.42%`** *(误导 `2.38%`)* | ✅ 已完成（ExecOK `53.8%→97.6%`！） |
| **Three-Agent（Clarifier + Spec Manager）** | **`ProCAD-coder`** | **`0.2017`** | **`0.2883`** | **`0.2186 / 0.4963`** | **`0.2404 / 0.3253`** | **`0.24%`** | ✅ 已完成（全量总冠军） |
| **Three-Agent（Clarifier + Spec Manager）** | **`SpecRepair-Coder`（Ours）** | `0.3520` | `0.5425` | `0.2439 / `**`0.2243`** | `0.7445 / 0.5981` | `0.57%` | ✅ 已完成（`conflict_k2` 总冠军） |

> **关键待补跑亮点（纯本地，无需 API）：**
> - **`Pure Spec → SpecRepair-Coder`** vs **`Pure Spec → ProCAD-coder`**：直接证明经过 Spec 训练的新 Coder 能原生读懂结构化 Spec（无需散文也能大幅拉高 `ExecOK`、压低 CD）！
> - **`Qwen2.5-7B-Instruct` 零样本充当 Spec Manager**（仅需 80–200 条分层子集，~15 分钟）：直接对比 `Qwen2.5-7B-Instruct (Zero-shot)` vs `ProCAD-spec-manager (QLoRA SFT)` 的 JSON 解析率、溯源合法率、Carryover 与下游 CD。

### A2. 内部机制与验证器消融（零额外 GPU 推理 / 快速重打分）

| 消融维度 | 对照变体 | 验证目标 | 成本 |
| :--- | :--- | :--- | :---: |
| **四级溯源（Provenance）** | `with_provenance=True` vs `--spec-no-provenance` | 证明 `[answer-confirmed]` 标记独立降低 Carryover 与 CD（Claim C2/C3） | 80条已完成；全量 1,469 可选（~45m） |
| **交接模板格式** | `Pure Spec` vs `Hybrid (Misleading + Full Spec)` vs `Surgical Override (Clarifier + Overrides)` | 揭示冻结 Coder 分布偏移与最优精简覆写交接机制 | ✅ 已有全量实测 |
| **验证器通道拆解（全量 1,469 实测 ✅）** | `L1 AST only` vs `L2 B-rep only` vs `L1 + L2 (calibrated)` | 证明 L1 AST 与 L2 OCCT B-rep **严格互补**（Claim C4） | ✅ 已完成（见下表） |
| **闭环择优门控** | `k2 >= k1`（平局替换）vs `strict_lt_blocking` vs `rescue_or_zero_blocking` | 证明严格无 GT 门控将闭环胜率从 `1.05:1` 提升至 `2.00:1` | ✅ 已完成 |

#### A2 实测结果：L1 AST vs. L2 OCCT B-rep 双通道互补性消融（全量 1,469 误导样本，零 GT）

| 验证通道 | 拦截样本数（占比） | 拦截组平均 CD ↓ | 放行组平均 CD ↓ | 区分倍数 ↑ | 失败召回率 `@0.5e-3` ↑ | 精准率 / F1 `@1.0e-3` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L1 AST only`** | `308` (`21.0%`) | `2.066` | `0.703` | `2.94×` | `39.6%` | `11.0%` / `16.9%` |
| **`L2 B-rep only (raw)`** | `371` (`25.3%`) | `1.982` | `0.670` | `2.96×` | `51.4%` | `14.0%` / `22.4%` |
| **`L2 B-rep only (calibrated)`** | `164` (`11.2%`) | **`3.931`** | `0.656` | **`6.00×`** | `38.7%` | **`25.0%` / `31.8%`** |
| **`L1 + L2 (raw)`** | `506` (`34.4%`) | `1.938` | **`0.509`** | `3.81×` | **`67.6%`** | `12.6%` / `21.3%` |
| **★ `L1 + L2 (calibrated)`** | **`422` (`28.7%`)** | **`2.184`** | **`0.528`** | **`4.14×`** | **`64.9%`** | **`14.5%` / `23.6%`** |

> **关键发现（Claim C4 强证据）：** `L1 AST only`（召回 `39.6%`）与 `L2 B-rep calibrated`（召回 `38.7%`、区分倍数 **`6.00×`**）捕获的是**高度互补的两类错误**（前者抓漏写确认数值，后者抓实体尺寸/拓扑/布尔错误）；两者合并后在不接触任何 3D GT 的前提下将高误差失败召回率跃升至 **`64.9%`–`67.6%`**，放行组平均 CD 降至 **`0.509–0.528`**。

---

## 三、Track B：最新一代闭源旗舰 API 交叉替换实验（2026-12 最新模型）

> **目标旗舰 API 清单（2026 年 12 月最新，全线支持 OpenAI 兼容协议）：**
> - **Anthropic**：`claude-sonnet-5-5`（软件工程编码主力）、`claude-opus-5-5`（可选上限）、`claude-haiku-5-5`（高速 OOD 用户模拟器）
> - **OpenAI**：`gpt-6.3-astra`（代码与智能体旗舰）、`gpt-6.1-sol` / `gpt-6-luna`（轻量对照与用户模拟器）
> - **Google**：`gemini-4-neon`（峰值推理与编码旗舰）、`gemini-4-hydrogen`（高速智能体编码）
> - **DeepSeek**：`deepseek-flash`（`DeepSeek-V4.1-Flash`，高性价比智能体编码）
> - **Kimi (Moonshot AI)**：`Kimi K3.1 Pro`（`api.moonshot.ai/v1`，3T 级多模态/3D 编码旗舰）
> - **Qwen (Alibaba Cloud)**：`Qwen4-Max`（Model Studio / DashScope，2.4T 稀疏 MoE 编码旗舰）
> - **GLM (Zhipu AI)**：`GLM-5.4`（Z.ai API，Loop Transformer 通用编码旗舰）
>
> 在 `config/config.yaml` 中配置对应 API Key 后即可一键启动。

### B1. 固定最新闭源旗舰 Coder = `Claude Sonnet 5.5`（及 `GPT-6.3 Astra`），替换前端（证明 Spec Manager 跨强 Coder 依然大幅涨点！）

直接对标并超越原论文 Table 4 中段（原论文用的是上一代 `Claude 4.5 Sonnet`）：

| 前端模块 | 下游 Coder | Carryover ↓ | Mean CD ↓ | Median CD ↓ | `IR %` ↓ | 证明结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Claude Sonnet 5.5`（自澄清） | `Claude Sonnet 5.5` | `[待测]` | `[待测]` | `[待测]` | `[待测]` | 闭源旗舰自由文本改写仍有 Carryover |
| `ProCAD-clarifier`（原版） | `Claude Sonnet 5.5` | `14.36%` | `[待测]` | `[待测]` | `[待测]` | 原论文同架构升级最新 Coder 基线 |
| **`ProCAD-spec-manager`（单用）** | **`Claude Sonnet 5.5`** | **`3.06%`** | `[待测]` | `[待测]` | `[待测]` | 强旗舰 Coder 原生读懂结构化 Spec，摆脱冻结 7B 分布限制 |
| **★ `Three-Agent`（Clarifier + Spec Manager）** | **`Claude Sonnet 5.5`** | **`3.06%`** | `[待测]` | `[待测]` | `[待测]` | 验证三智能体在 `Claude Sonnet 5.5` 上依然显著胜出 |
| **★ `Three-Agent` + 1 轮 L1/L2 闭环** | **`Claude Sonnet 5.5`** | **`3.06%`** | `[待测]` | `[待测]` | `[待测]` | 强 Coder 极擅长遵循 AST/B-rep 诊断指令，预期闭环 **Pass-2 显著打败 Pass-1（强力证明 C5）**！ |

*(可选同表平行列：将下游 Coder 换为 `GPT-6.3 Astra` (`gpt-6.3-astra`)，进一步验证跨模型家族一致性。)*

### B2. 固定前端 = `Three-Agent (Clarifier + Spec Manager)`，替换下游 Coder（证明我们的 7B Coder 与最新旗舰的精度/性价比曲线！）

| 前端模块 | 下游 Coder | `FULL` Mean CD ↓ | `conflict_k2` Mean CD ↓ | `IR %` ↓ | 推理成本 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Three-Agent` | `Qwen2.5-7B-Instruct`（本地未微调） | `[待测]` | `[待测]` | `[待测]` | 本地免费 |
| `Three-Agent` | `DeepSeek-V4.1-Flash` (`deepseek-flash`) | `[待测]` | `[待测]` | `[待测]` | 低成本 API |
| `Three-Agent` | `GLM-5.4` (Zhipu AI) | `[待测]` | `[待测]` | `[待测]` | API |
| `Three-Agent` | `Qwen4-Max` (Alibaba Cloud) | `[待测]` | `[待测]` | `[待测]` | API |
| `Three-Agent` | `Kimi K3.1 Pro` (Moonshot AI) | `[待测]` | `[待测]` | `[待测]` | API |
| `Three-Agent` | `Gemini 4 Hydrogen` / `Neon` | `[待测]` | `[待测]` | `[待测]` | API |
| `Three-Agent` | `GPT-6.3 Astra` (`gpt-6.3-astra`) | `[待测]` | `[待测]` | `[待测]` | API |
| `Three-Agent` | `Claude Sonnet 5.5` (`claude-sonnet-5-5`) | `[待测]` | `[待测]` | `[待测]` | API |
| `Three-Agent` | `ProCAD-coder`（冻结 7B） | **`0.2017`** | `0.4963` | **`0.24%`** | 本地免费 |
| `Three-Agent` | **`SpecRepair-Coder`（Ours 7B）** | `0.3520` | **`0.2243`** | `0.57%` | 本地免费 |

### B3. 固定架构，替换 `Spec Manager` 底座模型（直接验证 Claim C7）

固定下游为 `ProCAD-coder`（以及 `Claude Sonnet 5.5`），仅替换 `Spec Manager` 的 LLM 底座（保持 `src/spec_manager.py` 确定性内核不变）：
- `Qwen2.5-7B-Instruct`（本地 Zero-shot 基线）
- `GPT-4o-mini`（原蒸馏教师基线）
- `DeepSeek-V4.1-Flash` / `GLM-5.4` / `Qwen4-Max` / `Kimi K3.1 Pro`（2026 国产四大旗舰对照）
- `GPT-6.3 Astra`（`gpt-6.3-astra`，OpenAI 最新旗舰）
- `Claude Sonnet 5.5`（`claude-sonnet-5-5`，Anthropic 最新旗舰）
- **`ProCAD-spec-manager`（Ours，单卡 10 GB 7B QLoRA）**

对比指标：**E1/E2 JSON 解析率、溯源标签合法率、Carryover 残留率、下游 Chamfer Distance、单样本推理成本**。

### B4. 跨用户模拟器与噪声用户鲁棒性（复刻 ProCAD Table 4/5 + Claim C6）

| 用户回答来源 | 设定说明 | 对比系统 | 验证目标 |
| :--- | :--- | :--- | :--- |
| **Gold Answers** | 测试集真值回答（零噪声） | `ProCAD-clarifier` vs `Spec Manager` vs `Three-Agent` | ✅ 已完成全量 2,469 |
| **GPT-6.1 Sol / GPT-5-mini Simulator** | 与原论文 Table 4 协议对齐并升级最新模拟器 | `ProCAD-clarifier` vs `Three-Agent` (+ 闭环) | 验证在线用户模拟器下的端到端增益 |
| **Claude Haiku 5.5 Simulator** | 对标原论文 Table 5 OOD 跨厂商模拟器 | `ProCAD-clarifier` vs `Three-Agent` (+ 闭环) | 跨模拟器泛化性 |
| **Noisy User（Novice / Confused）** | 注入近似值、漏答或部分矛盾回答（Claim C6） | `ProCAD-clarifier` vs `Three-Agent` + `L1/L2 Re-clarify` 闭环 | 证明 `RECLARIFY` 路由在非完美用户下的不可替代性 |

---

## 四、评测规模与 API 费用预算建议

| 执行方案 | 样本规模 | 覆盖范围 | 预计 API 费用 | 预计耗时 | 适用场景 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **方案 1：分层均衡子集（推荐先跑）** | **400 条**（`conflict_k1/k2`、`underspec_k1/k2` 各 100 条，含全部 90 条 `conflict_k2`） | B1 + B2 + B3 + B4（全部交叉矩阵） | **~\$12 – \$20** | ~1–2 小时 | 快速出全套消融主表与显著性检验（$p < 0.01$），性价比最高 |
| **方案 2：全量正式投稿版** | **2,469 条**（`1,000` 干净 + `1,469` 误导） | B1 主表（`Claude Sonnet 4.5`）+ B4 (`GPT-5-mini`) | **~\$50 – \$85** | ~4–6 小时 | 最终投稿主表 100% 对齐原论文 Table 4 样本量 |

---

## 五、推荐执行顺序（先本地、后 API）

1. **立即可做（零 API，本机 ~2 小时，进行中）**：
   - 补齐 Track A1 空白格：`Pure Spec → SpecRepair-Coder`、`ProCAD-clarifier → SpecRepair-Coder`、`Hybrid → SpecRepair-Coder`（不做无意义的单模型 E0 重复测试）；
   - Track A2：`L1 only` vs `L2 only` vs `L1+L2` 离线消融（✅ 已完成）。
2. **接入 API Key 后第一优先级（~1.5 小时，~\$15）**：
   - 在 400 条分层子集上跑完 **B1（固定 `Claude Sonnet 4.5` Coder 换前端 + 闭环）** 与 **B3（`GPT-4o-mini` 教师 vs `ProCAD-spec-manager` 7B 学生）**——预计在强 Coder 上，我们的 `L1+L2` 闭环将呈现极其亮眼的 **Pass-2 > Pass-1** 净增益！
3. **冲刺投稿版（按需扩展）**：
   - 将 B1 与 B4 (`GPT-5-mini` 模拟器 + `Novice/Confused` 噪声用户) 扩至全量 2,469 样本，并同步输出 ECD / NC / IoU 指标。
