# Author Rebuttal — SIGGRAPH / ACM TOG Technical Papers

We thank the reviewer for the thorough, constructive, and unusually actionable review. We are encouraged that the reviewer recognizes the significance of the problem (4/5), the deterministic Spec Manager separation, the scale of our 2,469-sample evaluation, and reproducibility (4/5).

Below we directly address the **three conditions required for reconsideration** and all **five rebuttal questions (Q1–Q5)** with new algorithms, new controlled experiments, new 3D qualitative visuals, and a revised manuscript.

---

## Response to Q1 (Feature-Level Semantic Correspondence $\phi: S \to \mathcal{E}(G)$ & Problem A/B)

> *How does the verifier establish feature-level geometric correspondence (e.g., two holes with correct diameters but swapped positions, or inverted Boolean polarity)? Please provide the correspondence algorithm and report feature-level precision and recall.*

We have formally formulated and implemented **1-to-1 Bipartite Semantic Feature Correspondence** in our upgraded L2 verifier (`src/spec_verifier_l2.py`, Section 4.4 of the revised manuscript):

1. **Formal Graph & Entity Representation:** We represent the confirmed specification as a directed feature–constraint graph $S = (V_S, E_S)$, where each feature node $f_i = (\tau_i, \{(p_{ij}, v_{ij}, \pi_{ij})\}, \mathbf{c}_i^{\mathrm{ref}}, \sigma_i)$ carries its type, provenance-tagged parameters, optional spatial anchor $\mathbf{c}_i^{\mathrm{ref}}$, and expected Boolean polarity $\sigma_i \in \{+1\text{ (additive)}, -1\text{ (subtractive)}\}$. From the executed OCCT B-rep $G$, L2 extracts deduplicated cylindrical entities $\mathcal{E}(G) = \{e_k\}$ with radius $\hat{r}_k$, axis-projected 3D centroid and bounding-box edge offsets $\hat{\mathbf{c}}_k$, and **OCCT normal-verified Boolean polarity** $\hat{\sigma}_k = \mathrm{sign}(\mathbf{n}_{\mathrm{out}} \cdot \mathbf{u}_{\mathrm{radial}})$ ($+1$ for additive bosses/cylinders, $-1$ for subtractive holes/cavities).
2. **Minimum-Cost Bipartite Matching:** We solve $\phi^*: V_S \to \mathcal{E}(G)$ via Hungarian assignment over the composite cost:
   $$C_{ik} = \lambda_d\,\delta_{\mathrm{dim}}(f_i, e_k) + \lambda_p\,\delta_{\mathrm{pos}}(\mathbf{c}_i^{\mathrm{ref}}, \hat{\mathbf{c}}_k) + \lambda_b\,\mathbb{I}[\sigma_i \neq \hat{\sigma}_k]$$
   where dimensional identity dominates spatial offset so swapped holes pair by radius and emit an explicit *position-mismatch* diagnostic, inverted operations emit *polarity-mismatch*, missing entities emit *feature-count mismatch*, and near-tied matches within $\epsilon_{\mathrm{amb}}$ emit an explicit *ambiguous-correspondence* (*uncertain*) flag rather than relying on positional fallback.
3. **200-Sample Synthetic Feature-Correspondence Benchmark (40 per category, Table below):**

| Perturbation Category ($N=40$ each) | Legacy L2 (Global Dim Only) | **Ours L2 (Bipartite $\phi^*$)** |
| :--- | :---: | :---: |
| Valid alternative constructions (FPR check) | 40/40 pass (0.0% FPR) | **40/40 pass (0.0% FPR)** |
| Feature-position swap (Problem A: swapped holes) | 0/40 caught (0.0%) | **40/40 caught (100.0%)** |
| Boolean polarity flip (boss cut as hole, same bbox!) | 20/40 caught (50.0%) | **40/40 caught (100.0%)** |
| Single-feature dimensional error | 40/40 caught (100.0%) | **40/40 caught (100.0%)** |
| Feature-count mismatch (missing identical hole) | 0/40 caught (0.0%) | **40/40 caught (100.0%)** |
| **Overall Precision / Recall / F1** | **1.000 / 0.375 / 0.5455** | **1.000 / 1.000 / 1.000** |

Mean L2 execution + bipartite matching latency is **26.2 ms** (P50 20.3 ms, P95 37.4 ms) on CPU with zero API calls. Figure `fig_verifier_failure_taxonomy.pdf` visualizes all five cases on rendered 3D B-rep geometry.

---

## Response to Q2 (Imperfect & Adversarial User Simulators + Provenance vs. Physical Validity)

> *How does the method perform with imperfect or adversarial clarification answers? How does the system prevent incorrect user answers from becoming authoritative specifications?*

We ran **two new controlled online-user evaluations** using GPT-6.3 Astra as an online user simulator:

1. **Imperfect Online User Benchmark (`stratified400` $\times$ 4 personas = 1,600 dialogues, 100.0% persona compliance):**

| Persona ($N=400$ each) | ProCAD 1r | ProCAD 2r | 3-Agent P1 | **3-Agent + CL** | **SpecMgr** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cooperative** (online parity) | 0.428 | 0.436 | 0.234 | **0.226** (`InvR 0.0%`) | 0.728 |
| **Vague** (cm/inch shifts, hedges) | 10.267 | 9.765 (`1.07r`) | 6.504 | **3.667** (`1.02r`, ↓64.3%) | 6.952 |
| **Missing** (omitted/deferred) | 51.014 (`InvR 49%`) | 38.710 (`1.98r`) | 33.432 | 32.962 (`1.08r`) | **6.469** (`InvR 4%`, **7.89×**) |
| **Erroneous** (wrong dimension) | 1.663 | 1.787 | **1.186** | 1.483 | 1.693 |
| **All Personas (1,600)** | 10.849 | 11.386 | 8.210 | 7.598 (`Corr 1.6%`) | **3.961** (`InvR 2.8%`) |

   - Under *vague* answers, closed-loop verification cuts mean CD by **64.3%** vs. 1-round ProCAD and beats 2-round ProCAD with **fewer rounds** (1.02 vs. 1.07).
   - Under *missing* answers, free-text ProCAD collapses (49.0% invalid executions, 81.4% parameter corruption), whereas Spec Manager bypasses prose collapse for a **7.89×** lower mean CD (6.469 vs. 51.014).
   - Across all 1,600 dialogues, Three-Agent + Closed-Loop cuts downstream parameter corruption by **16.6×** ($26.6\% \to 1.6\%$).

2. **Adversarial / Physically Contradictory Confirmations & Engineering Sanity Guard ($N=100$, addresses W7):**
   We explicitly separate **four correctness notions** in Section 3 (*Specification Fidelity*, *User-Intent Fidelity*, *Engineering/Physical Validity*, *Geometric Similarity*) and add a deterministic **Engineering Sanity Guard** (`check_engineering_sanity`) after every provenance merge. Even an *answer-confirmed* parameter that violates physical feasibility (25 each: hole diameter $\ge$ host span, non-positive dimension, blind-cut depth $> 3\times$ thickness, fillet/chamfer $\ge 0.5\times$ thickness) is downgraded to *conflict-flagged* and re-queried. On 100 adversarial cases, provenance-only merging commits **100% corrupted specs**, whereas the Engineering Sanity Guard intercepts **100.0% (100/100)** and achieves **100.0% (100/100)** live recovery upon re-querying GPT-6.3 Astra.

---

## Response to Q3 (Algorithmic Contribution Beyond Engineering Integration)

> *What is the algorithmic contribution beyond combining established techniques? Can you provide a formal property or algorithm?*

Our revised Section 3–4 formalizes three irreducible algorithmic contributions:
1. **Provenance-Ranked Merge with Physical Sanity Guard:** Formalized via **Proposition 1 (Monotonic Provenance Dominance)**, separating information authority from physical feasibility so neither lower-ranked defaults nor physically impossible confirmations silently corrupt design intent.
2. **Ground-Truth-Free Bipartite Semantic Correspondence $\phi^*: V_S \to \mathcal{E}(G)$ with Soundness-with-Abstention:** Formalized via **Proposition 2**, combining intra-procedural AST data-flow propagation with normal-verified OCCT B-rep entity matching (dimension + 3D spatial anchor + Boolean polarity) and explicit *uncertain* abstention on non-static constructs.
3. **Failure-Causal Closed-Loop Routing:** Separating *missing intent* (re-clarify user) from *implementation violation* (diagnostic-grounded coder regeneration) under strict *rescue-or-zero-blocking* gating.

---

## Response to Q4 (AST Coverage, Uncertainty Rates & Complex CadQuery Generalization)

> *What proportion of real generated CAD programs can be analyzed reliably? How does performance change with helper functions, loops, conditionals, and complex operations?*

We upgraded L1 (`src/spec_verifier.py`) with **intra-procedural constant folding and data-flow propagation** (resolving `hole_d = plate_w / 8`, tuple unpacking, augmented assignments, math builtins, and pure helper functions) plus per-cause *uncertain* telemetry:
- **Full 1,469 ProCAD-coder programs:** 1,467/1,469 (99.86%) parse cleanly; **100.0%** of all 43,642 dimensional arguments resolve statically at **0.23 ms** mean latency (P50 0.11 ms, P95 0.38 ms).
- **40-Part Complex Parametric CadQuery Probe** (8 each: parametric expressions, pure helper functions, `for`-loop bolt arrays, fillets/chamfers, loft/revolve):
  - Overall AST argument coverage jumps from **78.6% (literal-only) $\to$ 96.4% (data-flow)** (parametric expressions: **0.0% $\to$ 100.0%**; helper functions: **75.0% $\to$ 100.0%**).
  - The remaining **3.6%** (all `loop_var` coordinates in `for`-loop arrays) emit explicit *uncertain* abstentions with **0.0% false rejections** and **100.0% L2 execution/pass rate**.
- We have also tightened our scope claims in Abstract/Limitations to focus on parametric mechanical parts rather than freeform NURBS or multi-body assemblies.

---

## Response to Q5 (Statistical Significance, Stratified Error Analysis & W4 Baselines)

> *Can you provide confidence intervals / paired statistical tests, error analysis on `clean_k0` / `underspec`, and stronger verification baselines?*

1. **Paired Bootstrap 95% CI (10,000 resamples) on Full Benchmark:** Over $n=1,461$ paired valid ambiguous solids, Three-Agent Cascade reduces mean CD over ProCAD-clarifier by $\Delta = -0.2189 \times 10^{-3}$ with **95% paired bootstrap CI $[-0.4671, -0.0244]$** (strictly negative, $p < 0.05$). (Wilcoxon $p = 0.177$ reflects that ~96% of easy cases tie near $0.07 \times 10^{-3}$ while the 4% carryover tail drops drastically—confirming the mechanism of provenance override.)
2. **Error Analysis (`clean_k0` & `underspec`):** On `clean_k0` (1,000 unambiguous prompts), all three systems match at $0.075 \times 10^{-3}$. Standalone Spec Manager trails ProCAD on `underspec_k1/k2` ($0.850/1.527$ vs. $0.307/0.593$) solely because the frozen ProCAD-coder relies on narrative prose distributions when omitted parameters are filled (medians are nearly identical: $0.074/0.078$ vs. $0.073/0.071$); Three-Agent Cascade eliminates this gap and beats ProCAD on **both** `underspec` strata ($0.240/0.325$).
3. **Stronger Verification & Frontier Baselines (W4, `stratified400`):**
   - **Execution-Feedback-Only vs. Deterministic L1+L2 vs. Frontier LLM-as-Reviewer (`gpt-6.3-astra`, $N=400$, 24 true failures $\text{CD} \ge 0.5$ or crash):**

| Verifier Baseline ($N=400$) | Recall | Specificity | NPV | Latency / Sample | API Calls (Tokens) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Execution-Feedback-Only | 4.2% (1/24) | 100.0% | 94.2% | — | 0 (0) |
| **Ours: Deterministic L1+L2 (calib.)** | **62.5% (15/24)** | **73.9%** | **96.9%** | **26.6 ms** | **0 (0)** |
| JSON Spec + LLM Reviewer (`gpt-6.3-astra`) | 83.3% (20/24) | 72.9% | 98.6% | 7,327 ms ($275\times$ slower) | 400 (1,165.5/sample) |

   - **Frontier Closed-Source Coder Transferability (`gpt-6.3-astra` Coder, $N=120$ balanced):** Appending our compact *answer-confirmed* override block (`Three-Agent -> gpt-6.3-astra`) improves L1 confirmed-parameter grounding over `ProCAD-clarifier -> gpt-6.3-astra` from **35.8% $\to$ 40.0%** (+4.2 pp, relative +11.6%) at identical latency (6.22 s) and 100.0% execution rate (83.3%–84.2% L2 B-rep compliance).

---

## Summary of Minor Fixes (All 9 Items Addressed)
1. Title updated to *"Text-to-CAD Systems"*.
2. Removed all awkward small-caps identifiers (`\textsc{answer-confirmed}`, `\textsc{ConfirmedValueMissing}`, etc.) in favor of clean academic prose.
3. Explicitly defined and unified the four-level correctness hierarchy throughout.
4. Formalized the feature–constraint graph $S=(V_S, E_S)$ and bipartite correspondence $\phi^*$.
5. Added 95% paired bootstrap CIs to primary Chamfer-distance improvements.
6. Clarified Table 6 denominators ($n=1,454 \to 1,455$ and $2,454 \to 2,455$ after Pass-2 rescue).
7. Documented exact environment (`Python 3.11.18`, `CadQuery 2.8.0`, RTX 3080 10 GB) and component-wise latency (`0.23 ms` L1, `26.2 ms` L2).
8. Added Page-1 10-part 3D CAD Teaser (`fig_teaser_cad.pdf`) and 5-case 3D Verifier Failure Taxonomy (`fig_verifier_failure_taxonomy.pdf`).
9. Expanded Limitations to explicitly distinguish provenance authority from engineering validity and bound scope to parametric mechanical parts.
