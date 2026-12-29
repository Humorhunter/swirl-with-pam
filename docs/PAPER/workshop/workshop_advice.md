针对你提出的 workshop 适配问题，结合 2026 年下半年的最新会议动态，我的核心判断是：**“World Models and Physical Reasoning”这个占位符已经偏窄，建议替换为更能锚定 2026 年社区共识缺口的名称。** 当前世界模型与物理推理的讨论重心，正从“模型能否在仿真中正确推理物理”转向“物理接地的世界模型能否可靠地部署到真实 embodied 系统中，并在部署后持续修正”。这个转向直接影响 workshop 的命名、scope 和 CFP 设计。

以下从命名建议、CFP 关键维度、以及操作路径三个方面展开。

---

## 一、占位符的问题与 2026 年可用的命名方向

“World Models and Physical Reasoning”的问题在于，它将两个词并置，却没有点明**两者之间的张力在哪里**。2026 年多个已公布的 workshop 都在用名称直接回应这个张力：

**方向 A：强调“物理接地”与“部署可靠性”**

IROS 2026 的 workshop 命名为 **Physical World Models for Scaling Embodied AI**，将 world models 定位为 embodied AI 的“扩展基础设施”，而不仅仅是推理工具。ECCV 2026 的 workshop 命名为 **Safe World Models for Trustworthy Embodied AI**，直接针对“物理幻觉”和部署可靠性。这两个名称的共同策略是：**把“物理推理”下沉为隐含要求，把“物理接地”和“可信部署”推到名称的显性位置**。

如果你的 workshop 面向 embodied AI / robotics 受众，可以考虑：
> **Physically Grounded World Models for Embodied Decision-Making**
> 或
> **World Models for Physical AI: Grounding, Reliability, and Deployment**

前者强调“grounding”这一核心缺口，后者同时覆盖可靠性与部署，与 NeurIPS 2026 “World Models for Physical AI” 的问题意识接近——该 workshop 明确将自身定位为弥合生成建模、RL、机器人和 CV 社区之间的碎片化，聚焦 evaluation、controllability、long-horizon consistency、sim-to-real 和 safety。

**方向 B：强调“持续适应”与“部署后学习”**

NeurIPS 2026 已有一个 **Continual World Models** workshop，其核心论点是：当前的 world models 大多被当作 frozen predictor 来评估，但物理智能要求系统能够注意到预测失败、纳入新观测、维持记忆并修正对物体、场景和动力学的理解。这是一个被 2026 年社区明确识别出来的、尚未被充分覆盖的缺口。如果你的 workshop 想避开与 IROS/ECCV 已有名称的直接重叠，可以围绕这个方向设计：
> **Adaptive and Continual World Models for Physical Interaction**

或者更简洁：
> **World Models That Keep Learning from Physical Feedback**

**方向 C：如果仍想保留“Physical Reasoning”**

如果物理推理是组织的核心身份，建议至少将其与一个 2026 年的具体缺口绑定，而不是作为并列名词使用：
> **Physical Reasoning Failures in World Models: Diagnosis, Evaluation, and Repair**

这个名称把“reasoning”从能力主张转化为**可操作的研究对象**（failures, diagnosis, evaluation, repair），也更适合 workshop 的论文征集——它邀请的是分析性、基准性和方法性工作，而不仅仅是展示模型在物理推理任务上的性能提升。

**我的建议**：如果 workshop 的目标受众横跨 CV、robotics 和 embodied AI，**方向 A 的 “World Models for Physical AI: Grounding, Reliability, and Deployment”** 在覆盖面和 2026 年时效性上最稳妥。如果希望有一个更尖锐的差异化定位，**方向 B 的 continual/adaptive 角度**在 NeurIPS 2026 已有先例但尚未饱和，值得考虑。


## 二、CFP 必须明确的四个维度：页数、匿名、archival、模板

用户提到的页数、匿名/非匿名、archival 要求和模板选项，在 2026 年 workshop 中呈现出明显的**分层策略**，而不是单一标准。

### 1. 页数：4 页 vs. 8 页 vs. “正文+无限参考文献”

2026 年 workshop 的页数设计存在两种主流模式：

- **紧凑型（4 页正文）** ：IROS 2026 Physical World Models workshop 明确为 4 页（不含参考文献），定位是 short paper / work-in-progress。这种模式适合希望收到大量早期工作、保持 workshop 讨论密度的场景。
- **标准型（8 页正文，参考文献不计）** ：AAAI-27 workshop 的 full paper 为 8 页，short/position/WIP 为 4 页，均不含参考文献；figures、tables、appendices 计入页数。ACL 系 workshop 也普遍采用 8 页正文 + 无限参考文献。
- **例外型（14 页正文）** ：ECCV 2026 Safe World Models workshop 的正式投稿正文为 14 页，同时接受 2–6 页的 Poster 论文（均不含参考文献）。这种设计适合与主会 archival 论文集对齐的 workshop。

**实操建议**：在你的 CFP 中，如果采用“8 页正文 + 无限参考文献”模式，需要**明确说明 figures/tables/appendices 是否计入**。AAAI-27 的做法是计入，IROS 模式则通常只计正文页数。这个细节不写清楚，会在截稿前制造大量咨询。

### 2. 匿名：双盲是主流，但存在单盲和“不要求匿名”的变体

2026 年 workshop 中，**双盲（double-blind）是压倒性主流**：IROS、ECCV、AAAI-27、ACL 系 workshop 均要求匿名投稿。

但存在值得注意的变体：
- **不要求匿名**：AACL 2026 PlurVA-LLM workshop 的 archival track 明确写着 “anonymization is not required”。这在 NLP 社区的部分 workshop 中存在，但不适用于 CV/robotics 系。
- **单盲**：较少见，但在某些以“position paper”或“industry track”为主的 workshop 中可能出现。

**实操建议**：如果你的 workshop 面向 CV/robotics 社区，**默认采用双盲**，并在 CFP 中写明使用哪个模板的匿名模式（例如 IEEE 的 `\documentclass[doubleanonymous]{ieeeconf}`）。如果你希望吸引 industry 投稿且不介意作者身份可见，可以考虑设置一个 **non-anonymous industry/position track**，但主 track 仍建议双盲。

### 3. Archival：non-archival 是 workshop 的默认选项，但不是唯一选项

2026 年 workshop 在 archival 策略上分为三类：

**（a）纯 non-archival（最常见）**
IROS 2026 Physical World Models workshop 明确 non-archival：录用论文不进入 IROS proceedings，不影响后续投稿其他会议或期刊。AAAI-27 该 workshop 同样为非 archival。NeurIPS 2026 的 Long Context Foundation Models workshop 也是 non-archival，明确 “No submission will be indexed nor have archival proceedings”。

**（b）archival，且进入会议论文集**
ECCV 2026 Safe World Models workshop 的录用文章将收录在会议 proceedings 中，单独成列。

**（c）混合 track（archival + non-archival）**
AACL 2026 PlurVA-LLM workshop 同时设置 archival track 和 non-archival track，作者在投稿时选择。

**实操建议**：**纯 non-archival 是 workshop 最安全、最不会抑制投稿意愿的选择**，尤其在世界模型这个 fast-moving 领域——很多作者不希望 workshop 论文被 archival 锁定，以便后续扩展后投主会。如果你希望 workshop 有“可引用的 proceedings”，再考虑 archival 或混合 track；但如果选择 archival，需要在 CFP 中明确版权归属和后续投稿限制（是否允许扩展版投其他 venue）。

### 4. 模板：不要写“按会议模板”，要写具体模板名称和版本

2026 年 workshop 的模板选择高度分散，没有统一的“workshop 模板”：

| 会议/workshop 类型 | 模板 |
|---|---|
| IROS 2026 workshop | **IROS Workshop Template**（双盲模式） |
| ECCV 2026 workshop | **ECCV 2026 Author Guide** 规定的模板 |
| AAAI-27 workshop | **AAAI-27 two-column format** |
| NeurIPS 2026 workshop | 通常 **NeurIPS LaTeX template**（Overleaf） |
| ACL 系 workshop | **ACL style-files** 或 **ACL Overleaf template** |
| ACM 系 workshop | **ACM Primary Article Template**（双栏） |



**实操建议**：在 CFP 的 “Submission Format” 部分，**直接给出模板名称、获取方式（Overleaf 链接或 downloadable zip），并说明匿名模式如何启用**。不要假设作者会自动去主会网站找模板——workshop 模板与主会模板经常不一致，这是截稿前最常见的 formatting desk-reject 来源。


## 三、一个可直接操作的 CFP 结构建议

结合上述分析，如果你正在起草 CFP，建议按以下顺序组织：

**Workshop Title**：采用一个把“物理接地/可靠性/适应”之一显性化的名称（见第一节）。

**Scope（2–3 句）** ：不要写 “This workshop brings together researchers interested in world models and physical reasoning.” 这种泛泛表述。写清楚**具体的张力**，例如：“World models can generate physically plausible videos yet fail catastrophically on contact-rich manipulation and long-horizon planning. This workshop focuses on the gap between **visual plausibility and actionable physical understanding**, and on evaluation protocols, failure diagnosis, and adaptation mechanisms that close it.”

**Submission Types & Page Limits**：
- Full paper：8 页正文（不含参考文献），或 4 页 short/WIP
- 明确 figures/tables/appendices 是否计入
- 如果设置 industry/position track，单独列出

**Anonymity**：双盲，明确 “Submissions must be anonymized; author names and affiliations must be omitted.”

**Archival Status**：在 CFP 开头或 “Important Information” 框中**加粗**说明：“**This is a non-archival workshop.** Accepted papers will not appear in the [conference] proceedings and do not preclude future publication elsewhere.” 如果采用 archival 或混合 track，逐 track 说明。

**Template**：给出模板名称和获取链接，注明 “Use the [template name] in **double-blind/anonymous mode**.”

**重要日期**：workshop 日期、截稿日期（含 AoE 时区）、录用通知、camera-ready。2026 年 workshop 的截稿日期分布很广，从 7 月到 11 月都有；如果你的 workshop 在 NeurIPS 2026（12 月），截稿通常在 8 月底至 9 月中旬；如果在 IROS 2026（10 月），则可能在 8 月上旬截止。日期一旦确定，建议在 CFP 和 OpenReview 页面保持一致。


**最后一点判断**：你不需要在 workshop 名称中同时覆盖 “world models” 和 “physical reasoning” 两个词才显得完整。2026 年最有效的 workshop 名称，是**用一个精确的缺口来定义社区**，而不是用两个宽泛的领域标签来圈定范围。IROS 和 ECCV 的 2026 workshop 都没有把 “physical reasoning” 放进名称，但它们讨论的核心问题恰恰是物理推理的失败与修复。名称的任务是吸引正确的论文，不是做领域综述。