# Project Experience — 项目经历档案

> 本文档整理了本项目的标准化项目名称、项目描述、核心创新点、实证成果以及可直接用于**中文简历 / 英文 CV / 个人作品集主页**的精炼表述。

---

## 一、 基础卡片信息 (Portfolio Metadata)

- **项目名称（中文）**：基于 RD-Agent 文献先验与自主进化的 A 股量价五因子挖掘及换手率因子增强体系（郭泰 × 道氏理论）
- **Project Title (English)**：Report-Driven LLM Agent Alpha Factor Mining & Turnover Factor Enhancement via Guo Tai × Dow Theory (RD-Agent + Qlib)
- **GitHub 仓库名 (Repo Slug)**：`rdagent-guotai-dow-alpha-factors`
- **作品链接 (GitHub URL)**：https://github.com/Luna-Zhong/rdagent-guotai-dow-alpha-factors
- **GitHub 仓库简介 (About)**：`基于 Microsoft RD-Agent + Qlib 的研报驱动与零暗示自主演化量价选股体系：融合郭泰与道氏量价理论挖掘低相关五因子（G1-G5），并实现对传统换手率因子（STR20 / Turn20）的底部反转纠偏增强（全A股 2014-2026 多空 IR=2.10）`
- **GitHub Topics 标签**：`quantitative-finance` `llm-agent` `rd-agent` `qlib` `factor-mining` `alpha-factors` `china-a-shares` `turnover-factor`
- **技术栈 (Tech Stack)**：`Python` · `Microsoft RD-Agent` · `Qlib` · `LightGBM` · `NumPy (Vectorized Sliding Window)` · `Pandas` · `PyArrow` · `Multi-Factor Orthogonalization`
- **实证样本覆盖**：全市场 5,562 只沪深 A 股，2014.01 – 2026.09（共 153 个持仓月；严格划分 2014–2023 样本前盲选期与 2024.01–2026.09 纯盲盒样本外测试期）

---

## 二、 项目概述与核心解决的问题

### 1. 一句话简介（适合作品集卡片）
构建基于 `Microsoft RD-Agent + Qlib` 的“文献先验导入 + 零公式暗示自主进化”两阶段 AI 量化挖因子闭环，融合郭泰高低位支撑阻力与道氏异常放量破局理论，在全 A 股挖掘出 5 枚低相关正交量价因子（`ReportEvolved_EW5` 月胜率 **81%**、四风格剥离纯残差 **IR = 1.36**），并成功解决传统换手率因子（`STR20` / `Turn20`）底部巨量反转误杀痛点，将增强组合多空 **IR 推升至 2.08~2.10（年化 35.12%，连续 13 年全正收益）**。

### 2. 项目详细描述
传统 LLM 自动挖因子面临“纯空想算子高度同质化（共线性超 `0.90`）”与“死搬复杂文献公式在纯日频数据下水土不服（如 60 日递归筹码近似误差放大）”的双重瓶颈；与此同时，经典换手率因子（`Turn20`、`STR20`）因无法区分放量发生的价格水位，常在市场底部将放巨量反转启动股误判做空。本项目打通了从万得日频数据转 Qlib 二进制特征库、RD-Agent Stage 1 原生解析 PDF 文献提取 9 个基准因子、Stage 2 基于 Qlib 实证反馈自动淘汰高噪递归筹码路线并零暗示进化出 12 个创新因子，到 Stage 3 仅在 `2014–2023` 样本前按 `|ρ| ≤ 0.60` 贪心去重盲选锁定五大核心因子（$G_1 \sim G_5$）的完整工程闭环，并在全 A 股分板块历史涨跌停制度下完成了消融实验、四风格正交纯化与换手率因子协同增强验证。

---

## 三、 中文简历版 Project Experience（可直接复制）

> **基于 RD-Agent 研报驱动进化的量价五因子挖掘与换手率因子增强研究** | 核心开发  
> **技术栈**：Python, Microsoft RD-Agent, Qlib, LightGBM, NumPy, Pandas | **作品链接**：https://github.com/Luna-Zhong/rdagent-guotai-dow-alpha-factors
> - **两阶段 AI Agent 因子进化架构**：基于 `RD-Agent + Qlib` 搭建 `ReportDrivenFactorRDLoop` 闭环——Stage 1 自动解析量价微观结构文献 PDF 提取 9 个基准因子回测打分，诊断并淘汰高噪 60 日递归筹码路线；Stage 2 撤除全部人工公式暗示，仅以郭泰与道氏量价原话驱动 Co-STEER 自主进化 12 个向量化日频因子（`sliding_window_view` 与中心矩代数展开实现秒级全市场矩阵计算）。
> - **零前视偏差盲选与四风格正交纯化**：严格锁定 `2014–2023` 样本前窗口按相关性 `|ρ| ≤ 0.60` 贪心去重选出 5 个低相关核心因子（内部相关性 `-0.01 ~ +0.42`，涵盖高低价态量幅切割 $G_1$、四价重心 VWAP 水位 $G_2$、80% 分位巨量门控反转 $G_4$ 及 40 日量加权价格偏度 $G_5$）；`1/5` 零调参等权组合在全 A 股（5,562 股，2014–2026）实现多空 **IR 1.85~1.88**、月胜率 **80.4%~81.1%**（2024–2026 样本外胜率 **81.8%**），最大回撤较无研报版腰斩至 **10.73%**；剥离市值、`Ret20`、`Vol20`、`Turn20` 四大风格后纯净残差 **IR 达 1.36**（单因子 $G_2$ 纯残差 **IR 达 1.57**）。
> - **传统换手率因子（STR20 / Turn20）纠偏改进**：针对传统换手类因子在市场底部误杀巨量承接反转股的结构性缺陷，引入郭泰×道氏高低位方向信号构建协同增强组合，将换手稳定性因子 `-STR20` 全期 **IR 从 1.87 提升至 2.08~2.10**（年化多空 **34.9%~35.1%**，累计净值 **45.5~46.4 倍**，**连续 13/13 年全部正收益**），并将传统换手率 `-Turn20` 全期 **IR 从 1.36 提升至 1.67**（样本外 IR 由 `0.44` 翻倍至 **`0.88`**）。

---

## 四、 English Resume / CV Version（可直接复制）

> **Report-Driven LLM Agent Alpha Factor Mining & Turnover Factor Enhancement (RD-Agent + Qlib)**  
> *Tech Stack: Python, Microsoft RD-Agent, Qlib, LightGBM, NumPy, Pandas* | *GitHub: https://github.com/Luna-Zhong/rdagent-guotai-dow-alpha-factors*
> - **Two-Stage Agentic Factor Evolution Pipeline**: Engineered a custom `ReportDrivenFactorRDLoop` on `Microsoft RD-Agent` and `Qlib` (CSI 300 + LightGBM): Stage 1 parsed quantitative microstructure PDFs into 9 baseline factors and autonomously pruned noisy 60-day recursive chip-survival formulas via backtest feedback; Stage 2 evolved 12 novel daily OHLCV factors from Guo Tai and Charles Dow's volume-price principles with zero manual formula hints.
> - **Strict Out-of-Sample Validation & Style Orthogonalization**: Locked top-5 low-collinearity factors (`|ρ| ≤ 0.60`, pairwise corr `-0.01 ~ +0.42`) strictly on pre-2024 data (`2014–2023`) and formed a zero-tuning `1/5` equal-weight composite (`ReportEvolved_EW5`). Across 5,562 China A-shares (`2014.01–2026.09`, realistic board-specific 10%/20% price limits), achieved **1.85–1.88** L-S IR, **80.4%–81.1%** monthly win rate (**81.8%** in `2024–2026` blind OOS), halved max drawdown to **10.73%** vs. non-report LLM baseline (`19.33%`), and retained a **1.36** pure residual IR after orthogonalizing against Size, `Ret20`, `Vol20`, and `Turn20` (single factor $G_2$ reached **1.57** residual IR).
> - **Turnover Factor Microstructure Enhancement**: Resolved the bottom-reversal false-shorting flaw of traditional turnover factors (`STR20` / `Turn20`) by coupling directional volume-price state signals, boosting `-STR20` L-S IR from **1.87 to 2.08–2.10** (**34.9%–35.1%** AnnRet, **45.5x–46.4x** cumulative NAV, **13/13** consecutive positive years) and lifting `-Turn20` IR from **1.36 to 1.67** (`2x` OOS IR improvement from `0.44` to `0.88`).

---

## 五、 面试高频技术追问速查 (Interview Q&A)

1. **Q：你们做了三组严格消融（只用研报不进化 `IR=1.05`、无研报纯进化 `IR=1.61`、有研报+进化 `IR=1.88`），为什么“只用研报不进化”反而最差？**
   - **A**：因为部分经典研报公式（如 60 日路径存活三角筹码分布 CYQ 和 CGO）在理论上依赖真实的每日自由流通换手率做递推；而在纯 OHLCV 环境下只能用相对成交量近似换手衰减率，60 天指数连乘会把估计误差急剧放大（实测全 A 股 IR 跌至 `0.09~0.64`），直接拖垮等权组合。RD-Agent 的核心价值就在于**通过 Qlib 真实回测反馈闭环完成“证伪与提纯”**——它自动保留了研报里真正稳健的高阶基元（四价重心 $A_t$、分位切割、量加权三阶矩），同时在 Stage 2 舍弃递归路线，进化出低噪声的 $G_2, G_3, G_4$。

2. **Q：为什么单因子 $G_2$（`VWAP_POSITION_20D`）原始 IR 是 `1.12`，剥离市值、反转、波动、换手四大风格后残差 IR 反而升到了 `1.57`？**
   - **A**：$G_2 = \frac{\text{VWAP}_{20} - L_{20}}{H_{20} - L_{20}} - 1$ 衡量的是“过去 20 天真实成交量重心落在高低极值箱体的哪个水位”，**分子分母全程没有用到月末最新收盘价 $C_t$**，因此它与传统短期涨跌幅反转 `Ret20` 的截面相关性仅为 **`+0.0027`**（完全正交）。在未剥离风格前，波动更大的反转和换手风格噪音掩盖了它细腻的筹码成本信号；剥离四大传统风格噪音后，其纯粹的筹码锁仓成本信息被彻底释放，残差波动率大幅下降、残差最大回撤仅 `6.0%`，因而在已有传统因子的多因子库里边际增量贡献极高。

3. **Q：你们是怎么防止 AI 挖因子过拟合的？**
   - **A**：从三个层面硬性设防：① **特征与算子极简性**（仅允许基础日频 OHLCV，且 Stage 2 提示词零人工公式暗示）；② **严格时间轴盲隔离**（Qlib 训练/验证截止于 `2023-12-31`，因子方向对齐与 `|ρ| ≤ 0.60` 贪心去重筛选 100% 仅允许读取 `2014–2023` 数据，`2024.01–2026.09` 共 33 个月完全锁死作为盲盒样本外）；③ **零自由度合成**（完全放弃样本内回归最优配权，直接采用 `1/5` 等权合成，样本外 33 个月依然取得 `81.8%` 月胜率与 `1.48~1.51` 纯净残差 IR）。
