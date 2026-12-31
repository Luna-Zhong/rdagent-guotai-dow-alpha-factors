# Report-Driven RD-Agent Alpha Factor Mining & Turnover Factor Enhancement
### 基于 Microsoft RD-Agent + Qlib 的研报驱动与零暗示自主进化量价五因子体系（郭泰 × Charles Dow）及传统换手率因子纠偏增强

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Agent](https://img.shields.io/badge/AI%20Agent-Microsoft%20RD--Agent%20%2B%20Qlib-0078D4)
![Universe](https://img.shields.io/badge/Market-China%20All--A%20(5%2C562%20Stocks)-E6211A)
![Sample](https://img.shields.io/badge/Period-2014.01--2026.09%20(OOS%202024--2026)-005BAC)
![License](https://img.shields.io/badge/License-MIT-green)

本项目将 **AI Agent 自动化量化投研（Microsoft RD-Agent + Qlib）** 与经典量价微观结构理论深度结合，围绕**郭泰高低位成交量支撑阻力法则**与 **Charles Dow（1901）异常成交量打破供需均衡定律**，构建了一套 **「Stage 1 文献先验提取 $\rightarrow$ Stage 2 零公式暗示自主进化 $\rightarrow$ Stage 3 严格样本前（2014–2023）低相关盲选」** 的三阶段因子研发与换手率因子改进体系。

在沪深全市场 **5,562 只 A 股（2014.01–2026.09，共 153 个持仓月；其中 2024.01–2026.09 共 33 个月为纯盲盒样本外）** 严格历史涨跌停与开盘成交约束下：
1. **纯量价零调参等权五因子（`ReportEvolved_EW5`，仅需日频 `OHLCV`）**：实现 **18.86%~19.13%** 多空年化收益、**10.18%** 极低波动率、信息比率 **IR = 1.85~1.88**，最大回撤较无研报原版腰斩至 **10.73%**，全期月胜率高达 **80.39%~81.05%**（样本外月胜率 **81.82%**）；同时剥离市值、`Ret20`、`Vol20`、`Turn20` 四大传统风格后，纯净残差 **IR = 1.36**（样本外残差 **IR = 1.48~1.51**）。
2. **传统换手率因子改进（`EW5 + STR20` / `EW5 + Turn20`）**：精准攻克传统换手率因子“不分高低位、在市场底部将放巨量反转优质股误判做空”的核心痛点——将换手稳定性因子 `-STR20` 全期多空 **IR 从 1.87 推升至 2.08~2.10**（年化收益 **34.90%~35.12%**，累计净值 **45.47~46.44 倍**，**2014–2026 连续 13/13 个自然年度 100% 全部双位数正收益**），并将传统换手率 `-Turn20` 全期 **IR 从 1.36 大幅提升至 1.67**（样本外 IR 从 `0.44` 翻倍至 **`0.88`**）。

---

## 一、 核心研究架构：为什么“文献先验 + Agent 自主进化”显著优于“纯 LLM 空想”或“死搬文献”？

```mermaid
flowchart LR
    A["量价微观结构专题文献 PDF"] -->|"Stage 1 (Loops 0-2)<br/>RD-Agent PDF Loader"| B["提取 9 个文献基准因子<br/>Qlib 沪深300 实证打分"]
    B -->|"自动反思淘汰高噪 60D 递归筹码<br/>保留四价重心与分位切割基元"| C["Stage 2 (Loops 3-6)<br/>仅输入郭泰×道氏原话(零公式暗示)"]
    C -->|"Co-STEER 自动编码向量化校验"| D["自主进化 12 个新因子<br/>(合计 21 个候选脚本)"]
    D -->|"Stage 3: 严格 2014-2023 样本前盲选<br/>综合得分排序 + |ρ| ≤ 0.60 贪心去重"| E["锁定五大正交核心子因子 G1~G5<br/>(内部相关性 -0.011 ~ +0.423)"]
    E --> F1["方案一: ReportEvolved_EW5<br/>1/5 零调参纯量价等权 (月胜率 81%)"]
    E --> F2["方案二: 换手率因子纠偏增强<br/>0.35 EW5 + 0.65 (-STR20) (IR=2.10)"]
```

- **痛点一（纯无研报 LLM 空想同质化）**：不提供文献先验时，LLM 倾向于在简单乘积加权（如 `Z_vol × Price_Pos`）附近打转，无研报版选出的前两大因子截面相关性高达 `+0.92`，且与传统 `Ret20` 相关性达 `-0.77`，在 2021、2023 量化拥挤年显著衰减。
- **痛点二（直接照搬复杂文献公式水土不服）**：消融实验表明，若只使用 Stage 1 从文献直接提取的因子等权合成（`Stage1_ReportOnly_EW`，不经过 Stage 2 进化），由于纯 OHLCV 环境下 60 日递归路径存活筹码（CYQ/CGO）的换手近似误差被逐日放大，全 A 股多空 `IR` 跌至仅 **`0.88~1.05`**。
- **闭环突破**：RD-Agent 在 `Loop 2` 自动读取 Qlib 回测反馈后，自主诊断并舍弃了高噪递归路线，转而沿**日内四价成交重心 $A_t = (O_t+H_t+L_t+C_t)/4$、尾部价格态分位切割、成本通道相对水位与 80% 分位巨量事件门控**方向进化出 $G_2, G_3, G_4$，与 Stage 1 沉淀的 $G_1, G_5$ 构成五维低相关拼图。

![RD-Agent 两阶段自主进化轨迹](charts/fig1_evolution_trajectory.png)

---

## 二、 郭泰 × 道氏五大核心子因子（$G_1 \sim G_5$）数学定义与微观逻辑

令日内四价成交重心 $A_t = \frac{O_t + H_t + L_t + C_t}{4}$（抗尾盘集合竞价操纵），所有子因子经 `2014–2023` 样本前校准后统一为**正向因子（越大越看涨，做多 `G10`、做空 `G1`）**：

| 代号 | 因子名称（来源轮次） | 核心数学公式 | 微观盘口逻辑与核心优势 |
| :---: | :--- | :--- | :--- |
| **$G_1$** | `CUT_PRICE_STATE_VOLAMP_20D`<br>*(Stage 1 Loop 0, `_eom`)* | $v_t = \ln\!\left(1 + \frac{V_t}{\bar{V}_{20,t}}\cdot\frac{H_t-L_t}{C_{t-1}}\right)$<br>$G_{1,t} = \overline{v}_{\tau \in W_{20}}(A_\tau \le Q_{0.25}^A) - \overline{v}_{\tau \in W_{20}}(A_\tau \ge Q_{0.75}^A)$ | **W 式高低价态量幅切割王牌**：直接丢弃中间 50% 平庸震荡噪音日，提取低价区放量承接强度减去高价区放量派发强度。**单因子全 A 股 IR 高达 2.10~2.12，13 年最大回撤仅 7.48%（样本外回撤 4.84%）**。 |
| **$G_2$** | `VWAP_POSITION_20D`<br>*(Stage 2 Loop 3, `_eom`)* | $\mathrm{VWAP}_{20,t} = \frac{\sum_{k=0}^{19} A_{t-k}V_{t-k}}{\sum_{k=0}^{19} V_{t-k}}$<br>$G_{2,t} = \frac{\mathrm{VWAP}_{20,t} - L_{20,t}}{H_{20,t} - L_{20,t}} - 1$ | **四价筹码成本通道水位（纯正交 Alpha 之王）**：全程不含月末收盘价 $C_t$，与传统 `Ret20` 相关性仅 **`+0.0027`**；十分组 **100% 严格单调**，**剥离四大传统风格后纯净残差 IR 逆势飙升至 1.57**。 |
| **$G_3$** | `VOLUME_WEIGHTED_PRICE_POSITION_10D_M20`<br>*(Stage 2 Loop 5, `_m20`)* | $\mathrm{Pos}_{10,t} = \frac{H_{10,t}-\mathrm{VWAP}_{10,t}}{H_{10,t}-L_{10,t}},\ \mathrm{VR}_{5/10,t} = \frac{\bar{V}_{5,t}}{\bar{V}_{10,t}}$<br>$G_{3,t} = -\frac{1}{20}\sum_{j=0}^{19} \mathrm{Pos}_{10,t-j}\cdot\mathrm{VR}_{5/10,t-j}$ | **双周灵敏成本下沉 × 量能加速比**：精准重罚“成本重心快速下移且近 5 日加速放量出逃”标的，20 日外层均值滤波压低换手。 |
| **$G_4$** | `VOL_SPIKE_REVERSAL_5D_M20`<br>*(Stage 2 Loop 3, `_m20`)* | $I_{\tau,k} = \mathbf{1}(V_{\tau-k} > Q_{0.80,\tau}^V)$<br>$G_{4,t} = \frac{1}{20}\sum_{j=0}^{19}\sum_{k=0}^{4} I_{t-j,k}\left(1-\frac{C_{t-j}}{C_{t-j-k}}\right)(1-2P_{t-j,k})$ | **80% 分位巨量破局四象限事后确认**：屏蔽 80% 普通成交日，仅在巨量破局后 1~4 日按高低位与事后走势四象限判别吸筹/出货/真突破。**2024–2026 盲盒样本外单因子 IR 高达 2.58（回撤仅 3.77%）**。 |
| **$G_5$** | `VOL_WEIGHTED_PRICE_SKEW_40D`<br>*(Stage 1 Loop 1, `_eom`)* | $w_{t-k} = \frac{V_{t-k}}{\sum_{j=0}^{39} V_{t-j}}$<br>$G_{5,t} = -\sum_{k=0}^{39} w_{t-k}\left(\frac{A_{t-k}-\mu_{40,t}}{\sigma_{40,t}}\right)^3$ | **40 日中期成交量加权价格三阶负偏度**：规避具有高位放量暴涨长右尾特征的“游资彩票股”，与 `Turn20 / STR20 / Vol20` 及 $G_4$ 几乎完全零相关。 |

![五大核心单因子十分组回测全景图](charts/all5_single_factors_backtest_overview.png)

---

## 三、 换手率因子改进机制：如何根治 `STR20` 与 `Turn20` 的“底部巨量错杀”？

传统的**换手率水平因子（`-Turn20`）**与**换手率稳定性因子（`-STR20`，20 日换手率标准差）**在 A 股长期超额显著，但存在一个结构性盲区：**仅统计换手均值或波动幅度，完全无视放量发生的价格水位**。每当熊市见底或超跌反弹启动（如 2019 年初、2024 年 2 月与 9 月），大批优质超跌股在地板价放巨量承接反转，其 `Turn20` 与 `STR20` 瞬间飙升，被传统换手率因子一刀切塞入空头组（`G1`），引发空头端剧烈回撤。

本项目在月末横截面三步标准化算子 $\widetilde{X}_{i,t}$（`3MAD` 去极值 $\rightarrow$ $\ln(\text{流通市值})$ OLS 残差中性化 $\rightarrow$ 横截面 `Z-score`）基础上，构建两套生产级复合方案：

1. **纯量价零调参等权方案（`ReportEvolved_EW5`）**：
   $$F_{\mathrm{EW5},i,t} = \frac{1}{5}\sum_{m=1}^{5} \widetilde{G}_{m,i,t}$$
2. **换手稳定性协同增强改进方案（`ReportEvolved_EW5 + STR20`）**：
   $$F_{\mathrm{Enh},i,t} = 0.35\,\widetilde{F}_{\mathrm{EW5},i,t} + 0.65\,\widetilde{\left(-S_{\mathrm{STR20},i,t}\right)}$$
   *(同理对传统均值换手率改进为 $0.45\,\widetilde{F}_{\mathrm{EW5},i,t} + 0.55\,\widetilde{(-\mathrm{Turn20}_{i,t})}$)*：
   - **高位爆巨量派发股**：`EW5` 与 `-STR20` 双双打出强负分，空头排雷威力倍增；
   - **底部爆巨量承接反转股**：`EW5`（尤其 $G_1$ 与 $G_4$）打出强正分，对冲 `-STR20` 的误杀负分，实现**“救出底部错杀、精准剔除顶部诱多”**。

---

## 四、 全市场实证绩效总表（5,562 只沪深 A 股，2014.01 – 2026.09，共 153 个月）

> **回测交易制度约束**：月末动态剔除北交所、ST/\*ST、上市未满 60 日次新股及当月停牌过半股；次月首日复权开盘价买入至月末复权收盘价结算（`ret_next_oc`）；严格执行**分板块历史涨跌停制度**（主板 10%、科创板 20%、创业板以 **2020-08-24** 注册制改革为界由 10% 切换至 20%），开盘涨停/停牌禁买、月末收盘跌停被动留仓。*(括号内标注等比例 10% 涨跌停对照口径结果)*

| 方案类别 / 因子名称 | 多空年化收益 | 年化波动率 | **全期信息比率 IR** | **最大回撤 MDD** | **月度胜率** | **年化 RankICIR** (月均RankIC) | **2024–2026 盲盒样本外 IR** (胜率 / 回撤) | **四风格剥离纯净残差 IR** (残差回撤) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **传统基准：`-Turn20`** (20日均换手) | 29.97% | 22.11% | `1.36` | 27.24% | 68.63% | `+2.28` (+0.1013) | `0.44` (51.5% / 27.2%) | — |
| **换手改进：`EW5 (45%) + (-Turn20) (55%)`** | **32.26%** | **19.31%** | **`1.67` (+22.8%)** | **25.79%** | **73.20%** | **`+3.05`** (+0.1042) | **`0.88` (63.6% / 25.8%)** | — |
| **传统基准：`-STR20`** (20日换手标准差) | 34.40% *(34.42%)* | 18.41% | `1.87` | 20.50% | 72.55% *(73.20%)* | `+2.84` (+0.1083) | `0.88` (63.6% / 20.5%) | — |
| **换手改进：`EW5 (35%) + (-STR20) (65%)` ★** | **34.90%** *(35.12%)* | **16.77%** | **`2.08` *(2.10)*** | **20.47%** | **73.86%** *(74.51%)* | **`+3.20` (+0.1088)** | **`1.08` (69.7% / 20.5%)** | **`1.15`** (17.25%) |
| **消融基准：`Stage1_ReportOnly_EW`** (仅提取不进化) | 11.88% *(19.97%)* | 13.46% | `0.88` *(1.05)* | 17.64% *(26.89%)* | 63.40% | `+2.23` (+0.0613) | `0.46` *(0.63)* | `0.23` *(0.65)* |
| **无研报原版：`GuoTai_Dow_Pure5`** | 21.57% | 13.42% | `1.61` | 19.33% | 73.86% | `+2.70` (+0.0645) | `1.33` (72.7% / 19.3%) | `1.10` (10.92%) |
| **无研报去重等权：`Prev_Pure4_EW`** | 21.66% | 15.45% | `1.40` | 25.72% | 70.59% | `+2.70` (+0.0702) | `0.97` (66.7% / 25.7%) | `1.01` (11.80%) |
| **有研报进化：`ReportEvolved_EW5` ★** | **18.86%** *(19.13%)* | **10.18%** | **`1.85` *(1.88)*** | **10.73% (腰斩)** | **80.39%** *(81.05%)* | **`+3.20` (+0.0632)** | **`1.27` (81.8% / 10.7%)** | **`1.36` (7.19%; 外 1.51)** |
| **王牌单因子 `$G_1$` (`CUT_VOLAMP_20D`) ★** | **20.86%** *(20.99%)* | **9.91%** | **`2.10` *(2.12)*** | **7.48% (最低)** | **75.16%** *(75.82%)* | **`+3.16`** (+0.0687) | **`1.96` (78.8% / 4.84%)** | `1.07` (21.42%) |
| **纯正交单因子 `$G_2$` (`VWAP_POS_20D`) ★** | 9.39% | **8.41%** | `1.12` | 15.48% | 67.32% | `+1.41` (+0.0274) | `0.33` (57.6% / 15.5%) | **`1.57` (6.02% 全场最高)** |
| **样本外冠军 `$G_4$` (`VOL_SPIKE_REV_5D`) ★** | 13.07% *(13.22%)* | 9.73% | `1.34` *(1.36)* | 19.67% | 68.63% | `+1.91` (+0.0368) | **`2.58` (84.8% / 3.77%)** | `0.27` (17.66%) |

---

## 五、 可视化回测结果画廊 (Backtest Visual Gallery)

### 1. 有研报进化版 vs 无研报原版 & 换手稳定性增强版：全期对数净值与动态回撤
![有研报进化版 vs 无研报原版净值与回撤](charts/report_evolved_vs_prev_nav_drawdown.png)

### 2. 全方案与传统量价/换手基准（STR20 / Turn20 / Barra STOM / Ret20）横向大比拼
![多空净值与信息比率横向对比](charts/fig5_baseline_comparison.png)

### 3. 纯量价五因子等权组合 `ReportEvolved_EW5` 十分组净值（月胜率 81%，MDD 10.73%）
![ReportEvolved_EW5 十分组净值](charts/fig3_ew5_10group_nav.png)

### 4. 换手率改进组合 `EW5 (35%) + (-STR20) (65%)` 十分组净值（年化 35.12%，IR 2.10，终值 46.4 倍）
![EW5 + STR20 增强组合十分组净值](charts/fig4_enh_str20_10group_nav.png)

### 5. 王牌切割单因子 $G_1$（`CUT_PRICE_STATE_VOLAMP_20D`）十分组净值（单因子 IR 2.12，MDD 7.48%）
![G1 单因子十分组净值](charts/fig2_g1_10group_nav.png)

### 6. 五大核心子因子与四大传统风格截面相关性热力图 & 2014–2026 分年度稳健性检验
| 传统风格正交性热力图 | 2014–2026 逐年表现（含 2024–2026 样本外） |
| :---: | :---: |
| ![风格相关性热力图](charts/fig6_style_corr_heatmap.png) | ![逐年多空表现柱状图](charts/fig7_yearly_bar.png) |

---

## 六、 仓库目录结构

```text
rdagent-guotai-dow-alpha-factors/
├─ config.py                                 # 统一路径与环境变量配置（零硬编码绝对路径）
├─ guotai_dow_report_evolved_scheme.py       # ★ 核心生产模块：G1~G5 向量化计算、1/5 等权合成与 STR20 换手增强合成
├─ run_guotai_dow_report_evolve.py           # ★ RD-Agent 两阶段闭环入口（Stage 1 文献读取 + Stage 2 零暗示自主进化）
├─ backtest_engine.py                        # 全 A 股月频截面十分组回测引擎（3MAD + 市值中性化 + 分板块历史涨跌停）
├─ recompute_backtest_metrics.py             # 全量单因子、组合方案、样本外切分与四风格剥离纯残差复算脚本
├─ verify_limit_rules.py                     # 历史分板块（主板/科创板/创业板注册制）涨跌停与停牌规则对账校验
├─ guotai_dow_baseline_pure_scheme.py        # 对照基线模块：无研报原版五因子（F1~F5）向量化实现
├─ extract_trace.py                          # RD-Agent 演化轨迹（Loop 0~6 假设、代码、Qlib 反馈）结构化提取工具
├─ build_qlib_cn_data.py                     # 万得日频行情流式转 Qlib 二进制特征库（cn_data）构建脚本
├─ factors/                                  # ★ RD-Agent 自动编写并通过校验的全部 21 个候选因子源码 (.py)
│  ├─ L0~L2_Stage1_PDF_Report_*.py           # Stage 1 从文献 PDF 自动提取实现的 9 个基准因子
│  └─ L3~L6_Stage2_Autonomous_Evolution_*.py # Stage 2 基于回测反馈零暗示自主进化的 12 个创新因子
├─ charts/                                   # 14 张 300 DPI 高清实证图表（总览图、进化轨迹、十分组净值、相关性、分年度）
├─ results/                                  # 完整回测评估 JSON 与 7 轮 RD-Agent 演化日志摘要
│  ├─ hist_limit_aligned_metrics.json        # 分板块历史涨跌停口径下全套单因子、组合与四风格残差详细指标
│  ├─ ashare_comparison_evaluation.json      # 全部 20 个有效因子（月末/20日均双口径）与增强组合横向评测全表
│  ├─ evolution_summary.json                 # Loop 0~6 每轮 LLM 假设、数学公式、Qlib 回测得分与自我反思记录
│  └─ factor_manifest.json                   # 21 个自动演化因子的公式与变量清单
├─ docs/                                     # 深度专题技术文档
│  ├─ 01_五因子来源与换手率增强组合全解析.md
│  ├─ 02_五大因子数学公式与微观含义详解.md
│  ├─ 03_逐模块公式解剖速查手册.md
│  └─ 04_有研报进化vs无研报原版深度对比报告.md
├─ PROJECT_EXPERIENCE.md                     # 项目经历卡片（中英文简历要点、作品描述与高频面试问答）
├─ requirements.txt
└─ LICENSE
```

---

## 七、 快速复现与调用示例

### 1. 直接在自有量化框架中调用生产级因子与换手率增强模块

[`guotai_dow_report_evolved_scheme.py`](guotai_dow_report_evolved_scheme.py) 仅依赖 `numpy` 与 `pandas`，输入后复权日频宽表 `(index=datetime, columns=stock_code)` 即可在数秒内算出全市场因子与合成得分：

```python
from guotai_dow_report_evolved_scheme import (
    compute_report_evolved_subfactors,
    compute_str20,
    synthesize_equal_weight_composite,
    synthesize_str20_enhanced_composite,
)

# 1. 向量化计算五大核心量价子因子 G1 ~ G5 (纯 OHLCV, 零股本依赖)
subfactors = compute_report_evolved_subfactors(open_df, high_df, low_df, close_df, volume_df)

# 2. 月末横截面合成纯量价 1/5 等权因子 ReportEvolved_EW5 (3MAD + ln(MV) 中性化 + Z-score)
ew5_score = synthesize_equal_weight_composite(
    {name: df.loc[rebalance_dt] for name, df in subfactors.items()},
    float_mv=float_mv_df.loc[rebalance_dt],
)

# 3. 与 20 日换手率标准差 STR20 耦合，输出底部反转保护型换手增强因子 (0.35 EW5 + 0.65 (-STR20))
str20_df = compute_str20(turnover_df)
enhanced_score = synthesize_str20_enhanced_composite(
    ew5_slice=ew5_score,
    str20_slice=str20_df.loc[rebalance_dt],
    float_mv=float_mv_df.loc[rebalance_dt],
)
```

### 2. 复算全 A 股回测与消融指标 / 启动新一轮 RD-Agent 自主演化

```bash
pip install -r requirements.txt

# 基于本地月度与日频 Parquet 面板复算全部 21 组因子、样本外表现与四风格纯化残差
$env:ASHARE_PANEL_DATA_DIR = "path/to/your/parquet_data"
python recompute_backtest_metrics.py

# 在配置好 Microsoft RD-Agent 与 Qlib 数据的环境中启动两阶段文献读取 + 自主演化
python run_guotai_dow_report_evolve.py --report_folder ./reports --evolve_loops 4
```

---

## 八、 延伸深度文档

- [**五因子来源、换手率增强组合公式与实盘选型指南**](docs/01_五因子来源与换手率增强组合全解析.md)
- [**五大核心因子数学公式、变量词典与盘口微观含义详解**](docs/02_五大因子数学公式与微观含义详解.md)
- [**逐模块公式解剖速查手册（适合快速查阅与路演讲解）**](docs/03_逐模块公式解剖速查手册.md)
- [**有研报赋能进化版 vs. 无研报原版 vs. 纯照搬不进化版深度消融对比报告**](docs/04_有研报进化vs无研报原版深度对比报告.md)
- [**Project Experience（中英文简历项目经历档案）**](PROJECT_EXPERIENCE.md)

---

## License

Released under the [MIT License](LICENSE).
