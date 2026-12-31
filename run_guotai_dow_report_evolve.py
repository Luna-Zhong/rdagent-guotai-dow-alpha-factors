"""
RD-Agent 研报驱动 + 定向自主演化闭环脚本：郭泰 × Charles Dow（券商金工研报赋能版）
================================================================================
两阶段完整闭环：
  - Stage 1 (Loops 0 .. K-1)：调用 RD-Agent 原生 PDF 研报加载器 (FactorExperimentLoaderFromPDFfiles /
    extract_hypothesis_and_exp_from_reports)，直接读取 ./reports/ 目录下的
    专题研报 PDF，提取基准因子、由 Co-STEER 自动编写调试代码并在 Qlib 中回测评分；
  - Stage 2 (Loops K .. K+M-1)：在已拥有全部研报因子与 Qlib 实证反馈的同一条演化轨迹 (trace.hist) 上，
    仅以【郭泰 + Charles Dow 两句原话】（不附加任何人工预设数学公式暗示）驱动 RD-Agent 吸收研报有效算子，
    继续开展多轮跨机制交叉融合与自主进化。
"""

import asyncio
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import fire

# 加载 WSL2 与本地工作目录 .env 配置
load_dotenv("/root/rdagent_work/.env", override=False)
load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

# 与上一轮实验保持 100% 一致的 Qlib 训练/验证/样本外测试时间切分，确保严格公平对比
os.environ.setdefault("QLIB_FACTOR_TRAIN_START", "2014-01-01")
os.environ.setdefault("QLIB_FACTOR_TRAIN_END", "2021-12-31")
os.environ.setdefault("QLIB_FACTOR_VALID_START", "2022-01-01")
os.environ.setdefault("QLIB_FACTOR_VALID_END", "2023-12-31")
os.environ.setdefault("QLIB_FACTOR_TEST_START", "2024-01-01")
os.environ.setdefault("QLIB_FACTOR_TEST_END", "2026-11-25")

from rdagent.app.qlib_rd_loop.conf import FactorBasePropSetting
from rdagent.app.qlib_rd_loop.factor import FactorRDLoop
from rdagent.app.qlib_rd_loop.factor_from_report import extract_hypothesis_and_exp_from_reports
from rdagent.core.conf import RD_AGENT_SETTINGS
from rdagent.log import rdagent_logger as logger
from rdagent.scenarios.qlib.experiment.factor_experiment import QlibFactorExperiment
from rdagent.scenarios.qlib.proposal.factor_proposal import QlibFactorHypothesisGen


# 注意：本提示词仅提供郭泰与 Charles Dow 两句原话、研报衔接说明及纯代码工程规范，
# 不再像上一版脚本那样人为列举 Z-score、VWAP 等具体公式暗示，所有算子灵感均来自 Stage 1 读取的 PDF 研报与模型自主演化。
REPORT_DRIVEN_GUOTAI_DOW_GOAL = """
【核心研发目标】
请基于前序轮次从本地 PDF 金工研报中提取并回测验证的因子实证结果，将以下两句经典市场交易思想深度结合，进一步自主演化出更高质量的 A 股日频量价选股因子：

1. 郭泰：
   「任何股票出现大成交量都有其意义，通常在低点出现的大成交量是股价的支撑，在高点出现的大成交量是股价的压力。」

2. Charles Dow（1901年5月29日，《华尔街日报》）：
   「大量的交易活动意味着买方和卖方正常的平衡被猛烈地打破，之后价格将发生较大的变动。」

【基于研报实证的演化要求】
1. 充分吸收并超越前序轮次已测试的券商金工研报因子：仔细对比前序研报因子在 Qlib 回测中的 IC、RankIC、超额信息比率（IR）与最大回撤表现，分析哪些研报机制最有效、哪些存在噪声或缺陷，将不同研报中互补的优秀机制交叉融合与改进，使其更精准地体现上述两句话的联合逻辑。
2. 每轮建议提出 3 个物理逻辑清晰、数学公式明确且彼此具有差异化的新候选因子，严禁偏离上述两句话去生成无关的普通通用因子。
3. 代码工程规范（确保稳定快速运行）：
   - 仅使用 `daily_pv.h5` 中已有的基础日频字段（`$open`, `$high`, `$low`, `$close`, `$volume`, `$factor`），严禁使用任何未来数据（零前视偏差）。
   - 必须使用高度向量化的 Pandas / NumPy 矩阵运算（先 `.unstack('instrument')` 转为 `(datetime, instrument)` 二维宽表完成全部滚动或滞后矩阵计算，最后 `.stack()` 回 MultiIndex），严禁对日期或股票写慢速 Python 双层循环或 `rolling.apply(python_func)`，确保 18 年全市场数据在数秒内算完。
   - 妥善处理分母为 0、`inf`、`-inf`（统一替换为 `np.nan`），输出 MultiIndex `(datetime, instrument)` 格式至 `result.h5`（key='data'）。
""".strip()


_orig_prepare_context = QlibFactorHypothesisGen.prepare_context


def _report_informed_prepare_context(self, trace):
    ctx, json_flag = _orig_prepare_context(self, trace)
    ctx["RAG"] = (
        "Synthesize the empirical Qlib backtest results of the broker Financial Engineering research report factors "
        "already evaluated in trace history with Charles Dow's (1901) equilibrium-breaking volume principle and "
        "Guo Tai's low-point support vs. high-point resistance principle. Diagnose why prior report factors succeeded "
        "or underperformed, combine complementary mechanisms across reports, and propose 3 distinct, mathematically "
        "rigorous, fast vectorized daily OHLCV factors."
    )
    return ctx, json_flag


QlibFactorHypothesisGen.prepare_context = _report_informed_prepare_context


class ReportDrivenFactorRDLoop(FactorRDLoop):
    """
    前 K 轮直接从 report_folder 读取 PDF 金工研报提取因子回测；
    后 M 轮在同一 trace 上基于研报回测反馈与两句原话开展自主进化。
    """

    def __init__(
        self,
        prop_setting: FactorBasePropSetting,
        report_folder: str,
        max_factors_per_report: int = 3,
    ):
        super().__init__(prop_setting)
        folder = Path(report_folder)
        self.report_pdfs = sorted(folder.glob("*.pdf"))
        self.max_factors_per_report = max_factors_per_report
        logger.info(
            f"[ReportDrivenFactorRDLoop] Found {len(self.report_pdfs)} PDF reports in {folder}: "
            f"{[p.name for p in self.report_pdfs]}"
        )

    async def direct_exp_gen(self, prev_out: dict[str, Any]):
        while True:
            if self.get_unfinished_loop_cnt(self.loop_idx) < RD_AGENT_SETTINGS.get_max_parallel():
                # Stage 1: 原生读取 PDF 研报并提取因子
                if self.loop_idx < len(self.report_pdfs):
                    pdf_path = self.report_pdfs[self.loop_idx]
                    logger.info(
                        f"[Stage 1 - Report Ingestion] Loop {self.loop_idx}: Reading PDF report {pdf_path.name}"
                    )
                    exp = None
                    last_err = None
                    for attempt in range(2):
                        try:
                            exp = extract_hypothesis_and_exp_from_reports(str(pdf_path))
                            if exp is not None and len(exp.sub_tasks) > 0:
                                break
                        except Exception as err:
                            last_err = err
                            logger.warning(f"Attempt {attempt + 1} extracting {pdf_path.name} failed: {err}")

                    if exp is not None and len(exp.sub_tasks) > 0:
                        exp.based_experiments = [QlibFactorExperiment(sub_tasks=[], hypothesis=exp.hypothesis)] + [
                            t[0] for t in self.trace.hist if t[1]
                        ]
                        exp.sub_workspace_list = exp.sub_workspace_list[: self.max_factors_per_report]
                        exp.sub_tasks = exp.sub_tasks[: self.max_factors_per_report]
                        exp.base_features = self.plan["features"]
                        exp.base_feature_codes = self.plan["feature_codes"]
                        if exp.based_experiments:
                            exp.based_experiments[-1].base_features = self.plan["features"]
                            exp.based_experiments[-1].base_feature_codes = self.plan["feature_codes"]
                        logger.log_object(exp.hypothesis, tag="hypothesis generation")
                        logger.log_object(exp.sub_tasks, tag="experiment generation")
                        return {"propose": exp.hypothesis, "exp_gen": exp}

                    logger.warning(
                        f"PDF report {pdf_path.name} yielded no viable tasks (err={last_err}); falling back to propose."
                    )

                # Stage 2: 基于已回测研报轨迹开展自主演化
                logger.info(
                    f"[Stage 2 - Report-Informed Autonomous Evolution] Loop {self.loop_idx}: Generating evolved hypothesis"
                )
                hypo = self._propose()
                exp = self._exp_gen(hypo)
                exp.base_features = self.plan["features"]
                exp.base_feature_codes = self.plan["feature_codes"]
                if exp.based_experiments:
                    exp.based_experiments[-1].base_features = self.plan["features"]
                    exp.based_experiments[-1].base_feature_codes = self.plan["feature_codes"]
                return {"propose": hypo, "exp_gen": exp}
            await asyncio.sleep(1)


def main(
    report_folder: str = os.environ.get("RDAGENT_REPORT_DIR", "./reports"),
    evolve_loops: int = 4,
    max_factors_per_report: int = 3,
    step_n: int | None = None,
    all_duration: str | None = None,
    path: str | None = None,
):
    prop_setting = FactorBasePropSetting()
    if path is None:
        factor_loop = ReportDrivenFactorRDLoop(
            prop_setting=prop_setting,
            report_folder=report_folder,
            max_factors_per_report=max_factors_per_report,
        )
        total_loops = len(factor_loop.report_pdfs) + evolve_loops
    else:
        factor_loop = ReportDrivenFactorRDLoop.load(path, checkout=True)
        total_loops = evolve_loops

    factor_loop._init_base_features(None)
    factor_loop.plan["user_instruction"] = REPORT_DRIVEN_GUOTAI_DOW_GOAL
    if REPORT_DRIVEN_GUOTAI_DOW_GOAL not in factor_loop.trace.scen._background:
        factor_loop.trace.scen._background = (
            REPORT_DRIVEN_GUOTAI_DOW_GOAL + "\n\n" + factor_loop.trace.scen._background
        )

    logger.info(
        f"Starting ReportDrivenFactorRDLoop: {len(getattr(factor_loop, 'report_pdfs', []))} PDF report loops "
        f"+ {evolve_loops} autonomous evolution loops = {total_loops} total loops."
    )
    asyncio.run(factor_loop.run(step_n=step_n, loop_n=total_loops, all_duration=all_duration))


if __name__ == "__main__":
    fire.Fire(main)
