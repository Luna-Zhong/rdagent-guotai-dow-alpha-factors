"""
项目统一路径配置中心 (支持环境变量覆盖，开箱即用、零硬编码绝对路径)
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("ASHARE_PANEL_DATA_DIR", os.path.join(BASE_DIR, "data"))
RAW_DIR = os.environ.get("ASHARE_RAW_DIR", os.path.join(BASE_DIR, "raw_wind_csv"))
QLIB_OUT_DIR = os.environ.get("QLIB_CN_DATA_DIR", os.path.join(BASE_DIR, "qlib_data", "cn_data"))
REPORT_PDF_DIR = os.environ.get("RDAGENT_REPORT_DIR", os.path.join(BASE_DIR, "reports"))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CHARTS_DIR = os.path.join(BASE_DIR, "charts")

for _d in (RESULTS_DIR, CHARTS_DIR):
    os.makedirs(_d, exist_ok=True)
