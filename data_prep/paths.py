"""共用路徑。暫存和輸出放在 HK_WORK（預設 data_prep/work，需要約 5 GB）。"""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("HK_WORK") or ROOT / "data_prep" / "work").resolve()
W = WORK.as_posix()
DICT = ROOT / "out" / "company_dict.json"
