"""第 21 包：學習曲線（只在開發零件；訓練時失敗例子只留 25%／50%／75%／100%）。用法：
  python -m scripts.learncurve dev   # 讀第 19 包已算好的 C0 數字 → 5 題 × 4 種比例 × 10 次重複 → 依規則判讀
說明：docs/package21_learncurve.md；輸出：experiments/p21_learncurve_dev/
"""

from __future__ import annotations

import argparse
import logging

from assembly_monitor import learncurve as lc
from assembly_monitor.util import KeepAwake, setup_logging

log = logging.getLogger("learncurve")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="learncurve", description="第 21 包：學習曲線（開發零件）")
    ap.add_argument("cmd", choices=["dev"])
    ap.add_argument("--log", default=None)
    args = ap.parse_args(argv)
    setup_logging(args.log, False)
    with KeepAwake():
        try:
            res = lc.run_dev()
        except lc.Stop as e:
            log.error("停止：%s", e)
            return 3
    s = res["summary"]
    log.info("主要 %d 題平均：%s", len(s["main"]), "、".join(f"{float(f) * 100:.0f}% → {v * 100:.0f}%" for f, v in s["avg"].items()))
    log.info("判讀：%s（100%% 比 50%% %+.1f 點）", lc.VERDICT_ZH[s["verdict"]], s["gain_100_50"] * 100)
    c = res["check_p20"]["status"]
    log.info("檢查（100%% 前 5 次 vs 第 20 包 C0）：%s", {"same": "相同", "different": "不同！", "missing": "沒有比",
                                                    "not_comparable": "步驟清單不同，沒有比"}[c])
    log.info("報告：experiments/p21_learncurve_dev/report.md（%.0f 秒）", res["seconds"])
    return 4 if c == "different" else 0


if __name__ == "__main__":
    raise SystemExit(main())
