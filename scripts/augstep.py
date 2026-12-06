"""第 22 包：bolt 4 多給訓練例子（多時間點影格、影像小變化）。用法：
  python -m scripts.augstep bolt4   # 擷取 bolt 4 結束後 0／0.5 秒影格、算 8 種小變化的 DINOv2 數字 → A0–A3 × 2 題 → 依規則選
說明：docs/package22_bolt4_aug.md；輸出：experiments/p22_bolt4_aug/
"""

from __future__ import annotations

import argparse
import logging

from assembly_monitor import augstep as ag
from assembly_monitor.util import KeepAwake, setup_logging

log = logging.getLogger("augstep")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="augstep", description="第 22 包：bolt 4 多給訓練例子")
    ap.add_argument("cmd", choices=["bolt4"])
    ap.add_argument("--log", default=None)
    args = ap.parse_args(argv)
    setup_logging(args.log, False)
    with KeepAwake():
        try:
            res = ag.run_bolt4()
        except ag.Stop as e:
            log.error("停止：%s", e)
            return 3
    s = res["summary"]
    log.info("兩題平均：%s", "、".join(f"{c} {s['avg'][c] * 100:.1f}%（對準難題 {s['align_hard'][c]}/{s['align_n_hard']}；"
                                       f"失敗在哪一步 {s['which_step'][c]}/{s['n_failed']}）" for c in ag.CANDS))
    log.info("選擇：%s", f"{s['pick']} {ag.CAND_NAME[s['pick']]}" if s["improved"] else "保留 A0（多給訓練例子沒有變好）")
    c = res["check_p19"]["status"]
    log.info("檢查（A0 vs 第 19 包）：%s", {"same": "相同", "different": "不同！", "missing": "沒有比", "not_comparable": "步驟清單不同，沒有比"}[c])
    log.info("報告：experiments/p22_bolt4_aug/report.md（%.0f 秒）", res["seconds"])
    if c == "different":
        return 4
    return 2 if res.get("extract_errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())
