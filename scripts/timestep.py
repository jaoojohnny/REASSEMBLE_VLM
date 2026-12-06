"""第 23 包：bolt 4 換時間點（步驟裡面的 5 個位置各自判斷）。用法：
  python -m scripts.timestep bolt4   # 擷取每一步開始到結束平均 5 張手腕影格、算 DINOv2 數字 → P0–P100、E1、只看長度 × 2 題 → 依規則選
說明：docs/package23_bolt4_timepoints.md；輸出：experiments/p23_bolt4_timepoints/
"""

from __future__ import annotations

import argparse
import logging

from assembly_monitor import timestep as ts
from assembly_monitor.util import KeepAwake, setup_logging

log = logging.getLogger("timestep")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="timestep", description="第 23 包：bolt 4 換時間點")
    ap.add_argument("cmd", choices=["bolt4"])
    ap.add_argument("--log", default=None)
    args = ap.parse_args(argv)
    setup_logging(args.log, False)
    with KeepAwake():
        try:
            res = ts.run_bolt4()
        except ts.Stop as e:
            log.error("停止：%s", e)
            return 3
    s = res["summary"]
    log.info("對準：%s", "、".join(f"{c} {s['align'][c] * 100:.1f}%（難題 {s['align_hard'][c]}/{s['align_n_hard']}）" for c in s["cands"]))
    log.info("旋轉：%s", "、".join(f"{c} {s['twist'][c] * 100:.1f}%" for c in s["cands"]))
    log.info("規則 1：%s", f"選 {s['pick']} {ts.CAND_NAME[s['pick']]}" if s["improved"] else "保留 E1")
    r2 = s["rule2"]
    if r2["best"]:
        log.info("規則 2：對準最高 %s（比 E1 %+.1f 點）→ %s", r2["best"], r2["gain"] * 100, "對準有改善" if r2["improved"] else "對準沒有改善")
    for r in s["rule3"]:
        log.info("規則 3：%s 對準比只看長度 %+.1f 點 → %s", r["cand"], r["gap"] * 100, "影像有多提供資訊" if r["beats"] else "影像多提供的資訊有限")
    c = res["check_p19"]["status"]
    log.info("檢查（E1 vs 第 19 包）：%s", {"same": "相同", "different": "不同！", "missing": "沒有比", "not_comparable": "步驟清單不同，沒有比"}[c])
    log.info("報告：experiments/p23_bolt4_timepoints/report.md（%.0f 秒）", res["seconds"])
    if c == "different":
        return 4
    return 2 if res.get("extract_errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())
