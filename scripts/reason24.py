"""第 24 包：bolt 4 為什麼失敗、怎麼修正。用法：
  python -m scripts.reason24 check            # 第一步：Claude 的標註對資料集步驟換原因 → 要核對的段、裁決頁資料 → 合併標準答案
  python -m scripts.reason24 prepare-models   # 第二步：30 段失敗段的切分＋每段 8 張 × 3 台相機的影格
  python -m scripts.reason24 evaluate         # 第二步：R0／R1／R2／Qwen／GPT 和標準答案比，依規則判定
（標註頁與參考標籤用 python -m scripts.annotate build／reference --part "bolt 4" --annotation-config configs/annotation_bolt4.yaml --task bolt4_fail30；
  模型用 python -m scripts.run_vlm --experiment configs/experiment_bolt4_reason24.yaml）
說明：docs/package24_bolt4_reason.md；類別與修正建議：configs/annotation_bolt4.yaml
"""

from __future__ import annotations

import argparse
import logging

from assembly_monitor import reason24 as r24
from assembly_monitor.util import setup_logging

log = logging.getLogger("reason24")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reason24", description="第 24 包：bolt 4 為什麼失敗、怎麼修正")
    ap.add_argument("cmd", choices=["check", "prepare-models", "evaluate"])
    ap.add_argument("--log", default=None)
    args = ap.parse_args(argv)
    setup_logging(args.log, False)
    try:
        if args.cmd == "check":
            res = r24.check()
            log.info("Claude 和資料集步驟換原因一樣：%d/%d 段；要核對 %d 段；標準答案已定 %d 段、還沒核對 %d 段；使用者改掉 %d 段",
                     res["n_agree_reference"], res["n_common"], res["n_disputes"], res["n_gold_final"], res["n_unresolved"],
                     res["n_changed_by_user"])
            log.info("標準答案原因分布：%s", "、".join(f"{k} {v}" for k, v in res["gold_reasons"].items()) or "—")
            log.info("報告：%s", res["summary_md"])
            return 5 if res["needs_adjudication"] else 0
        if args.cmd == "prepare-models":
            ids = r24.fail_ids()
            sp = r24.write_split()
            log.info("切分：%s（%d 段失敗段）", sp["dir"], sp["n"])
            ex = r24.extract_frames(ids)
            log.info("影格（8 張 × 3 台相機）：新擷取 %d、已有 %d、缺格 %d；錯誤 %d", ex["n_done"], ex["n_skipped"],
                     ex["n_missing_frames"], len(ex["errors"]))
            for e in ex["errors"][:10]:
                log.error("  %s", e)
            return 2 if ex["errors"] else 0
        res = r24.evaluate()
    except r24.Stop as e:
        log.error("停止：%s", e)
        return 3
    for k, m in res["methods"].items():
        if m.get("missing"):
            log.info("  %-28s 沒有跑", m["name"])
        else:
            log.info("  %-28s 答對 %d/%d（%.1f%%）；抓到對不準 %d/%d", m["name"], m["main"]["n_right"], m["main"]["n"],
                     m["main"]["acc"] * 100, m["main"]["mis_tp"], m["main"]["mis_gold"])
    log.info("規則 1（說得出原因）：%s；規則 3（對不準）：%s", "、".join(res["passed_rule1"]) or "沒有",
             "、".join(res["passed_rule3"]) or "沒有")
    log.info("報告：%s/report.md", r24.OUT.as_posix())
    return 4 if res["models_missing"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
