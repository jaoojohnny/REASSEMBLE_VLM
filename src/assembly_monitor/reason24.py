"""第 24 包：bolt 4 為什麼失敗、怎麼修正——第一步：30 段失敗段的「失敗原因」標準答案。

標法（使用者 2026-12-04 決定）：
- Claude 先標（data/annotations/bolt4_fail30/ai__claude.jsonl；看第 4 包標註工具做的檢視圖與密集影格，標前不看任何模型答案）。
- 和「資料集步驟換原因」（reference__dataset_lowlevel.jsonl：Align→對不準、Twist→沒鎖上、Approach→接觸錯誤）不同的段，
  由使用者在裁決頁核對；其他段沿用 Claude 的答案（使用者也可以在裁決頁打開來改）。
- gold＝核對後的答案。報告要註明：標準答案主要來自 Claude、經使用者核對，不是兩份獨立標註。
類別與修正建議：configs/annotation_bolt4.yaml；規則與預測：docs/package24_bolt4_reason.md
"""

from __future__ import annotations

import json
import logging
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from .agreement import compare_sources, merge_gold
from .schema import AnnotationConfig, normalize_record, read_annotations, write_csv, write_jsonl
from .util import now_iso

log = logging.getLogger(__name__)

TASK = "bolt4_fail30"
PART = "bolt 4"
ACFG = Path("configs/annotation_bolt4.yaml")
PAGES = Path("data/derived/annotation")
ANN = Path("data/annotations")
CLAUDE = "ai__claude.jsonl"
REFERENCE = "reference__dataset_lowlevel.jsonl"
GOLD_STATUSES = ("approved", "adjudicated")


class Stop(RuntimeError):
    """缺檔，不能比較。"""


def load_cfg(path: str | Path = ACFG, mapping_path: str | Path = "configs/field_mapping.yaml") -> AnnotationConfig:
    from .mapping import load_mapping
    from .schema import load_annotation_config

    return load_annotation_config(path, load_mapping(mapping_path))


def _load(p: Path, cfg: AnnotationConfig) -> list[dict[str, Any]]:
    return [normalize_record(r, cfg) for r in read_annotations(p, cfg)]


def zh(cfg: AnnotationConfig, reason: str | None) -> str:
    if not reason:
        return "—"
    return f"{cfg.reasons.get(reason, {}).get('zh', reason)}"


def fix_for(cfg: AnnotationConfig, reason: str | None) -> str:
    return (cfg.reasons.get(reason or "", {}) or {}).get("fix", "")


def check(ann_dir: str | Path = ANN / TASK, task_dir: str | Path = PAGES / TASK, cfg: AnnotationConfig | None = None) -> dict[str, Any]:
    """Claude（A）對資料集參考（B）→ 爭議清單與裁決頁資料；再用使用者的裁決合併 gold。可以重複跑。"""
    cfg = cfg or load_cfg()
    ann, tdir = Path(ann_dir), Path(task_dir)
    pc, pr = ann / CLAUDE, ann / REFERENCE
    if not pc.exists():
        raise Stop(f"找不到 {pc}：Claude 的標註還沒放進來")
    if not pr.exists():
        raise Stop(f"找不到 {pr}：先跑 run_reason24_prepare.bat（會產生資料集參考標籤）")
    A, B = _load(pc, cfg), _load(pr, cfg)
    res = compare_sources({"A": A, "B": B}, cfg, ann / "reports", TASK, second="B")
    if tdir.is_dir():
        shutil.copyfile(res["compare_js"], tdir / "compare_data.js")
    try:
        from .annotate import render_markdown_html

        res["agreement_html"] = str(render_markdown_html(Path(res["agreement_md"])))
    except Exception as e:  # noqa: BLE001  （報告的 HTML 只是方便看）
        log.warning("agreement.html 沒做出來：%s", e)
    adj = [r for p in sorted(ann.glob("adjudication__*.jsonl")) for r in _load(p, cfg)]
    disputes = [r["segment_id"] for r in res["disputes"]]
    gold, rep = merge_gold(A, adj, disputes, cfg)
    write_jsonl(gold, ann / "gold.jsonl", cfg)
    write_csv(gold, ann / "gold.csv", cfg)
    flag = ann / "reports" / "needs_adjudication.flag"
    if rep["disputed_unresolved"]:
        flag.write_text("\n".join(rep["disputed_unresolved"]) + "\n", encoding="utf-8")
    elif flag.exists():
        flag.unlink()
    summ = summarize(A, B, gold, disputes, cfg)
    summ.update(n_adjudication_records=len(adj), merge=rep, generated=now_iso())
    (ann / "reports" / "check_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    write_summary_md(summ, A, B, gold, cfg, ann / "reports" / "check_summary.md")
    return {**summ, "agreement_md": res["agreement_md"], "disputes_csv": res["disputes_csv"],
            "needs_adjudication": bool(rep["disputed_unresolved"]), "summary_md": str(ann / "reports" / "check_summary.md")}


def summarize(A: list[dict[str, Any]], B: list[dict[str, Any]], gold: list[dict[str, Any]], disputes: list[str],
              cfg: AnnotationConfig) -> dict[str, Any]:
    a = {r["segment_id"]: r for r in A}
    b = {r["segment_id"]: r for r in B}
    g = {r["segment_id"]: r for r in gold}
    common = sorted(set(a) & set(b))
    agree = [s for s in common if a[s].get("failure_reason") == b[s].get("failure_reason")]
    final = {s: r for s, r in g.items() if r.get("review_status") in GOLD_STATUSES}
    changed = [s for s, r in final.items() if s in a and r.get("failure_reason") != a[s].get("failure_reason")]
    return {"n_claude": len(a), "n_reference": len(b), "n_common": len(common), "n_agree_reference": len(agree),
            "disputes": disputes, "n_disputes": len(disputes),
            "n_gold_final": len(final), "n_unresolved": len(g) - len(final),
            "n_changed_by_user": len(changed), "changed_by_user": changed,
            "gold_reasons": dict(Counter(r.get("failure_reason") or "—" for r in final.values()).most_common()),
            "claude_reasons": dict(Counter(r.get("failure_reason") or "—" for r in a.values()).most_common()),
            "reference_reasons": dict(Counter(r.get("failure_reason") or "—" for r in b.values()).most_common())}


def write_summary_md(s: dict[str, Any], A: list[dict[str, Any]], B: list[dict[str, Any]], gold: list[dict[str, Any]],
                     cfg: AnnotationConfig, path: Path) -> None:
    a = {r["segment_id"]: r for r in A}
    b = {r["segment_id"]: r for r in B}
    g = {r["segment_id"]: r for r in gold}

    def dist(d: dict[str, int]) -> str:
        return "、".join(f"{zh(cfg, k)} {v}" for k, v in d.items()) or "—"

    L = ["# 第 24 包：bolt 4 失敗原因的標準答案（核對狀況）", "", f"產生時間：{s['generated']}；類別 {cfg.reason_set}（configs/annotation_bolt4.yaml）。", "",
         "> 標準答案主要來自 Claude 的標註、經使用者核對（使用者 2026-12-04 決定），不是兩份獨立標註。", "",
         "## 數量", "",
         f"- Claude 標了 {s['n_claude']} 段；和資料集步驟換原因一樣的 {s['n_agree_reference']}/{s['n_common']} 段。",
         f"- 要使用者核對（和資料集不同）：{s['n_disputes']} 段；已有裁決紀錄 {s['n_adjudication_records']} 筆。",
         f"- 標準答案已定 {s['n_gold_final']} 段、還沒核對 {s['n_unresolved']} 段；使用者改掉 Claude 答案的 {s['n_changed_by_user']} 段。", "",
         "| 來源 | 原因分布 |", "|---|---|",
         f"| Claude | {dist(s['claude_reasons'])} |", f"| 資料集步驟換原因 | {dist(s['reference_reasons'])} |",
         f"| 標準答案（已定） | {dist(s['gold_reasons'])} |", "",
         "## 要核對的段", "", "| 段 | 資料集步驟 | 資料集→原因 | Claude | Claude 看到的 | 目前 |", "|---|---|---|---|---|---|"]
    for sid in s["disputes"]:
        ra, rb, rg = a.get(sid, {}), b.get(sid, {}), g.get(sid, {})
        steps = (rb.get("notes") or "").replace("低階技能：", "")
        now = "還沒核對" if rg.get("review_status") == "disputed" else f"已定：{zh(cfg, rg.get('failure_reason'))}"
        L.append(f"| {sid} | {steps} | {zh(cfg, rb.get('failure_reason'))} | {zh(cfg, ra.get('failure_reason'))} | "
                 f"{(ra.get('visible_evidence') or '').replace('|', '／')} | {now} |")
    L += ["", "核對方式：裁決頁（data\\derived\\annotation\\bolt4_fail30\\adjudicate.html）左側預設只列要核對的段；"
          "上方表格 A＝Claude、B＝資料集步驟換原因。看完影片後選你認為對的原因（可以按「套用這一列」帶入再修改）、選畫面難度，"
          "按「裁決完成」。全部看完按「匯出 JSONL」，再雙擊 run_reason24_check.bat。", ""]
    path.write_text("\n".join(L), encoding="utf-8")


# ================================================================ 第二步：誰說得出原因（和標準答案比）
#   R0 資料集步驟換原因（參考上限）；R1 第 19 包步驟分類器判的第一個失敗步驟換原因（全自動）；
#   R2 一律答標準答案最多的那一類；V1 Qwen3-VL-8B、V2 GPT 看影格直接選原因（configs/experiment_bolt4_reason24.yaml）。

SPLIT = Path("data/splits/bolt4_fail30")
EXP = Path("configs/experiment_bolt4_reason24.yaml")
OUT = Path("experiments/p24_bolt4_reason")
P19 = Path("experiments/p19_stepcls_test/result.json")
N_FRAMES, SB, EB = 8, 0.5, 1.0
CAMS = ("hama1", "hama2", "hand")
MODELS = {"qwen3vl_8b": "V1 Qwen3-VL-8B", "gpt61_sol": "V2 GPT"}
STEP_TO_REASON = {"Align": "misalignment", "Twist": "incomplete_insert", "Approach": "wrong_contact"}
MARGIN = 0.10        # 規則 1：答對比例要比 R1、R2 都高 10 點
MIS_MORE = 2         # 規則 3：抓到的對不準要比 R1 多 2 段
MIS_PRECISION = 0.5  # 規則 3：答對不準的段有一半以上真的是對不準


def fail_ids(index_dir: str | Path = "data/index") -> list[str]:
    from .schema import load_segment_infos

    segs = load_segment_infos(index_dir, "insert", PART)
    return sorted(k for k, v in segs.items() if v.dataset_result == "failure")


def write_split(index_dir: str | Path = "data/index", out: str | Path = SPLIT) -> dict[str, Any]:
    """只有 30 段失敗段的切分（集合名稱 dev，讓第 5 包的推論程式讀得到）；格式和 split.make_split 相同、有雜湊鎖。"""
    import csv

    from .split import SPLIT_COLS, file_sha256, load_units, lock_info

    rows = [dict(u, group=u["recording_id"], split="dev") for u in load_units(index_dir, "insert", PART)
            if u["dataset_result"] == "failure"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    csv_p = out / "split.csv"
    with csv_p.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=SPLIT_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in SPLIT_COLS})
    man = {"name": out.name, "created_at": now_iso(), "tool": "assembly_monitor.reason24",
           "spec": {"name": out.name, "action": "insert", "part": PART, "note": "第 24 包：bolt 4 全部失敗段（只問為什麼失敗）"},
           "counts": {"dev": {"n_segments": len(rows), "n_failure": len(rows), "n_success": 0}},
           "lock": lock_info(rows), "split_csv_sha256": file_sha256(csv_p), "locked": True}
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"dir": str(out), "n": len(rows)}


def extract_frames(ids: list[str], index_dir: str | Path = "data/index", slim_dir: str = "data/slim",
                   frames_root: str = "data/derived/frames", mapping_path: str = "configs/field_mapping.yaml",
                   workers: int = 4) -> dict[str, Any]:
    """30 段失敗段：標註起點前 0.5 秒到終點後 1 秒平均 8 張 × 3 台相機（已有的略過）。"""
    from .extract import run_extraction
    from .mapping import load_mapping

    return run_extraction(mapping=load_mapping(mapping_path), index_dir=index_dir, slim_dir=slim_dir, out_dir=frames_root,
                          part=PART, action="insert", which="reason24", n_frames_list=(N_FRAMES,), start_buffer=SB,
                          end_buffer=EB, cameras=list(CAMS), workers=workers, segment_ids=ids)


def r1_answers(index_dir: str | Path = "data/index", p19_path: str | Path = P19) -> dict[str, str]:
    """第 19 包步驟分類器（凍結、測試時的判斷）：每段第一個被判失敗的步驟換成原因；沒判到 → unknown。"""
    from . import stepcls as sc

    p = Path(p19_path)
    if not p.exists():
        raise Stop(f"找不到 {p}（第 19 包的結果）")
    tasks = [{"name": t["name"], "step": t["step"], "ids": t["ids"], "judged": t["judged"]}
             for t in json.loads(p.read_text(encoding="utf-8"))["tasks"] if not t.get("skipped")]
    ws = sc.which_step(sc.step_instances(index_dir, PART), tasks)
    return {r["segment_id"]: STEP_TO_REASON.get(r["pred"], "unknown") for r in ws["rows"] if r["failed"]}


def model_answers(exp: dict[str, Any], model_key: str, n_frames: int = N_FRAMES) -> dict[str, dict[str, Any]] | None:
    """讀模型的 predictions.jsonl（每段最後一筆）與 raw.jsonl 裡模型自己寫的修正建議。沒跑過 → None。"""
    from .vlm import _read_jsonl, extract_answer_json, latest_by_segment

    rd = Path(exp["out_dir"]) / exp["name"] / model_key / f"f{n_frames}"
    if not (rd / "predictions.jsonl").exists():
        return None
    preds = latest_by_segment(_read_jsonl(rd / "predictions.jsonl"))
    raws = latest_by_segment(_read_jsonl(rd / "raw.jsonl")) if (rd / "raw.jsonl").exists() else {}
    out = {}
    for sid, p in preds.items():
        fix = None
        txt = (raws.get(sid) or {}).get("repair_text") or (raws.get(sid) or {}).get("raw_text") or ""
        js = extract_answer_json(txt) if txt else None
        if js:
            try:
                fix = json.loads(js).get("fix")
            except (ValueError, AttributeError):
                fix = None
        reason = p.get("failure_reason") if p.get("status") == "ok" and p.get("result") == "failure" else None
        out[sid] = {"reason": reason, "status": p.get("status"), "result": p.get("result"),
                    "visible_evidence": p.get("visible_evidence"), "fix": fix if isinstance(fix, str) else None}
    return out


def score(gold: dict[str, str], answers: dict[str, str | None], ids: list[str]) -> dict[str, Any]:
    right = [answers.get(s) == gold[s] for s in ids]
    conf: dict[str, dict[str, int]] = {}
    for s in ids:
        c = conf.setdefault(gold[s], {})
        a = answers.get(s) or "沒答"
        c[a] = c.get(a, 0) + 1
    tp = sum(1 for s in ids if gold[s] == "misalignment" and answers.get(s) == "misalignment")
    said = sum(1 for s in ids if answers.get(s) == "misalignment")
    return {"n": len(ids), "n_right": sum(right), "acc": sum(right) / len(ids) if ids else None, "right": right,
            "confusion": conf, "mis_tp": tp, "mis_said": said, "mis_gold": sum(1 for s in ids if gold[s] == "misalignment"),
            "mis_precision": tp / said if said else None, "n_no_answer": sum(1 for s in ids if not answers.get(s))}


def evaluate(index_dir: str | Path = "data/index", ann_dir: str | Path = ANN / TASK, exp_path: str | Path = EXP,
             p19_path: str | Path = P19, out: str | Path = OUT, cfg: AnnotationConfig | None = None) -> dict[str, Any]:
    from .evaluate import mcnemar_exact
    from .vlm import load_experiment

    cfg = cfg or load_cfg()
    ann = Path(ann_dir)
    gp = ann / "gold.jsonl"
    if not gp.exists():
        raise Stop(f"找不到 {gp}：標準答案還沒合併（run_reason24_check.bat）")
    gold_recs = {r["segment_id"]: r for r in _load(gp, cfg)}
    if any(r.get("review_status") not in GOLD_STATUSES for r in gold_recs.values()):
        raise Stop("標準答案還有沒核對的段")
    gold_all = {s: r.get("failure_reason") for s, r in gold_recs.items()}
    ids_all = sorted(gold_all)
    ids = [s for s in ids_all if gold_all[s] != "unknown"]          # 主要：標準答案不是「看不出原因」的段
    ref = {r["segment_id"]: r.get("failure_reason") for r in _load(ann / REFERENCE, cfg)}
    top = Counter(gold_all[s] for s in ids).most_common()
    r2_reason = sorted([k for k, v in top if v == top[0][1]])[0]
    methods: dict[str, dict[str, Any]] = {"R0": {"name": "R0 資料集步驟換原因（參考上限）", "answers": ref},
                                          "R1": {"name": "R1 步驟分類器換原因（全自動）", "answers": r1_answers(index_dir, p19_path)},
                                          "R2": {"name": f"R2 一律答「{zh(cfg, r2_reason)}」", "answers": {s: r2_reason for s in ids_all}}}
    exp = load_experiment(exp_path)
    details: dict[str, dict[str, Any]] = {}
    for mk, name in MODELS.items():
        ans = model_answers(exp, mk)
        if ans is None:
            methods[mk] = {"name": name, "missing": True}
            continue
        details[mk] = ans
        methods[mk] = {"name": name, "answers": {s: a["reason"] for s, a in ans.items()},
                       "n_answered": sum(1 for s in ids_all if s in ans), "status": dict(Counter(a["status"] for a in ans.values()))}
    for m in methods.values():
        if m.get("missing"):
            continue
        m["main"] = score(gold_all, m["answers"], ids)
        m["all"] = score(gold_all, m["answers"], ids_all)
    r1, r2 = methods["R1"]["main"], methods["R2"]["main"]
    rules: dict[str, Any] = {}
    for mk in MODELS:
        m = methods[mk]
        if m.get("missing"):
            continue
        s = m["main"]
        rules[mk] = {"rule1": bool(s["acc"] >= r1["acc"] + MARGIN - 1e-12 and s["acc"] >= r2["acc"] + MARGIN - 1e-12),
                     "rule3": bool(s["mis_tp"] >= r1["mis_tp"] + MIS_MORE and (s["mis_precision"] or 0) >= MIS_PRECISION - 1e-12),
                     "vs_r1": mcnemar_exact(s["right"], r1["right"])}
    res = {"generated": now_iso(), "n_gold": len(ids_all), "n_main": len(ids), "gold_reasons": dict(Counter(gold_all.values()).most_common()),
           "r2_reason": r2_reason, "methods": {k: {kk: vv for kk, vv in v.items() if kk != "answers"} for k, v in methods.items()},
           "answers": {k: v.get("answers") for k, v in methods.items() if not v.get("missing")}, "gold": gold_all,
           "model_details": details, "rules": rules,
           "passed_rule1": [mk for mk, r in rules.items() if r["rule1"]],
           "passed_rule3": [mk for mk, r in rules.items() if r["rule3"]],
           "models_missing": [mk for mk in MODELS if methods[mk].get("missing")]}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    write_eval_report(res, cfg, out / "report.md")
    return res


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{x * 100:.1f}%"


def write_eval_report(res: dict[str, Any], cfg: AnnotationConfig, path: Path) -> None:
    M = res["methods"]
    order = ["R0", "R1", "R2", *MODELS]
    L = ["# 第 24 包：bolt 4 為什麼失敗——誰說得出原因", "",
         f"產生時間：{res['generated']}；事先登記 `docs/package24_bolt4_reason.md`；類別 {cfg.reason_set}。", "",
         "> 標準答案主要來自 Claude 的標註、經使用者核對，不是兩份獨立標註；標註時看得到資料集的步驟標記，"
         "所以 R0 的一致率有一部分是同一個資訊來源。bolt 4 是開發零件：這裡的數字只說明「對 bolt 4 有效」。", "",
         f"標準答案（{res['n_gold']} 段）：" + "、".join(f"{zh(cfg, k)} {v}" for k, v in res["gold_reasons"].items()), "",
         "## 原因答對多少", "", "| 做法 | 答對 | 抓到的對不準 | 答對不準的段裡真的是對不準 | 沒答原因 |", "|---|---|---|---|---|"]
    for k in order:
        m = M[k]
        if m.get("missing"):
            L.append(f"| {m['name']} | 沒有跑 | | | |")
            continue
        s = m["main"]
        L.append(f"| {m['name']} | {s['n_right']}/{s['n']}（{_pct(s['acc'])}） | {s['mis_tp']}/{s['mis_gold']} | "
                 f"{s['mis_tp']}/{s['mis_said']}（{_pct(s['mis_precision'])}） | {s['n_no_answer']} |")
    if res["n_main"] != res["n_gold"]:
        L.append(f"- 主要分數不算標準答案是「看不出原因」的段（{res['n_gold'] - res['n_main']} 段）。")
    L += ["", "## 混淆表（列＝標準答案，欄＝做法的答案）", ""]
    for k in order:
        m = M[k]
        if m.get("missing"):
            continue
        L.append(f"**{m['name']}**：" + "；".join(f"{zh(cfg, g)} → " + "、".join(f"{zh(cfg, a) if a != '沒答' else '沒答'} {n}" for a, n in sorted(c.items(), key=lambda x: -x[1]))
                                               for g, c in m["main"]["confusion"].items()))
        L.append("")
    L += ["## 判定（規則事先寫好）", ""]
    r1 = M["R1"]["main"]
    for mk in MODELS:
        m = M[mk]
        if m.get("missing"):
            L.append(f"- {m['name']}：沒有跑，不判定。")
            continue
        r = res["rules"][mk]
        s = m["main"]
        L.append(f"- {m['name']}：答對 {_pct(s['acc'])}，R1 {_pct(r1['acc'])}、R2 {_pct(M['R2']['main']['acc'])} → "
                 + ("**說得出原因**（規則 1）" if r["rule1"] else "沒有過規則 1") +
                 f"；和 R1 比：只有模型對 {r['vs_r1']['a_only']} 段、只有 R1 對 {r['vs_r1']['b_only']} 段（McNemar p＝{r['vs_r1']['p_value']:.3f}，只報不當門檻）。")
        L.append(f"  對準（規則 3）：抓到對不準 {s['mis_tp']} 段（R1 {r1['mis_tp']} 段）、答對不準的段裡真的是 {_pct(s['mis_precision'])} → "
                 + ("**直接問模型比較看得出對不準**" if r["rule3"] else "沒有比較看得出對不準"))
    if not res["passed_rule1"] and not res["models_missing"]:
        L.append("- **都沒有過規則 1：只看影格的模型沒有比「步驟分類器換原因」好，之後的做法用 R1（全自動）。**")
    L += ["", "## 每段的答案", "", "| 段 | 標準答案 | R0 | R1 | " + " | ".join(MODELS[m].split(" ", 1)[0] for m in MODELS) + " |",
          "|---|---|---|---|" + "---|" * len(MODELS)]
    ans = res["answers"]
    for sid in sorted(res["gold"]):
        cells = [zh(cfg, ans[k].get(sid)) if k in ans else "–" for k in ("R0", "R1", *MODELS)]
        L.append(f"| {sid} | {zh(cfg, res['gold'][sid])} | " + " | ".join(cells) + " |")
    L += ["", "## 修正建議", "", "原因對了，修正就對了（每一類原因對應一條修正，見 configs/annotation_bolt4.yaml）：", ""]
    for k, v in cfg.reasons.items():
        L.append(f"- {v.get('zh', k)}：{v.get('fix', '')}")
    ex = [(mk, sid, d) for mk, dd in res["model_details"].items() for sid, d in sorted(dd.items()) if d.get("fix")][:6]
    if ex:
        L += ["", "模型自己寫的修正（只當例子，不計分）：", ""]
        for mk, sid, d in ex:
            L.append(f"- {MODELS[mk]}｜{sid}｜{zh(cfg, d['reason'])}：{d['fix']}")
    L.append("")
    path.write_text("\n".join(L), encoding="utf-8")
