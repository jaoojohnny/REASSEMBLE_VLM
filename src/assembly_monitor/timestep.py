"""第 23 包：bolt 4 換時間點——在步驟裡面的 5 個位置各自判斷（bolt 4 從第 22 包起用來調整做法）。

- P0／P25／P50／P75／P100：每一步從開始到結束平均取 5 張手腕影格（擷取設定 uniform_n5_sb0_eb0），每個位置各自一個分類器
- E1：結束後 1 秒（＝第 19 包測試；用來檢查程式）
- D：只看步驟長度（一個數字），同樣的交叉驗證——看影像有沒有比「長短」多提供資訊
分類器是第 14 包凍結的 F2S2；分組與種子和第 19 包相同。所有做法用同一批步驟（每個位置和 E1 都有影格的）。
規則與預測：docs/package23_bolt4_timepoints.md；輸出：experiments/p23_bolt4_timepoints/
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import perpart as pp
from . import stepcls as sc

log = logging.getLogger(__name__)

OUT = Path("experiments/p23_bolt4_timepoints")
REF_P19 = Path("experiments/p19_stepcls_test/result.json")
PART = "bolt 4"
EB = 1.0                                  # 第 19 包凍結的時間點
N_POS = 5
SB_POS, EB_POS = 0.0, 0.0                 # 不加前後緩衝：5 張都在步驟裡面
POS_TEMPLATE = "uniform_n{n}_sb0_eb0_jpg"
POS = ("P0", "P25", "P50", "P75", "P100")
FRAC = {"P0": 0.0, "P25": 0.25, "P50": 0.5, "P75": 0.75, "P100": 1.0}
NEAR_END = ("P100", "P75", "P50", "P25", "P0")    # 差 2 點以內選比較靠近步驟結束的
CANDS = POS + ("E1", "D")
CAND_NAME = {"P0": "步驟開始（0%）", "P25": "25%", "P50": "50%", "P75": "75%", "P100": "步驟結束（100%）",
             "E1": "結束後 1 秒（＝第 19 包）", "D": "只看步驟長度"}
MARGIN = 0.02          # 規則 1：兩題平均要高 2 點
ALIGN_MARGIN = 0.03    # 規則 2：對準要高 3 點
DUR_MARGIN = 0.05      # 規則 3：對準要比只看長度高 5 點以上


class Stop(RuntimeError):
    """缺資料或檢查沒過，不計分。"""


# ---------------------------------------------------------------- 特徵


def pos_cfg(frames_root: str = sc.FRAMES_ROOT) -> dict[str, Any]:
    return {"frames_root": frames_root, "action": "insert", "sampling_template": POS_TEMPLATE, "cameras": ["hand"]}


def split_positions(arr: Any) -> dict[str, np.ndarray]:
    """segment_features 回傳的 [5, 1, dim] → {位置: 向量}；缺的影格（NaN）那一個位置不放。"""
    out = {}
    if arr is None:
        return out
    a = np.asarray(arr, float)
    for k, p in enumerate(POS):
        if k < a.shape[0] and np.isfinite(a[k, 0]).all():
            out[p] = a[k, 0]
    return out


def collect_features(tasks: list[dict[str, Any]], crop: Any, cache_root: Path = sc.CACHE_ROOT,
                     frames_root: str = sc.FRAMES_ROOT) -> list[dict[str, dict[str, np.ndarray]]]:
    """每題：{"E1": {步驟: 向量}, "P0": {…}, …, "P100": {…}}。E1 讀第 19 包的快取。"""
    from . import probe

    out = []
    cfg = pos_cfg(frames_root)
    for t in tasks:
        f: dict[str, dict[str, np.ndarray]] = {"E1": sc.task_features(t, EB, crop, Path(cache_root), frames_root)}
        for p in POS:
            f[p] = {}
        for s in t["instances"]:
            a = probe.segment_features(cfg, crop, {"segment_id": s["segment_id"], "part": t["name"]}, N_POS, Path(cache_root))
            for p, v in split_positions(a).items():
                f[p][s["segment_id"]] = v
        log.info("  %-14s 結束後 1 秒 %d；步驟內 %s", t["name"], len(f["E1"]), "／".join(f"{p} {len(f[p])}" for p in POS))
        out.append(f)
    return out


def extract_positions(tasks: list[dict[str, Any]], index_dir: str | Path = sc.STEP_INDEX, slim_dir: str = "data/slim",
                      frames_root: str = sc.FRAMES_ROOT, mapping_path: str = "configs/field_mapping.yaml",
                      workers: int = 4) -> dict[str, Any]:
    """每一步從開始到結束平均 5 張手腕影格（已有的略過）。"""
    from .extract import run_extraction
    from .mapping import load_mapping

    mapping = load_mapping(mapping_path)
    tot: dict[str, Any] = {"n_done": 0, "n_skipped": 0, "n_missing_frames": 0, "errors": []}
    for t in tasks:
        ids = [s["segment_id"] for s in t["instances"]]
        res = run_extraction(mapping=mapping, index_dir=index_dir, slim_dir=slim_dir, out_dir=frames_root,
                             part=t["name"], action="insert", which="steps", n_frames_list=(N_POS,), start_buffer=SB_POS,
                             end_buffer=EB_POS, cameras=["hand"], workers=workers, segment_ids=ids)
        log.info("  %-20s 步驟內 5 張：%3d 筆，新擷取 %d、已有 %d、缺格 %d", t["name"], len(ids), res["n_done"],
                 res["n_skipped"], res["n_missing_frames"])
        for k in ("n_done", "n_skipped", "n_missing_frames"):
            tot[k] += res[k]
        tot["errors"] += res["errors"]
    return tot


def durations(instances: list[dict[str, Any]]) -> dict[str, float]:
    return {s["segment_id"]: float(s["end_unix"] - s["start_unix"]) for s in instances}


# ---------------------------------------------------------------- 評分


def last_flags(instances: list[dict[str, Any]]) -> dict[str, bool]:
    mx: dict[str, int] = {}
    for s in instances:
        mx[s["parent"]] = max(mx.get(s["parent"], -1), s["order"])
    return {s["segment_id"]: s["order"] == mx[s["parent"]] for s in instances}


def _run(X: np.ndarray, y: np.ndarray, groups: list[str], hard: np.ndarray, lastf: np.ndarray, repeats: int) -> dict[str, Any]:
    r = pp.nested_cv(X, y, groups, "S2", repeats=repeats)
    judged = np.asarray(r["fail_rate"], float) > 0.5
    per = r["repeats"]
    return {"bal_mean": r["bal_mean"], "bal_min": r["bal_min"], "bal_max": r["bal_max"], "bals": [p["bal"] for p in per],
            "fail_recall": float(np.mean([p["ok_failure"] / p["n_failure"] for p in per])),
            "ok_recall": float(np.mean([p["ok_success"] / p["n_success"] for p in per])),
            "fail_rate": r["fail_rate"], "chosen": r["chosen"], "k_mean": r["k_mean"],
            "judged": judged.astype(int).tolist(), "hard_hit": int(np.sum(judged & hard)),
            "last_hit": int(np.sum(judged & lastf)), "ok_hit": int(np.sum(~judged & (y == 0)))}


def evaluate_task(task: dict[str, Any], feats: dict[str, dict[str, np.ndarray]], is_last: dict[str, bool],
                  cands: tuple[str, ...] = CANDS, repeats: int = pp.REPEATS, min_each: int = sc.MIN_EACH) -> dict[str, Any]:
    """feats：{"E1": …, "P0": …, …}，每個都是 {步驟: 向量}。所有做法用同一批步驟（每個位置和 E1 都有的）。"""
    full = [s for s in task["instances"] if s["segment_id"] in feats["E1"]]
    common = [s for s in full if all(s["segment_id"] in feats[p] for p in POS)]
    dur = durations(task["instances"])

    def arrays(inst):
        y = np.array([s["label"] for s in inst], int)
        hard = np.array([bool(s["label"]) and not is_last.get(s["segment_id"], True) for s in inst])
        lastf = np.array([bool(s["label"]) and is_last.get(s["segment_id"], True) for s in inst])
        return y, [s["recording_id"] for s in inst], hard, lastf

    ids = [s["segment_id"] for s in common]
    y, groups, hard, lastf = arrays(common)
    d = np.array([dur[i] for i in ids])
    res: dict[str, Any] = {"name": task["name"], "part": task["part"], "step": task["step"], "n": len(common),
                           "n_failure": int(y.sum()), "n_success": int(len(y) - y.sum()), "n_hard": int(hard.sum()),
                           "n_last_fail": int(lastf.sum()), "n_full": len(full),
                           "n_dropped": len(task["instances"]) - len(common), "n_dropped_positions": len(full) - len(common),
                           "ids": ids, "labels": y.tolist(),
                           "duration": {"median": float(np.median(d)) if len(d) else None,
                                        "median_failure": float(np.median(d[y == 1])) if y.any() else None,
                                        "median_success": float(np.median(d[y == 0])) if (y == 0).any() else None,
                                        "min": float(d.min()) if len(d) else None},
                           "before_end_median": {p: float(np.median((1 - FRAC[p]) * d)) if len(d) else None for p in POS},
                           "cands": {}}
    if res["n_failure"] < min_each or res["n_success"] < min_each:
        res["skipped"] = f"成功或失敗不到 {min_each} 筆"
        return res
    for c in cands:
        t0 = time.time()
        if c == "D":
            X = d.reshape(-1, 1)
        else:
            X = np.vstack([feats[c][i] for i in ids])
        res["cands"][c] = _run(X, y, groups, hard, lastf, repeats)
        res["cands"][c]["seconds"] = round(time.time() - t0, 1)
        log.info("  %-14s %-4s：兩類平均 %.1f%%（%.0f%%～%.0f%%）；%.0f 秒", task["name"], c,
                 res["cands"][c]["bal_mean"] * 100, res["cands"][c]["bal_min"] * 100, res["cands"][c]["bal_max"] * 100,
                 time.time() - t0)
    if len(common) != len(full) and "E1" in cands:     # 第 19 包的完整清單上再跑一次 E1，只用來檢查
        yf, gf, hf, lf = arrays(full)
        Xf = np.vstack([feats["E1"][s["segment_id"]] for s in full])
        res["E1_full"] = _run(Xf, yf, gf, hf, lf, repeats)
        res["E1_full"]["ids"] = [s["segment_id"] for s in full]
    return res


def which_step_for(cand: str, instances: list[dict[str, Any]], results: list[dict[str, Any]]) -> dict[str, Any]:
    tr = [{"name": t["name"], "step": t["step"], "ids": t["ids"], "judged": t["cands"][cand]["judged"]}
          for t in results if not t.get("skipped")]
    return sc.which_step(instances, tr)


def _first_by(order: tuple[str, ...], ok: Callable[[str], bool]) -> str | None:
    return next((c for c in order if ok(c)), None)


def summarize(results: list[dict[str, Any]], ws: dict[str, dict[str, Any]], margin: float = MARGIN,
              align_margin: float = ALIGN_MARGIN, dur_margin: float = DUR_MARGIN) -> dict[str, Any]:
    done = [t for t in results if not t.get("skipped")]
    if not done:
        raise Stop("沒有可以計分的題目")
    cands = tuple(c for c in CANDS if all(c in t["cands"] for t in done))
    avg = {c: float(np.mean([t["cands"][c]["bal_mean"] for t in done])) for c in cands}
    align = next((t for t in done if t["step"] == "Align"), None)
    twist = next((t for t in done if t["step"] == "Twist"), None)
    al = {c: (align["cands"][c]["bal_mean"] if align else None) for c in cands}
    tw = {c: (twist["cands"][c]["bal_mean"] if twist else None) for c in cands}
    hard = {c: (align["cands"][c]["hard_hit"] if align else 0) for c in cands}
    last = {c: (align["cands"][c]["last_hit"] if align else 0) for c in cands}
    # 規則 1：兩題平均 ≥ E1 ＋ 2 點，而且對準難題不比 E1 少；差 2 點以內選比較靠近結束的
    eligible = [c for c in NEAR_END if avg[c] >= avg["E1"] + margin - 1e-12 and hard[c] >= hard["E1"]]
    if eligible:
        best = max(avg[c] for c in eligible)
        pick = _first_by(NEAR_END, lambda c: c in eligible and avg[c] >= best - margin - 1e-12)
    else:
        pick = "E1"
    # 規則 2：對準單獨看——P0–P100 裡對準最高的（同分選靠近結束的）
    rule2: dict[str, Any] = {"best": None, "improved": False}
    if align:
        top = max(al[c] for c in POS)
        b = _first_by(NEAR_END, lambda c: al[c] >= top - 1e-12)
        rule2 = {"best": b, "align": al[b], "hard": hard[b], "gain": al[b] - al["E1"],
                 "improved": bool(al[b] >= al["E1"] + align_margin - 1e-12 and hard[b] >= hard["E1"])}
    # 規則 3：被選出的、對準最高的位置，對準有沒有比只看長度高 5 點以上
    rule3 = []
    if align and "D" in cands:
        for c in dict.fromkeys([pick, rule2["best"]]):
            if c is None:
                continue
            rule3.append({"cand": c, "align": al[c], "duration": al["D"], "gap": al[c] - al["D"],
                          "beats": bool(al[c] >= al["D"] + dur_margin - 1e-12)})
    return {"cands": list(cands), "avg": avg, "align": al, "twist": tw, "align_hard": hard,
            "align_n_hard": align["n_hard"] if align else 0, "align_last": last,
            "align_n_last": align["n_last_fail"] if align else 0,
            "which_step": {c: ws[c]["n_right"] for c in cands if c in ws},
            "n_failed": ws["E1"]["n_failed"], "always_most": ws["E1"]["always_most"],
            "eligible": eligible, "pick": pick, "improved": pick != "E1", "rule2": rule2, "rule3": rule3,
            "images_limited": any(not r["beats"] for r in rule3)}


def check_vs_p19(results: list[dict[str, Any]], path: Path = REF_P19, tol: float = 1e-9) -> dict[str, Any]:
    """E1（完整清單）的分數與每一步的判斷要和第 19 包測試完全相同。"""
    path = Path(path)
    if not path.exists():
        return {"status": "missing", "rows": []}
    ref = {t["name"]: t for t in json.loads(path.read_text(encoding="utf-8"))["tasks"]}
    rows, status = [], "same"
    for t in results:
        if t.get("skipped"):
            continue
        e = t.get("E1_full") or dict(t["cands"]["E1"], ids=t["ids"])
        r = ref.get(t["name"])
        if r is None or r.get("skipped") or r["ids"] != e["ids"]:
            rows.append({"name": t["name"], "status": "not_comparable"})
            status = "not_comparable" if status == "same" else status
            continue
        ok = abs(e["bal_mean"] - r["bal_mean"]) <= tol and e["judged"] == r["judged"]
        rows.append({"name": t["name"], "status": "same" if ok else "different", "mine": e["bal_mean"], "p19": r["bal_mean"]})
        if not ok:
            status = "different"
    return {"status": status, "rows": rows}


# ---------------------------------------------------------------- 執行（bolt 4）


def run_bolt4(index_dir: str = "data/index", out: Path = OUT, cache_root: Path = sc.CACHE_ROOT, frames_root: str = sc.FRAMES_ROOT,
              step_index: Path = sc.STEP_INDEX, ref_path: Path = REF_P19, do_extract: bool = True, force: bool = False,
              features: Callable[..., list[dict[str, dict[str, np.ndarray]]]] | None = None,
              repeats: int = pp.REPEATS) -> dict[str, Any]:
    out = Path(out)
    if (out / "result.json").exists() and not force:
        raise Stop(f"{out / 'result.json'} 已經有結果：事先登記的比較只跑一次")
    t0 = time.time()
    tasks = sc.build_tasks(index_dir, (PART,))
    if not tasks:
        raise Stop(f"{PART} 沒有成功、失敗都夠多的步驟")
    log.info("題目：%s", "、".join(f"{t['name']}（成功 {sum(1 - s['label'] for s in t['instances'])}／失敗 {sum(s['label'] for s in t['instances'])}）" for t in tasks))
    ext = None
    if do_extract:
        sc.write_step_index(tasks, step_index)
        ext = extract_positions(tasks, index_dir=step_index, frames_root=frames_root)
        e1 = sc.extract(tasks, (EB,), index_dir=step_index, frames_root=frames_root)     # 第 19 包已有，正常都略過
        for k in ("n_done", "n_skipped", "n_missing_frames"):
            ext[k + "_e1"] = e1[k]
        ext["errors"] += e1["errors"]
        log.info("影格：步驟內新擷取 %d、已有 %d、缺格 %d；結束後 1 秒新擷取 %d、已有 %d；錯誤 %d", ext["n_done"], ext["n_skipped"],
                 ext["n_missing_frames"], ext["n_done_e1"], ext["n_skipped_e1"], len(ext["errors"]))
        for e in ext["errors"][:10]:
            log.error("  %s", e)
    if features is None:
        crop = pp.make_encoders()["crop"]
        try:
            pp._check_crop_cache(Path(cache_root), crop.key)
            feats = collect_features(tasks, crop, Path(cache_root), frames_root)
        finally:
            crop.close()
    else:
        feats = features(tasks)
    inst = sc.step_instances(index_dir, PART)
    is_last = last_flags(inst)
    results = [evaluate_task(t, f, is_last, repeats=repeats) for t, f in zip(tasks, feats)]
    done_cands = [c for c in CANDS if all(c in t["cands"] for t in results if not t.get("skipped"))]
    ws = {c: which_step_for(c, inst, results) for c in done_cands}
    summary = summarize(results, ws)
    check = check_vs_p19(results, ref_path)
    res = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "part": PART, "eb": EB, "positions": list(POS),
           "sampling": POS_TEMPLATE.format(n=N_POS), "tasks": results,
           "which_step": {c: {k: v for k, v in ws[c].items() if k != "rows"} for c in ws},
           "which_step_rows": {c: ws[c]["rows"] for c in ws}, "summary": summary, "check_p19": check,
           "extract": {k: v for k, v in ext.items() if k != "errors"} if ext else None,
           "extract_errors": (ext or {}).get("errors", [])[:20], "seconds": round(time.time() - t0, 1)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(res, out / "report.md")
    return res


# ---------------------------------------------------------------- 報告


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{x * 100:.1f}%"


def _pts(x: float | None) -> str:
    return "–" if x is None else f"{x * 100:+.1f} 點"


def write_report(res: dict[str, Any], path: Path) -> None:
    s = res["summary"]
    cands = s["cands"]
    done = [t for t in res["tasks"] if not t.get("skipped")]
    L = ["# 第 23 包：bolt 4 換時間點——在步驟裡面的 5 個位置各自判斷", "",
         f"產生時間：{res['generated']}；分類器是第 14 包凍結的 F2S2，分組與種子和第 19 包測試相同（事先登記 `docs/package23_bolt4_timepoints.md`）。"
         "每個位置各自訓練、各自判斷；D 只給分類器步驟長度（秒）一個數字。", "",
         "> bolt 4 從第 22 包起用來調整做法：這裡的分數只說明「對 bolt 4 有效」。第 19 包的測試結果不受影響。", "",
         "## 每個位置大約在結束前幾秒（中位數）", "",
         "| 題目 | 步驟長度中位（成功／失敗） | " + " | ".join(POS) + " |", "|---|---|" + "---|" * len(POS)]
    for t in res["tasks"]:
        d = t["duration"]
        if d["median"] is None:
            continue
        L.append(f"| {sc.zh(t['step'])} | {d['median']:.1f} 秒（{d['median_success'] or 0:.1f}／{d['median_failure'] or 0:.1f}） | "
                 + " | ".join(f"{t['before_end_median'][p]:.1f} 秒" for p in POS) + " |")
    L += ["", "## 結果（兩類平均＝5 次重複的平均；括號＝最低～最高）", "",
          "| 做法 | 對準 | 旋轉 | 兩題平均 | 對準難題抓到 | 對準是最後一步：抓到 | 失敗在哪一步 |", "|---|---|---|---|---|---|---|"]
    by = {t["step"]: t for t in done}
    for c in cands:
        cells = []
        for st in ("Align", "Twist"):
            t = by.get(st)
            cells.append("沒做" if t is None else
                         f"{_pct(t['cands'][c]['bal_mean'])}（{t['cands'][c]['bal_min'] * 100:.0f}～{t['cands'][c]['bal_max'] * 100:.0f}）")
        L.append(f"| {c} {CAND_NAME[c]} | {cells[0]} | {cells[1]} | {_pct(s['avg'][c])} | {s['align_hard'][c]}/{s['align_n_hard']} | "
                 f"{s['align_last'][c]}/{s['align_n_last']} | {s['which_step'].get(c, '–')}/{s['n_failed']} |")
    L += ["- 對準難題＝對準失敗、而且後面還有別的步驟的那些；抓到＝5 次重複裡過半數判失敗。",
          f"- 失敗在哪一步：兩題都用同一個做法的分類器；一律答最多的那一步 {s['always_most']}/{s['n_failed']}。", "",
          "## 失敗、成功各答對多少", "", "| 題目 | " + " | ".join(cands) + " |", "|---|" + "---|" * len(cands)]
    for t in done:
        L.append(f"| {sc.zh(t['step'])}：失敗答對 | " + " | ".join(_pct(t["cands"][c]["fail_recall"]) for c in cands) + " |")
        L.append(f"| {sc.zh(t['step'])}：成功答對 | " + " | ".join(_pct(t["cands"][c]["ok_recall"]) for c in cands) + " |")
    r2 = s["rule2"]
    L += ["", "## 選擇（規則事先寫好）", "",
          f"1. **主要**：能取代 E1 的條件是兩題平均 ≥ E1（{_pct(s['avg']['E1'])}）＋ 2 點，而且對準難題不比 E1（{s['align_hard']['E1']} 筆）少。"
          "符合的：" + ("、".join(s["eligible"]) if s["eligible"] else "沒有") + "。",
          (f"   → **選 {s['pick']} {CAND_NAME[s['pick']]}**：之後 bolt 4 用這個時間點（要說普遍有效，之後要在開發零件的對準題上確認）。"
           if s["improved"] else "   → **保留 E1**：換到步驟裡面的時間點，沒有讓兩題整體變好。")]
    if r2["best"]:
        L.append(f"2. **對準單獨看**：P0–P100 裡對準最高的是 {r2['best']}（{_pct(r2['align'])}，比 E1 {_pts(r2['gain'])}；難題 "
                 f"{r2['hard']}/{s['align_n_hard']}）。條件是 ≥ E1 ＋ 3 點、而且難題不比 E1 少 → "
                 + ("**對準有改善**。" if r2["improved"] else "**對準沒有改善**。"))
    for r in s["rule3"]:
        L.append(f"3. **長度對照**：{r['cand']} 的對準 {_pct(r['align'])} vs 只看長度 {_pct(r['duration'])}（差 {_pts(r['gap'])}）→ "
                 + ("影像比步驟長度多提供了資訊。" if r["beats"] else "**影像比步驟長度多提供的資訊有限**（沒有高 5 點以上）。"))
    L += ["4. 從 5 個位置挑最好的會偏樂觀；挑出來的位置只當之後 bolt 4 的做法。", "", "## 檢查", ""]
    c = res["check_p19"]
    if c["status"] == "missing":
        L.append("- E1 vs 第 19 包：找不到第 19 包的 result.json，沒有比。")
    for r in c["rows"]:
        L.append(f"- E1 vs 第 19 包 {r['name']}：" + ("步驟清單不同，沒有比" if r["status"] == "not_comparable"
                                                    else f"{_pct(r['mine'])} vs {_pct(r['p19'])}、每一步的判斷 → {'相同' if r['status'] == 'same' else '**不同**'}"))
    if c["status"] == "different":
        L.append("- **E1 和第 19 包不同：流程可能有錯，上面的結果先不要用。**")
    L += ["", "## 注意", "",
          "- 對準難題只有 7 筆左右，差 1 筆可能只是運氣。",
          "- 對準步驟很短（中位不到 3 秒），P0 常常還在「接近」剛結束的畫面；位置之間的影格可能很像。"]
    for t in done:
        if t["n_dropped_positions"]:
            L.append(f"- {sc.zh(t['step'])}：{t['n_dropped_positions']} 步缺步驟內的影格，所有做法都不算這些步；"
                     "E1 另外在第 19 包的完整清單上跑一次做檢查。")
    if res.get("extract"):
        e = res["extract"]
        L.append(f"- 影格：步驟內新擷取 {e['n_done']}、已有 {e['n_skipped']}、缺格 {e['n_missing_frames']}；擷取錯誤 {len(res.get('extract_errors') or [])} 筆")
    L += [f"- 總共 {res['seconds']:.0f} 秒。", ""]
    path.write_text("\n".join(L), encoding="utf-8")
