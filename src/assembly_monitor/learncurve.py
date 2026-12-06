"""第 21 包：學習曲線——訓練時失敗的例子變少，步驟分類器差多少（只在 5 個開發零件，bolt 4 不碰）。

- 題目＝第 19、20 包的 5 題；數字＝C0（第 19 包凍結：步驟結束後 1 秒、手腕、中間 60%，1,536 個），只讀快取。
- 分類器＝第 14 包凍結的 F2S2；外層依錄影分組 5 折 × 10 次重複、內層 4 折挑參數（前 5 次和第 19 包相同）。
- 唯一的改變：每個外層訓練折裡，失敗的步驟只留 25%／50%／75%／100%（成功的全部留）；測試折不動。
  同一次重複、同一折，四種比例用同一個隨機排列取前面幾筆（25% ⊂ 50% ⊂ 75% ⊂ 100%）。
- 檢查：100% 的前 5 次重複要和第 20 包 C0 完全相同。
判讀規則：docs/package21_learncurve.md。輸出：experiments/p21_learncurve_dev/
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

OUT_DEV = Path("experiments/p21_learncurve_dev")
REF_P20 = Path("experiments/p20_stepboost_dev/result.json")
EB = 1.0                       # 第 19 包凍結的時間點
FRACS = (0.25, 0.5, 0.75, 1.0)
REPEATS = 10
MIN_KEEP = 2                   # 少給時至少留幾筆失敗例子
SUBSAMPLE_SEED = 20261121
MAIN_MIN_FAIL = 10             # 失敗 ≥ 10 筆的題目進主要判讀
RISE = 0.05                    # 100% 比 50% 高 ≥ 5 點（而且比 75% 高）→ 還在往上
FLAT = 0.02                    # 100% 比 50% 高不到 2 點 → 已經平了
VERDICT_ZH = {"rising": "還在往上", "flat": "已經平了", "unclear": "不確定"}


class Stop(RuntimeError):
    """缺資料或檢查沒過，不計分。"""


# ---------------------------------------------------------------- 少給失敗例子


def n_keep(n_fail: int, frac: float, min_keep: int = MIN_KEEP) -> int:
    """訓練折裡留幾筆失敗例子：四捨五入（0.5 進位），至少 min_keep 筆，最多全部。"""
    if frac >= 1.0:
        return int(n_fail)
    return int(min(n_fail, max(min_keep, int(np.floor(frac * n_fail + 0.5)))))


def keep_index(ytr: np.ndarray, frac: float, perm: np.ndarray, min_keep: int = MIN_KEEP) -> np.ndarray:
    """回傳訓練折裡要留的位置（遞增）：成功全部留；失敗依 perm 的順序取前 n_keep 筆。"""
    ytr = np.asarray(ytr, int)
    fail = np.flatnonzero(ytr == 1)
    if len(perm) != len(fail):
        raise ValueError("perm 的長度要等於訓練折的失敗筆數")
    chosen = fail[np.asarray(perm, int)[:n_keep(len(fail), frac, min_keep)]]
    return np.sort(np.concatenate([np.flatnonzero(ytr == 0), chosen]))


def curve_cv(X: np.ndarray, y: np.ndarray, groups: list[str], fracs: tuple[float, ...] = FRACS, repeats: int = REPEATS,
             outer: int = pp.OUTER, inner: int = pp.INNER, seed0: int = 0, perm_seed: int = SUBSAMPLE_SEED,
             min_keep: int = MIN_KEEP) -> dict[float, dict[str, Any]]:
    """凍結的 F2S2 巢狀交叉驗證，只是外層訓練折的失敗例子只留 frac。

    分組、內層的亂數種子和 perpart.nested_cv 相同，所以 frac＝1 時結果和 nested_cv 完全一樣。
    """
    y = np.asarray(y, int)
    out: dict[float, dict[str, Any]] = {f: {"repeats": [], "fail_votes": np.zeros(len(y))} for f in fracs}
    for r in range(repeats):
        pred = {f: np.full(len(y), -1) for f in fracs}
        ntr: dict[float, list[int]] = {f: [] for f in fracs}
        for i, (tr, te) in enumerate(pp.folds(y, groups, outer, seed0 + r)):
            ytr = y[tr]
            perm = np.random.default_rng([perm_seed, r, i]).permutation(int(ytr.sum()))
            for f in fracs:
                sub = tr[keep_index(ytr, f, perm, min_keep)]
                gsub = [groups[j] for j in sub]
                best, _ = pp.inner_select(X[sub], y[sub], gsub, "S2", seed=1000 * (seed0 + r + 1) + i, n_inner=inner)
                pred[f][te] = pp._fold_predict(X[sub], y[sub], X[te], "S2", [best])[best]
                ntr[f].append(int(y[sub].sum()))
        for f in fracs:
            assert (pred[f] >= 0).all()
            out[f]["fail_votes"] += pred[f]
            out[f]["repeats"].append({"bal": pp.bal_acc(y, pred[f]), **pp.counts(y, pred[f]),
                                      "n_fail_train": float(np.mean(ntr[f]))})
    res = {}
    for f in fracs:
        bals = [p["bal"] for p in out[f]["repeats"]]
        res[f] = {"bal_mean": float(np.mean(bals)), "bal_min": float(np.min(bals)), "bal_max": float(np.max(bals)),
                  "bal_first5": float(np.mean(bals[:5])), "bals": bals,
                  "n_fail_train": float(np.mean([p["n_fail_train"] for p in out[f]["repeats"]])),
                  "fail_rate": (out[f]["fail_votes"] / repeats).tolist(), "repeats": out[f]["repeats"]}
    return res


# ---------------------------------------------------------------- 評分與判讀


def evaluate_task(task: dict[str, Any], feats: dict[str, np.ndarray], fracs: tuple[float, ...] = FRACS,
                  repeats: int = REPEATS, min_each: int = sc.MIN_EACH) -> dict[str, Any]:
    inst = [s for s in task["instances"] if s["segment_id"] in feats]
    y = np.array([s["label"] for s in inst], int)
    groups = [s["recording_id"] for s in inst]
    res: dict[str, Any] = {"name": task["name"], "part": task["part"], "step": task["step"], "n": len(inst),
                           "n_failure": int(y.sum()), "n_success": int(len(y) - y.sum()),
                           "n_dropped": len(task["instances"]) - len(inst), "ids": [s["segment_id"] for s in inst],
                           "labels": y.tolist(), "main": int(y.sum()) >= MAIN_MIN_FAIL, "fracs": {}}
    if res["n_failure"] < min_each or res["n_success"] < min_each:
        res["skipped"] = f"成功或失敗不到 {min_each} 筆"
        return res
    X = np.vstack([feats[s["segment_id"]] for s in inst])
    t0 = time.time()
    cv = curve_cv(X, y, groups, fracs, repeats)
    res["seconds"] = round(time.time() - t0, 1)
    res["fracs"] = {str(f): cv[f] for f in fracs}
    res["paired"] = paired(cv, fracs)
    log.info("  %-20s %s", task["name"], "、".join(
        f"{f * 100:.0f}% {cv[f]['bal_mean'] * 100:.0f}%（失敗 {cv[f]['n_fail_train']:.1f} 筆）" for f in fracs))
    return res


def paired(cv: dict[float, dict[str, Any]], fracs: tuple[float, ...] = FRACS) -> dict[str, Any]:
    """同一次重複裡 100% 比其他比例高幾點、幾次比較高。"""
    top = np.array(cv[max(fracs)]["bals"])
    out = {}
    for f in fracs:
        if f == max(fracs):
            continue
        d = top - np.array(cv[f]["bals"])
        out[str(f)] = {"diff_mean": float(d.mean()), "n_higher": int(np.sum(d > 1e-12)), "n_lower": int(np.sum(d < -1e-12)),
                       "n": int(len(d))}
    return out


def verdict(avg: dict[float, float], rise: float = RISE, flat: float = FLAT) -> str:
    """事先寫好的規則（docs/package21_learncurve.md）：比 100%、75%、50%。"""
    gain, last = avg[1.0] - avg[0.5], avg[1.0] - avg[0.75]
    if gain >= rise - 1e-12 and last > 1e-12:
        return "rising"
    if gain < flat - 1e-12:
        return "flat"
    return "unclear"


def slope(t: dict[str, Any]) -> float | None:
    """50% → 100%：每多 1 筆失敗例子加幾（比例）；只當粗估。"""
    a, b = t["fracs"]["0.5"], t["fracs"]["1.0"]
    dn = b["n_fail_train"] - a["n_fail_train"]
    return None if dn <= 0 else (b["bal_mean"] - a["bal_mean"]) / dn


def summarize(task_results: list[dict[str, Any]], fracs: tuple[float, ...] = FRACS) -> dict[str, Any]:
    main = [t for t in task_results if not t.get("skipped") and t["main"]]
    ref = [t for t in task_results if not t.get("skipped") and not t["main"]]
    if not main:
        raise Stop(f"沒有失敗 ≥ {MAIN_MIN_FAIL} 筆、可以計分的題目")
    avg = {f: float(np.mean([t["fracs"][str(f)]["bal_mean"] for t in main])) for f in fracs}
    nfail = {f: float(np.mean([t["fracs"][str(f)]["n_fail_train"] for t in main])) for f in fracs}
    # 合起來的成對比較：每次重複先取主要題目的平均
    top = np.mean([t["fracs"]["1.0"]["bals"] for t in main], axis=0)
    half = np.mean([t["fracs"]["0.5"]["bals"] for t in main], axis=0)
    d = top - half
    slopes = [s for s in (slope(t) for t in main) if s is not None]
    return {"main": [t["name"] for t in main], "ref": [t["name"] for t in ref], "avg": {str(f): v for f, v in avg.items()},
            "n_fail_train": {str(f): v for f, v in nfail.items()}, "gain_100_50": avg[1.0] - avg[0.5],
            "gain_100_75": avg[1.0] - avg[0.75], "paired_100_50": {"n_higher": int(np.sum(d > 1e-12)),
                                                                   "n_lower": int(np.sum(d < -1e-12)), "n": int(len(d))},
            "verdict": verdict(avg), "slope_mean": float(np.mean(slopes)) if slopes else None,
            "task_verdict": {t["name"]: verdict({f: t["fracs"][str(f)]["bal_mean"] for f in fracs})
                             for t in main + ref}}


def check_against_p20(task_results: list[dict[str, Any]], path: Path = REF_P20, tol: float = 1e-9) -> dict[str, Any]:
    """100% 的前 5 次重複 vs 第 20 包 C0（同一批步驟、同樣的分組）。"""
    path = Path(path)
    if not path.exists():
        return {"status": "missing", "rows": []}
    ref = {t["name"]: t for t in json.loads(path.read_text(encoding="utf-8"))["tasks"]}
    rows, status = [], "same"
    for t in task_results:
        if t.get("skipped"):
            continue
        r = ref.get(t["name"])
        if r is None or r.get("skipped") or r["ids"] != t["ids"]:
            rows.append({"name": t["name"], "status": "not_comparable"})
            status = "not_comparable" if status == "same" else status
            continue
        mine, theirs = t["fracs"]["1.0"]["bal_first5"], r["cands"]["C0"]["bal_mean"]
        ok = abs(mine - theirs) <= tol
        rows.append({"name": t["name"], "status": "same" if ok else "different", "mine": mine, "p20": theirs})
        if not ok:
            status = "different"
    return {"status": status, "rows": rows}


# ---------------------------------------------------------------- 開發階段


def run_dev(index_dir: str = "data/index", out: Path = OUT_DEV, parts: tuple[str, ...] = pp.DEV_PARTS,
            cache_root: Path = sc.CACHE_ROOT, frames_root: str = sc.FRAMES_ROOT, ref_path: Path = REF_P20,
            enc: Any = None, features: Callable[..., dict[str, np.ndarray]] | None = None,
            repeats: int = REPEATS) -> dict[str, Any]:
    if sc.TEST_PART in parts or any(p in pp.RESERVED or p in pp.TEST_PARTS for p in parts):
        raise ValueError("第 21 包只用開發零件")
    t0 = time.time()
    out = Path(out)
    tasks = sc.build_tasks(index_dir, parts)
    if not tasks:
        raise Stop("開發零件裡沒有成功、失敗都夠多的步驟")
    log.info("題目 %d 個：%s", len(tasks), "、".join(
        f"{t['name']}（成功 {sum(1 - s['label'] for s in t['instances'])}／失敗 {sum(s['label'] for s in t['instances'])}）"
        for t in tasks))
    own = enc is None and features is None
    if own:
        enc = pp.make_encoders()["crop"]
    results = []
    try:
        if features is None:
            pp._check_crop_cache(Path(cache_root), enc.key)
        for t in tasks:
            f = (features or (lambda tk: sc.task_features(tk, EB, enc, Path(cache_root), frames_root)))(t)
            results.append(evaluate_task(t, f, repeats=repeats))
    finally:
        if own and enc is not None:
            enc.close()
    summary = summarize(results)
    check = check_against_p20(results, ref_path)
    res = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "fracs": list(FRACS), "repeats": repeats, "min_keep": MIN_KEEP,
           "subsample_seed": SUBSAMPLE_SEED, "tasks": results, "summary": summary, "check_p20": check,
           "seconds": round(time.time() - t0, 1)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    write_dev_report(res, out / "report.md")
    return res


# ---------------------------------------------------------------- 報告


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{x * 100:.0f}%"


def _pts(x: float) -> str:
    return f"{x * 100:+.1f} 點"


def write_dev_report(res: dict[str, Any], path: Path) -> None:
    s, fr = res["summary"], res["fracs"]
    L = ["# 第 21 包（開發階段）：學習曲線——訓練時失敗的例子變少，步驟分類器差多少", "",
         f"產生時間：{res['generated']}；分類器是第 14 包凍結的 F2S2，數字是第 19 包凍結的 C0（步驟結束後 1 秒、手腕）。"
         f"只改「外層訓練折留幾成失敗例子」（成功全部留、測試折不動）；外層 5 折 × {res['repeats']} 次重複。"
         "事先登記 `docs/package21_learncurve.md`。bolt 4 沒有碰。", "",
         "## 每題的兩類平均（括號：訓練時平均用了幾筆失敗例子）", "",
         "| 題目 | 成功／失敗（筆） | " + " | ".join(f"留 {f * 100:.0f}%" for f in fr) + " | 100% 比 50% | 方向 |",
         "|---|---|" + "---|" * len(fr) + "---|---|"]
    for group, title in ((s["main"], "主要"), (s["ref"], "參考")):
        for t in (x for x in res["tasks"] if x["name"] in group):
            p = t["paired"]["0.5"]
            L.append(f"| {title}：{t['part']} {sc.zh(t['step'])} | {t['n_success']}／{t['n_failure']} | "
                     + " | ".join(f"{_pct(t['fracs'][str(f)]['bal_mean'])}（{t['fracs'][str(f)]['n_fail_train']:.1f}）" for f in fr)
                     + f" | {_pts(p['diff_mean'])}（{p['n']} 次裡 {p['n_higher']} 次較高） | {VERDICT_ZH[s['task_verdict'][t['name']]]} |")
    skipped = [t for t in res["tasks"] if t.get("skipped")]
    for t in skipped:
        L.append(f"| {t['part']} {sc.zh(t['step'])} | {t['n_success']}／{t['n_failure']} | " + " | ".join("沒做" for _ in fr)
                 + f" | {t['skipped']} | – |")
    L += [f"| **主要 {len(s['main'])} 題平均** | | " + " | ".join(
        f"**{_pct(s['avg'][str(f)])}**（{s['n_fail_train'][str(f)]:.1f}）" for f in fr)
          + f" | **{_pts(s['gain_100_50'])}**（{s['paired_100_50']['n']} 次裡 {s['paired_100_50']['n_higher']} 次較高） | |", "",
          "- 兩類平均＝失敗的步驟答對率和成功的步驟答對率的平均；一律答成功＝50%。",
          "- 每格是 10 次重複的平均；同一次重複、同一折，比例小的例子一定包含在比例大的裡面。", "",
          "## 每題 10 次重複的範圍（最低～最高）", "",
          "| 題目 | " + " | ".join(f"留 {f * 100:.0f}%" for f in fr) + " |", "|---|" + "---|" * len(fr)]
    for t in res["tasks"]:
        if t.get("skipped"):
            continue
        L.append(f"| {t['part']} {sc.zh(t['step'])} | " + " | ".join(
            f"{_pct(t['fracs'][str(f)]['bal_min'])}～{_pct(t['fracs'][str(f)]['bal_max'])}" for f in fr) + " |")
    v = s["verdict"]
    L += ["", "## 判讀（規則事先寫好）", "",
          f"- 主要 {len(s['main'])} 題平均：100% 比 50% {_pts(s['gain_100_50'])}、100% 比 75% {_pts(s['gain_100_75'])}。",
          "- 規則：100% 比 50% 高 ≥ 5 點而且比 75% 高 → 還在往上；高不到 2 點 → 已經平了；其他 → 不確定。",
          f"- **結果：{VERDICT_ZH[v]}**。"]
    if v == "rising":
        L.append("- 在現有範圍內，失敗例子多一點，步驟分類器就會變好；支持「瓶頸是失敗例子太少」。")
        if s["slope_mean"] is not None:
            L.append(f"- 粗估：50% → 100% 之間，每多 1 筆失敗例子大約 {_pts(s['slope_mean'])}（主要題目平均；範圍外不一定照這個速度）。")
    elif v == "flat":
        L.append("- 在這個範圍內多給失敗例子幫助不大；瓶頸比較可能在分類器看到的資訊。")
    else:
        L.append("- 有一點上升，但不能下結論；看上面每題的方向。")
    c = res["check_p20"]
    L += ["", "## 檢查：100% 的前 5 次重複 vs 第 20 包 C0", ""]
    if c["status"] == "missing":
        L.append("- 找不到第 20 包的 result.json，沒有比。")
    else:
        for r in c["rows"]:
            if r["status"] == "not_comparable":
                L.append(f"- {r['name']}：步驟清單和第 20 包不同，沒有比")
            else:
                L.append(f"- {r['name']}：{_pct(r['mine'])} vs {_pct(r['p20'])} → {'相同' if r['status'] == 'same' else '**不同**'}")
        if c["status"] == "different":
            L.append("- **有題目和第 20 包不同：流程可能有錯，上面的結果先不要用。**")
    L += ["", "## 注意", "",
          "- 失敗例子最多的題目也只有 18 筆；這裡只能說「現有範圍內」的趨勢，不能外推。",
          "- 參考題目（失敗 7 筆）少給之後只剩 2–5 筆，不進判讀。",
          f"- 總共 {res['seconds']:.0f} 秒。", ""]
    path.write_text("\n".join(L), encoding="utf-8")
