"""第 22 包：bolt 4 多給訓練例子——多時間點影格、影像小變化（bolt 4 從這一包起用來調整做法）。

- A0 不多給（＝第 19 包測試；用來檢查程式）
- A1 多時間點：同一步結束後 0 秒、0.5 秒的影格當訓練複本
- A2 影像小變化：同一張 1 秒影格做 8 種位置上的小變化（平移、縮放、旋轉）當訓練複本
- A3 A1＋A2
測試時一律只看原本那一張（結束後 1 秒、原始裁切）；複本只加在訓練資料，和原圖同一支錄影、永遠同一折；
內層挑參數也只用原圖評分。分類器是第 14 包凍結的 F2S2；分組與種子和第 19 包相同。
規則與預測：docs/package22_bolt4_aug.md；輸出：experiments/p22_bolt4_aug/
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

OUT = Path("experiments/p22_bolt4_aug")
REF_P19 = Path("experiments/p19_stepcls_test/result.json")
PART = "bolt 4"
EB = 1.0                        # 第 19 包凍結的時間點（測試只看這一張）
EXTRA_EB = (0.0, 0.5)           # A1 的訓練複本
# 名稱、快取用代號、水平移動、垂直移動（畫面寬／高的比例）、裁切框倍數、旋轉角度（度，PIL 逆時針為正）
AUGS = (("左移", "sxm", -0.05, 0.0, 1.0, 0.0), ("右移", "sxp", 0.05, 0.0, 1.0, 0.0),
        ("上移", "sym", 0.0, -0.05, 1.0, 0.0), ("下移", "syp", 0.0, 0.05, 1.0, 0.0),
        ("放大", "zin", 0.0, 0.0, 0.9, 0.0), ("縮小", "zout", 0.0, 0.0, 1.1, 0.0),
        ("左轉", "rm5", 0.0, 0.0, 1.0, -5.0), ("右轉", "rp5", 0.0, 0.0, 1.0, 5.0))
CANDS = ("A0", "A1", "A2", "A3")   # A1 → A2 → A3 是「從簡單到複雜」的順序
CAND_NAME = {"A0": "不多給（＝第 19 包）", "A1": "多時間點（0／0.5 秒）", "A2": "影像小變化（8 種）", "A3": "多時間點＋影像小變化"}
MARGIN = 0.02
IDENTITY_TOL = 0.01
HALF = 0.3                      # 原本的裁切：中間 60%（pp.CROP_BOX＝0.2～0.8）


class Stop(RuntimeError):
    """缺資料或檢查沒過，不計分。"""


# ---------------------------------------------------------------- 影像小變化（純 PIL，可單獨測試）


def aug_box(w: int, h: int, dx: float, dy: float, scale: float) -> tuple[int, int, int, int]:
    """裁切框（像素）；dx＝dy＝0、scale＝1 時和原本的 pp.CROP_BOX 完全相同。"""
    cx, cy, half = 0.5 + dx, 0.5 + dy, HALF * scale
    box = (cx - half, cy - half, cx + half, cy + half)
    if min(box) < 0 or max(box) > 1:
        raise ValueError(f"裁切框超出畫面：{box}")
    return int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)


def transform(im: Any, dx: float = 0.0, dy: float = 0.0, scale: float = 1.0, angle: float = 0.0) -> Any:
    """整張影格先繞中心旋轉（不放大畫布），再用移動／縮放後的框裁切。"""
    from PIL import Image

    if angle:
        im = im.rotate(angle, resample=Image.BICUBIC, expand=False)
    return im.crop(aug_box(im.size[0], im.size[1], dx, dy, scale))


class AugEncoderSet:
    """8 種小變化共用同一個 DINOv2（第一次 encode 才載入，要 GPU）；每種變化有自己的快取代號。"""

    def __init__(self, cfg: dict[str, Any] | None = None):
        from . import probe

        self.cfg = dict(cfg or pp.ENCODER_CROP)
        self.base = probe.TransformersImageEncoder(self.cfg)
        self.loaded = False
        self.variants = {name: AugVariant(self, name, tag, (dx, dy, s, a)) for name, tag, dx, dy, s, a in AUGS}

    def encode_with(self, paths: list[str], params: tuple[float, float, float, float]) -> np.ndarray:
        from PIL import Image

        if not self.loaded:
            self.base.load()
            self.loaded = True
        b = self.base
        torch = b.torch
        feats = []
        bs = int(self.cfg.get("batch_size", 32))
        for i in range(0, len(paths), bs):
            imgs = [transform(Image.open(p).convert("RGB"), *params) for p in paths[i:i + bs]]
            inputs = b.processor(images=imgs, return_tensors="pt", **(self.cfg.get("processor_kwargs") or {}))
            inputs = inputs.to(b.device, dtype=b.dtype)
            with torch.inference_mode():
                o = b.net(**inputs)
            h_ = o.last_hidden_state.float()
            feats.append(torch.cat([h_[:, 0], h_[:, 1:].mean(dim=1)], dim=1).cpu().numpy())
        return np.concatenate(feats).astype(np.float32)

    def close(self) -> None:
        if self.loaded:
            self.base.close()
            self.loaded = False


class AugVariant:
    def __init__(self, owner: AugEncoderSet, name: str, tag: str, params: tuple[float, float, float, float]):
        self.owner, self.name, self.tag, self.params = owner, name, tag, params
        self.key = f"{owner.base.key}_aug_{tag}"

    def encode(self, paths: list[str]) -> np.ndarray:
        return self.owner.encode_with(paths, self.params)


def check_aug_cache(cache_root: Path, v: Any) -> None:
    ident = {"hf_id": pp.ENCODER["hf_id"], "processor_kwargs": pp.ENCODER["processor_kwargs"], "crop_half": HALF,
             "camera": "hand", "aug": v.name, "params": list(v.params)}
    p = Path(cache_root) / v.key / "_encoder.json"
    if p.exists():
        if json.loads(p.read_text(encoding="utf-8")) != json.loads(json.dumps(ident)):
            raise ValueError(f"{p.parent} 的特徵是用不同設定做的")
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(ident, ensure_ascii=False, sort_keys=True), encoding="utf-8")


# ---------------------------------------------------------------- 交叉驗證：複本只加在訓練資料


def expand(idx: np.ndarray, X: np.ndarray, extras: list[np.ndarray], y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """原圖 X[idx] 接上每一種複本（缺的那一列——NaN——略過）。extras 的每個陣列和 X 對齊。"""
    parts, ys = [X[idx]], [y[idx]]
    for E in extras:
        sub = E[idx]
        ok = np.isfinite(sub).all(axis=1)
        if ok.any():
            parts.append(sub[ok])
            ys.append(y[idx][ok])
    return np.vstack(parts), np.concatenate(ys)


def inner_select(X: np.ndarray, extras: list[np.ndarray], y: np.ndarray, groups: list[str], idx: np.ndarray,
                 seed: int, n_inner: int = pp.INNER) -> tuple[tuple, dict[tuple, float]]:
    """和 pp.inner_select 相同的分組與種子；訓練時加複本，評分只用原圖。"""
    keys = pp.grid_keys("S2")
    ytr = y[idx]
    gtr = [groups[j] for j in idx]
    preds = {key: np.zeros(len(idx), int) for key in keys}
    for itr, ite in pp.folds(ytr, gtr, n_inner, seed):
        Xa, ya = expand(idx[itr], X, extras, y)
        for key, p in pp._fold_predict(Xa, ya, X[idx[ite]], "S2", keys).items():
            preds[key][ite] = p
    scores = {key: pp.bal_acc(ytr, p) for key, p in preds.items()}
    return pp.choose(scores), scores


def aug_nested_cv(X: np.ndarray, extras: list[np.ndarray], y: np.ndarray, groups: list[str], repeats: int = pp.REPEATS,
                  outer: int = pp.OUTER, inner: int = pp.INNER, seed0: int = 0) -> dict[str, Any]:
    """extras 為空時和 pp.nested_cv(X, y, groups, "S2") 完全相同。"""
    y = np.asarray(y, int)
    per, chosen = [], {}
    fail_votes = np.zeros(len(y))
    for r in range(repeats):
        pred = np.full(len(y), -1)
        for i, (tr, te) in enumerate(pp.folds(y, groups, outer, seed0 + r)):
            best, _ = inner_select(X, extras, y, groups, np.asarray(tr), seed=1000 * (seed0 + r + 1) + i, n_inner=inner)
            chosen[str(best)] = chosen.get(str(best), 0) + 1
            Xa, ya = expand(np.asarray(tr), X, extras, y)
            pred[te] = pp._fold_predict(Xa, ya, X[te], "S2", [best])[best]
        assert (pred >= 0).all()
        fail_votes += pred
        per.append({"bal": pp.bal_acc(y, pred), **pp.counts(y, pred)})
    bals = [p["bal"] for p in per]
    return {"bal_mean": float(np.mean(bals)), "bal_min": float(np.min(bals)), "bal_max": float(np.max(bals)),
            "bals": bals, "repeats": per, "fail_rate": (fail_votes / repeats).tolist(),
            "fail_recall": float(np.mean([p["ok_failure"] / p["n_failure"] for p in per])),
            "ok_recall": float(np.mean([p["ok_success"] / p["n_success"] for p in per])), "chosen": chosen}


# ---------------------------------------------------------------- 評分與選擇


def last_flags(instances: list[dict[str, Any]]) -> dict[str, bool]:
    mx: dict[str, int] = {}
    for s in instances:
        mx[s["parent"]] = max(mx.get(s["parent"], -1), s["order"])
    return {s["segment_id"]: s["order"] == mx[s["parent"]] for s in instances}


def extras_for(cand: str, feats: dict[str, dict[str, np.ndarray]], ids: list[str], dim: int) -> list[np.ndarray]:
    names = {"A0": [], "A1": [f"eb{e:g}" for e in EXTRA_EB], "A2": [a[0] for a in AUGS]}
    names["A3"] = names["A1"] + names["A2"]
    out = []
    for n in names[cand]:
        f = feats.get(n, {})
        out.append(np.vstack([f[s] if s in f else np.full(dim, np.nan) for s in ids]))
    return out


def evaluate_task(task: dict[str, Any], feats: dict[str, dict[str, np.ndarray]], is_last: dict[str, bool],
                  cands: tuple[str, ...] = CANDS, repeats: int = pp.REPEATS, min_each: int = sc.MIN_EACH) -> dict[str, Any]:
    """feats：{"base": 原圖, "eb0": …, "eb0.5": …, "<小變化名稱>": …}，每個都是 {步驟: 向量}。"""
    inst = [s for s in task["instances"] if s["segment_id"] in feats["base"]]
    ids = [s["segment_id"] for s in inst]
    y = np.array([s["label"] for s in inst], int)
    groups = [s["recording_id"] for s in inst]
    hard = np.array([bool(s["label"]) and not is_last.get(s["segment_id"], True) for s in inst])
    lastf = np.array([bool(s["label"]) and is_last.get(s["segment_id"], True) for s in inst])
    res: dict[str, Any] = {"name": task["name"], "part": task["part"], "step": task["step"], "n": len(inst),
                           "n_failure": int(y.sum()), "n_success": int(len(y) - y.sum()), "n_hard": int(hard.sum()),
                           "n_last_fail": int(lastf.sum()), "n_dropped": len(task["instances"]) - len(inst),
                           "ids": ids, "labels": y.tolist(), "cands": {}}
    if res["n_failure"] < min_each or res["n_success"] < min_each:
        res["skipped"] = f"成功或失敗不到 {min_each} 筆"
        return res
    X = np.vstack([feats["base"][s] for s in ids])
    for c in cands:
        ex = extras_for(c, feats, ids, X.shape[1])
        t0 = time.time()
        r = aug_nested_cv(X, ex, y, groups, repeats=repeats)
        judged = np.asarray(r["fail_rate"], float) > 0.5
        n_extra = int(sum(np.isfinite(E).all(axis=1).sum() for E in ex))
        res["cands"][c] = {k: r[k] for k in ("bal_mean", "bal_min", "bal_max", "bals", "fail_recall", "ok_recall", "fail_rate", "chosen")}
        res["cands"][c].update(judged=judged.astype(int).tolist(), hard_hit=int(np.sum(judged & hard)),
                               last_hit=int(np.sum(judged & lastf)), ok_hit=int(np.sum(~judged & (y == 0))),
                               n_extra=n_extra, missing_extra=int(len(ex) * len(ids) - n_extra), seconds=round(time.time() - t0, 1))
        log.info("  %-14s %s：兩類平均 %.1f%%（%.0f%%～%.0f%%）；複本 %d；%.0f 秒", task["name"], c, r["bal_mean"] * 100,
                 r["bal_min"] * 100, r["bal_max"] * 100, n_extra, time.time() - t0)
    return res


def which_step_for(cand: str, instances: list[dict[str, Any]], results: list[dict[str, Any]]) -> dict[str, Any]:
    tr = [{"name": t["name"], "step": t["step"], "ids": t["ids"], "judged": t["cands"][cand]["judged"]}
          for t in results if not t.get("skipped")]
    return sc.which_step(instances, tr)


def summarize(results: list[dict[str, Any]], ws: dict[str, dict[str, Any]], cands: tuple[str, ...] = CANDS,
              margin: float = MARGIN) -> dict[str, Any]:
    done = [t for t in results if not t.get("skipped")]
    if not done:
        raise Stop("沒有可以計分的題目")
    avg = {c: float(np.mean([t["cands"][c]["bal_mean"] for t in done])) for c in cands}
    align = next((t for t in done if t["step"] == "Align"), None)
    hard = {c: (align["cands"][c]["hard_hit"] if align else 0) for c in cands}
    last = {c: (align["cands"][c]["last_hit"] if align else 0) for c in cands}
    eligible = [c for c in cands[1:] if avg[c] >= avg["A0"] + margin - 1e-12 and hard[c] >= hard["A0"]]
    if eligible:
        best = max(avg[c] for c in eligible)
        pick = next(c for c in cands[1:] if c in eligible and avg[c] >= best - margin - 1e-12)
    else:
        pick = "A0"
    return {"avg": avg, "align_hard": hard, "align_n_hard": align["n_hard"] if align else 0, "align_last": last,
            "align_n_last": align["n_last_fail"] if align else 0,
            "which_step": {c: ws[c]["n_right"] for c in cands}, "n_failed": ws[cands[0]]["n_failed"],
            "always_most": ws[cands[0]]["always_most"], "eligible": eligible, "pick": pick, "improved": pick != "A0"}


def check_vs_p19(results: list[dict[str, Any]], path: Path = REF_P19, tol: float = 1e-9) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {"status": "missing", "rows": []}
    ref = {t["name"]: t for t in json.loads(path.read_text(encoding="utf-8"))["tasks"]}
    rows, status = [], "same"
    for t in results:
        if t.get("skipped"):
            continue
        r = ref.get(t["name"])
        if r is None or r.get("skipped") or r["ids"] != t["ids"]:
            rows.append({"name": t["name"], "status": "not_comparable"})
            status = "not_comparable" if status == "same" else status
            continue
        mine, theirs = t["cands"]["A0"]["bal_mean"], r["bal_mean"]
        ok = abs(mine - theirs) <= tol and t["cands"]["A0"]["judged"] == r["judged"]
        rows.append({"name": t["name"], "status": "same" if ok else "different", "mine": mine, "p19": theirs})
        if not ok:
            status = "different"
    return {"status": status, "rows": rows}


def identity_check(task: dict[str, Any], base: dict[str, np.ndarray], augset: Any, frames_root: str = sc.FRAMES_ROOT,
                   n: int = 3) -> dict[str, Any]:
    """小變化的程式用「不變化」重算幾個步驟，和原本快取比（只在使用者電腦跑：要 GPU）。"""
    from . import probe

    cfg = {"frames_root": frames_root, "action": "insert", "sampling_template": "uniform_n{n}_sb0.5_eb%g_jpg" % EB, "cameras": ["hand"]}
    diffs = []
    for s in [s for s in task["instances"] if s["segment_id"] in base][:n]:
        si = probe.vlm.load_segment_frames(probe.frames_dir(cfg, task["name"]), cfg["sampling_template"].format(n=1),
                                           s["segment_id"], ["hand"])
        if si is None or not si.frames:
            continue
        v = augset.encode_with([si.frames[0].path], (0.0, 0.0, 1.0, 0.0))[0]
        diffs.append(float(np.max(np.abs(v - base[s["segment_id"]]))))
    return {"n": len(diffs), "max_diff": max(diffs) if diffs else None,
            "ok": bool(diffs) and max(diffs) < IDENTITY_TOL}


# ---------------------------------------------------------------- 執行（bolt 4）


def collect_features(tasks: list[dict[str, Any]], crop: Any, augset: Any, cache_root: Path = sc.CACHE_ROOT,
                     frames_root: str = sc.FRAMES_ROOT) -> list[dict[str, dict[str, np.ndarray]]]:
    from . import probe

    out = []
    cfg1 = {"frames_root": frames_root, "action": "insert", "sampling_template": "uniform_n{n}_sb0.5_eb%g_jpg" % EB, "cameras": ["hand"]}
    for t in tasks:
        f: dict[str, dict[str, np.ndarray]] = {"base": sc.task_features(t, EB, crop, Path(cache_root), frames_root)}
        for e in EXTRA_EB:
            f[f"eb{e:g}"] = sc.task_features(t, e, crop, Path(cache_root), frames_root)
        for name, v in augset.variants.items():
            check_aug_cache(Path(cache_root), v)
            d = {}
            for s in t["instances"]:
                a = probe.segment_features(cfg1, v, {"segment_id": s["segment_id"], "part": t["name"]}, 1, Path(cache_root))
                if a is not None and np.isfinite(np.asarray(a, float)[0, 0]).all():
                    d[s["segment_id"]] = np.asarray(a, float)[0, 0]
            f[name] = d
        log.info("  %-14s 原圖 %d；0 秒 %d、0.5 秒 %d；小變化每種 %s", t["name"], len(f["base"]), len(f["eb0"]), len(f["eb0.5"]),
                 "／".join(str(len(f[a[0]])) for a in AUGS))
        out.append(f)
    return out


def run_bolt4(index_dir: str = "data/index", out: Path = OUT, cache_root: Path = sc.CACHE_ROOT, frames_root: str = sc.FRAMES_ROOT,
              step_index: Path = sc.STEP_INDEX, ref_path: Path = REF_P19, do_extract: bool = True, force: bool = False,
              features: Callable[..., list[dict[str, dict[str, np.ndarray]]]] | None = None,
              identity: Callable[..., dict[str, Any]] | None = None, repeats: int = pp.REPEATS) -> dict[str, Any]:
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
        ext = sc.extract(tasks, (EB,) + EXTRA_EB, index_dir=step_index, frames_root=frames_root)
        log.info("影格：新擷取 %d、已有 %d、缺格 %d；錯誤 %d", ext["n_done"], ext["n_skipped"], ext["n_missing_frames"], len(ext["errors"]))
        for e in ext["errors"][:10]:
            log.error("  %s", e)
    idc: dict[str, Any] = {"n": 0, "max_diff": None, "ok": True, "skipped": True}
    if features is None:
        crop = pp.make_encoders()["crop"]
        augset = AugEncoderSet()
        try:
            pp._check_crop_cache(Path(cache_root), crop.key)
            feats = collect_features(tasks, crop, augset, Path(cache_root), frames_root)
            idc = identity_check(tasks[0], feats[0]["base"], augset, frames_root)
            log.info("檢查（小變化程式用「不變化」重算 %d 個步驟）：最大差 %s → %s", idc["n"],
                     "–" if idc["max_diff"] is None else f"{idc['max_diff']:.5f}", "通過" if idc["ok"] else "沒過")
        finally:
            crop.close()
            augset.close()
    else:
        feats = features(tasks)
        if identity is not None:
            idc = identity(tasks, feats)
    if not idc["ok"]:
        raise Stop(f"小變化程式的檢查沒過（最大差 {idc['max_diff']}）：不計分")
    inst = sc.step_instances(index_dir, PART)
    is_last = last_flags(inst)
    results = [evaluate_task(t, f, is_last, repeats=repeats) for t, f in zip(tasks, feats)]
    ws = {c: which_step_for(c, inst, results) for c in CANDS}
    summary = summarize(results, ws)
    check = check_vs_p19(results, ref_path)
    res = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "part": PART, "eb": EB, "extra_eb": list(EXTRA_EB),
           "augs": [{"name": a[0], "tag": a[1], "dx": a[2], "dy": a[3], "scale": a[4], "angle": a[5]} for a in AUGS],
           "tasks": results, "which_step": {c: {k: v for k, v in ws[c].items() if k != "rows"} for c in CANDS},
           "summary": summary, "check_p19": check, "identity_check": idc,
           "extract": {k: v for k, v in (ext or {}).items() if k != "errors"} if ext else None,
           "extract_errors": (ext or {}).get("errors", [])[:20], "seconds": round(time.time() - t0, 1)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(res, out / "report.md")
    return res


# ---------------------------------------------------------------- 報告


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{x * 100:.1f}%"


def write_report(res: dict[str, Any], path: Path) -> None:
    s = res["summary"]
    L = ["# 第 22 包：bolt 4 多給訓練例子——多時間點影格、影像小變化", "",
         f"產生時間：{res['generated']}；分類器是第 14 包凍結的 F2S2，分組與種子和第 19 包測試相同（事先登記 `docs/package22_bolt4_aug.md`）。"
         "測試時一律只看原本那一張（結束後 1 秒、原始裁切）；多出來的例子只加在訓練資料。", "",
         "> bolt 4 從這一包起用來調整做法：這裡的分數只說明「對 bolt 4 有效」。第 19 包的測試結果不受影響。", "",
         "## 每題的兩類平均（5 次重複的平均；括號＝最低～最高）", "",
         "| 題目 | 成功／失敗 | " + " | ".join(f"{c} {CAND_NAME[c]}" for c in CANDS) + " |", "|---|---|" + "---|" * len(CANDS)]
    for t in res["tasks"]:
        head = f"| {t['part']} {sc.zh(t['step'])} | {t['n_success']}／{t['n_failure']} | "
        if t.get("skipped"):
            L.append(head + " | ".join("沒做" for _ in CANDS) + " |")
            continue
        L.append(head + " | ".join(f"{_pct(t['cands'][c]['bal_mean'])}（{t['cands'][c]['bal_min'] * 100:.0f}～{t['cands'][c]['bal_max'] * 100:.0f}）" for c in CANDS) + " |")
    L += ["", "## 失敗、成功各答對多少", "", "| 題目 | " + " | ".join(CANDS) + " |", "|---|" + "---|" * len(CANDS)]
    for t in res["tasks"]:
        if t.get("skipped"):
            continue
        L.append(f"| {sc.zh(t['step'])}：失敗答對 | " + " | ".join(_pct(t["cands"][c]["fail_recall"]) for c in CANDS) + " |")
        L.append(f"| {sc.zh(t['step'])}：成功答對 | " + " | ".join(_pct(t["cands"][c]["ok_recall"]) for c in CANDS) + " |")
    L += ["", "## 合起來", "", "| 做法 | 兩題平均 | 對準難題抓到 | 對準是最後一步：抓到 | 失敗在哪一步 |", "|---|---|---|---|---|"]
    for c in CANDS:
        L.append(f"| {c} {CAND_NAME[c]} | {_pct(s['avg'][c])} | {s['align_hard'][c]}/{s['align_n_hard']} | "
                 f"{s['align_last'][c]}/{s['align_n_last']} | {s['which_step'][c]}/{s['n_failed']} |")
    L += [f"- 對準難題＝對準失敗、而且後面還有別的步驟的那些；抓到＝5 次重複裡過半數判失敗。",
          f"- 失敗在哪一步：一律答最多的那一步 {s['always_most']}/{s['n_failed']}。", "",
          "## 選擇（規則事先寫好）", "",
          f"- 能取代 A0 的條件：兩題平均 ≥ A0（{_pct(s['avg']['A0'])}）＋ 2 點，而且對準難題抓到的不比 A0（{s['align_hard']['A0']} 筆）少。",
          "- 符合條件的：" + ("、".join(s["eligible"]) if s["eligible"] else "沒有"),
          (f"- **選 {s['pick']} {CAND_NAME[s['pick']]}**：之後 bolt 4 用這個做法（不再拿 bolt 4 重測）。" if s["improved"]
           else "- **保留 A0**：從同一批影片多取訓練例子，沒有讓 bolt 4 的步驟分類器變好。"), "",
          "## 檢查", ""]
    c = res["check_p19"]
    if c["status"] == "missing":
        L.append("- A0 vs 第 19 包：找不到第 19 包的 result.json，沒有比。")
    for r in c["rows"]:
        L.append(f"- A0 vs 第 19 包 {r['name']}：" + ("步驟清單不同，沒有比" if r["status"] == "not_comparable"
                                                    else f"{_pct(r['mine'])} vs {_pct(r['p19'])} → {'相同' if r['status'] == 'same' else '**不同**'}"))
    if c["status"] == "different":
        L.append("- **A0 和第 19 包不同：流程可能有錯，上面的結果先不要用。**")
    idc = res["identity_check"]
    if not idc.get("skipped"):
        L.append(f"- 小變化程式用「不變化」重算 {idc['n']} 個步驟：最大差 {idc['max_diff']:.5f}（< {IDENTITY_TOL} 才算通過）→ {'通過' if idc['ok'] else '沒過'}")
    miss = [(t["name"], c2, t["cands"][c2]["missing_extra"]) for t in res["tasks"] if not t.get("skipped") for c2 in CANDS if t["cands"][c2].get("missing_extra")]
    L += ["", "## 注意", "",
          "- 複本和原圖很像（同一步、同一支錄影），不是新的獨立例子；多給複本主要是讓分類器少記住特定畫面。",
          "- 對準難題只有 7 筆左右，差 1 筆可能只是運氣。"]
    if miss:
        L.append("- 缺少的複本（沒有影格）：" + "、".join(f"{n} {c2} {k} 張" for n, c2, k in miss))
    if res.get("extract"):
        e = res["extract"]
        L.append(f"- 影格：新擷取 {e['n_done']}、已有 {e['n_skipped']}、缺格 {e['n_missing_frames']}；擷取錯誤 {len(res.get('extract_errors') or [])} 筆")
    L += [f"- 總共 {res['seconds']:.0f} 秒。", ""]
    path.write_text("\n".join(L), encoding="utf-8")
