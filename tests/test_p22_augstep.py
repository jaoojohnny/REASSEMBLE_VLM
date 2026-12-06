"""第 22 包：bolt 4 多給訓練例子——裁切框與小變化、複本只進訓練資料、A0＝凍結流程、選擇規則、和第 19 包的檢查、整個流程（合成資料，不需要 GPU、h5）。"""

import csv
import json

import numpy as np
import pytest

pytest.importorskip("sklearn")

from assembly_monitor import augstep as ag
from assembly_monitor import perpart as pp
from assembly_monitor import stepcls as sc

SEG_COLS = ["recording_id", "segment_id", "action", "part", "success", "validation_status", "start_unix", "end_unix"]
SK_COLS = ["recording_id", "segment_id", "skill_id", "text", "start_unix", "end_unix", "success", "validation_status"]


# ---------------------------------------------------------------- 裁切框與小變化


def test_aug_box_identity_matches_frozen_crop():
    for w, h in ((640, 480), (1280, 720), (333, 251)):
        b = pp.CROP_BOX
        assert ag.aug_box(w, h, 0, 0, 1.0) == (int(b[0] * w), int(b[1] * h), int(b[2] * w), int(b[3] * h))
    x0, y0, x1, y1 = ag.aug_box(640, 480, 0.05, 0, 1.0)
    assert (x0, x1) == (int(0.25 * 640), int(0.85 * 640)) and (y0, y1) == (96, 384)
    x0, _, x1, _ = ag.aug_box(640, 480, 0, 0, 1.1)
    assert x1 - x0 > 0.6 * 640
    with pytest.raises(ValueError):
        ag.aug_box(640, 480, 0.3, 0, 1.0)
    for name, tag, dx, dy, s, a in ag.AUGS:                       # 8 種變化的框都在畫面內
        ag.aug_box(640, 480, dx, dy, s)
    assert len(ag.AUGS) == 8 and len({a[1] for a in ag.AUGS}) == 8


def test_transform_identity_and_variants():
    from PIL import Image

    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    im = Image.fromarray(arr)
    same = np.asarray(ag.transform(im))
    assert np.array_equal(same, arr[96:384, 128:512])             # 不變化＝原本的中間 60%
    moved = np.asarray(ag.transform(im, dx=0.05))
    assert moved.shape == same.shape and np.array_equal(moved, arr[96:384, 160:544])
    rot = np.asarray(ag.transform(im, angle=5.0))
    assert rot.shape == same.shape and not np.array_equal(rot, same)
    assert np.asarray(ag.transform(im, scale=1.1)).shape[1] > same.shape[1]


def test_variant_keys_and_cache_check(tmp_path):
    pytest.importorskip("assembly_monitor.probe")
    s = ag.AugEncoderSet()
    keys = {v.key for v in s.variants.values()}
    assert "facebook_dinov2_base_wristcrop_02_08_aug_sxm" in keys and len(keys) == 8
    assert s.base.key == "facebook_dinov2_base_wristcrop_02_08" and not s.loaded      # 還沒載入模型
    v = s.variants["左移"]
    ag.check_aug_cache(tmp_path, v)
    ag.check_aug_cache(tmp_path, v)
    p = tmp_path / v.key / "_encoder.json"
    p.write_text(p.read_text(encoding="utf-8").replace("-0.05", "-0.1"), encoding="utf-8")
    with pytest.raises(ValueError):
        ag.check_aug_cache(tmp_path, v)


# ---------------------------------------------------------------- 交叉驗證


def _data(n_rec=24, per=3, n_fail=14, sep=1.5, d=16, seed=0):
    rng = np.random.default_rng(seed)
    n = n_rec * per
    y = np.zeros(n, int)
    y[rng.choice(n, n_fail, replace=False)] = 1
    X = rng.normal(size=(n, d))
    X[y == 1, 0] += sep
    groups = [f"rec{i // per:02d}" for i in range(n)]
    return X, y, groups


def test_expand_skips_missing_rows():
    X = np.arange(12, dtype=float).reshape(4, 3)
    E = X + 100
    E[1] = np.nan
    y = np.array([0, 1, 0, 1])
    Xa, ya = ag.expand(np.array([0, 1, 3]), X, [E], y)
    assert Xa.shape == (5, 3) and ya.tolist() == [0, 1, 1, 0, 1]
    assert np.array_equal(Xa[3], E[0]) and np.array_equal(Xa[4], E[3])


def test_a0_equals_frozen_nested_cv():
    X, y, groups = _data()
    ref = pp.nested_cv(X, y, groups, "S2", repeats=2)
    r = ag.aug_nested_cv(X, [], y, groups, repeats=2)
    assert r["bals"] == [p["bal"] for p in ref["repeats"]] and r["fail_rate"] == ref["fail_rate"]


def test_copies_never_used_for_testing():
    """複本帶著答案（第 0 維＝10×答案），原圖沒有訊號：如果測試時用到複本，分數會接近 100%。"""
    rng = np.random.default_rng(1)
    X, y, groups = _data(sep=0.0, seed=1)
    E = X.copy()
    E[:, 0] = 10.0 * y + rng.normal(scale=0.1, size=len(y))
    r = ag.aug_nested_cv(X, [E], y, groups, repeats=2)
    assert r["bal_mean"] < 0.8


def test_copies_help_when_they_add_variety():
    """原圖的訊號在不同錄影出現在不同的維度；複本把訊號放到其他維度 → 分類器不再只靠一個維度。只檢查能跑、分數合理。"""
    X, y, groups = _data(seed=2)
    rng = np.random.default_rng(2)
    E = X + rng.normal(scale=0.3, size=X.shape)
    r = ag.aug_nested_cv(X, [E, E * 1.01], y, groups, repeats=1)
    assert 0.5 <= r["bal_mean"] <= 1.0 and len(r["fail_rate"]) == len(y)


def test_extras_for_names_and_missing():
    ids = ["a", "b"]
    feats = {"base": {"a": np.ones(3), "b": np.ones(3)}, "eb0": {"a": np.zeros(3)}, "eb0.5": {"a": np.zeros(3), "b": np.zeros(3)}}
    for a in ag.AUGS:
        feats[a[0]] = {"a": np.full(3, 2.0), "b": np.full(3, 2.0)}
    assert ag.extras_for("A0", feats, ids, 3) == []
    a1 = ag.extras_for("A1", feats, ids, 3)
    assert len(a1) == 2 and np.isnan(a1[0][1]).all() and np.isfinite(a1[1]).all()
    assert len(ag.extras_for("A2", feats, ids, 3)) == 8 and len(ag.extras_for("A3", feats, ids, 3)) == 10


# ---------------------------------------------------------------- 選擇規則與檢查


def _tr(step, bals, hard, n_hard=7):
    return {"name": f"bolt 4 {step}", "part": "bolt 4", "step": step, "n": 80, "n_failure": 15, "n_success": 65,
            "n_hard": n_hard, "n_last_fail": 8, "ids": [], "judged": [],
            "cands": {c: {"bal_mean": b, "hard_hit": h, "last_hit": 7, "judged": []} for c, b, h in zip(ag.CANDS, bals, hard)}}


def _ws(rights=(17, 17, 17, 17)):
    return {c: {"n_right": r, "n_failed": 30, "always_most": 16} for c, r in zip(ag.CANDS, rights)}


def test_summarize_rule():
    tw = _tr("Twist", (0.92, 0.92, 0.92, 0.92), (0, 0, 0, 0), n_hard=0)
    s = ag.summarize([_tr("Align", (0.73, 0.74, 0.78, 0.79), (2, 2, 3, 3)), tw], _ws())
    assert s["eligible"] == ["A2", "A3"] and s["pick"] == "A2" and s["improved"]          # A3 只高 0.5 點 → 選簡單的 A2
    s = ag.summarize([_tr("Align", (0.73, 0.73, 0.80, 0.80), (2, 2, 1, 2)), tw], _ws())
    assert s["eligible"] == ["A3"] and s["pick"] == "A3"                                   # A2 難題變少 → 不能選
    s = ag.summarize([_tr("Align", (0.73, 0.75, 0.75, 0.75), (2, 2, 2, 2)), tw], _ws())
    assert s["pick"] == "A0" and not s["improved"]                                        # 平均只高 1 點
    assert s["align_n_hard"] == 7 and s["which_step"]["A0"] == 17 and s["always_most"] == 16
    with pytest.raises(ag.Stop):
        ag.summarize([dict(_tr("Align", (0.5,) * 4, (0,) * 4), skipped="太少")], _ws())


def test_check_vs_p19(tmp_path):
    t = _tr("Align", (0.7313, 0.74, 0.75, 0.76), (2, 2, 2, 2))
    t["ids"] = ["a", "b"]
    t["cands"]["A0"]["judged"] = [1, 0]
    p = tmp_path / "p19.json"
    p.write_text(json.dumps({"tasks": [{"name": "bolt 4 Align", "ids": ["a", "b"], "bal_mean": 0.7313, "judged": [1, 0]}]}), encoding="utf-8")
    assert ag.check_vs_p19([t], p)["status"] == "same"
    p.write_text(json.dumps({"tasks": [{"name": "bolt 4 Align", "ids": ["a", "b"], "bal_mean": 0.7313, "judged": [0, 0]}]}), encoding="utf-8")
    assert ag.check_vs_p19([t], p)["status"] == "different"
    p.write_text(json.dumps({"tasks": [{"name": "bolt 4 Align", "ids": ["a"], "bal_mean": 0.7313, "judged": [1]}]}), encoding="utf-8")
    assert ag.check_vs_p19([t], p)["status"] == "not_comparable"
    assert ag.check_vs_p19([t], tmp_path / "none.json")["status"] == "missing"


# ---------------------------------------------------------------- 整個流程


def _index(tmp_path, n_ok=16, n_twist_bad=9, n_align_last=6, n_align_mid=4):
    """bolt 4：成功段 Approach > Align > Twist；旋轉失敗 …> Twist✗；對準失敗（最後一步）…> Align✗；對準失敗（後面還有）…> Align✗ > Twist✗。"""
    d = tmp_path / "index"
    d.mkdir()
    plans = ([[("Approach", 1), ("Align", 1), ("Twist", 1)]] * n_ok + [[("Approach", 1), ("Align", 1), ("Twist", 0)]] * n_twist_bad
             + [[("Approach", 1), ("Align", 0)]] * n_align_last + [[("Approach", 1), ("Align", 0), ("Twist", 0)]] * n_align_mid)
    segs, skills = [], []
    for i, steps in enumerate(plans):
        rec, sid, t0 = f"2025-01-{9 + i // 10:02d}-10-{(i // 2) % 60:02d}-00", 3 + i % 2, 1000.0 + 100 * i
        segs.append({"recording_id": rec, "segment_id": sid, "action": "insert", "part": "bolt 4", "success": str(all(g for _, g in steps)),
                     "validation_status": "ok", "start_unix": t0, "end_unix": t0 + 5 * len(steps)})
        for k, (name, good) in enumerate(steps):
            skills.append({"recording_id": rec, "segment_id": sid, "skill_id": k, "text": name, "start_unix": t0 + 5 * k,
                           "end_unix": t0 + 5 * k + 5, "success": str(bool(good)), "validation_status": "ok"})
    for name, rows, cols in (("segments.csv", segs, SEG_COLS), ("skills.csv", skills, SK_COLS)):
        with (d / name).open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, cols)
            w.writeheader()
            w.writerows(rows)
    return d


def _fake_features(tasks):
    out = []
    for t in tasks:
        rng = np.random.default_rng(len(t["name"]))
        base, f = {}, {}
        for s in t["instances"][1:]:                                    # 少一筆 → n_dropped
            v = rng.normal(size=12)
            v[0] += 2.0 * s["label"]
            base[s["segment_id"]] = v
        f["base"] = base
        f["eb0"] = {k: v + rng.normal(scale=0.2, size=12) for k, v in list(base.items())[:-2]}   # 缺 2 張
        f["eb0.5"] = {k: v + rng.normal(scale=0.2, size=12) for k, v in base.items()}
        for a in ag.AUGS:
            f[a[0]] = {k: v + rng.normal(scale=0.3, size=12) for k, v in base.items()}
        out.append(f)
    return out


def test_run_bolt4_end_to_end(tmp_path):
    idx = _index(tmp_path)
    out = tmp_path / "out"
    res = ag.run_bolt4(index_dir=str(idx), out=out, ref_path=tmp_path / "none.json", do_extract=False,
                       features=_fake_features, identity=lambda tasks, feats: {"n": 3, "max_diff": 0.001, "ok": True}, repeats=1)
    assert [t["name"] for t in res["tasks"]] == ["bolt 4 Align", "bolt 4 Twist"]
    al = res["tasks"][0]
    assert al["n_hard"] == 4 and al["n_last_fail"] == 6 and al["n_dropped"] == 1
    assert al["cands"]["A1"]["missing_extra"] == 2 and al["cands"]["A0"]["n_extra"] == 0
    assert al["cands"]["A3"]["n_extra"] == al["cands"]["A1"]["n_extra"] + al["cands"]["A2"]["n_extra"]
    s = res["summary"]
    assert s["n_failed"] == 19 and set(s["which_step"]) == set(ag.CANDS) and s["pick"] in ag.CANDS
    rep = (out / "report.md").read_text(encoding="utf-8")
    assert "對準難題" in rep and "A3" in rep and "失敗在哪一步" in rep and "第 19 包" in rep
    json.loads((out / "result.json").read_text(encoding="utf-8"))
    with pytest.raises(ag.Stop):                                         # 已經有結果 → 不重跑
        ag.run_bolt4(index_dir=str(idx), out=out, do_extract=False, features=_fake_features, repeats=1)
    with pytest.raises(ag.Stop):                                         # 檢查沒過 → 不計分
        ag.run_bolt4(index_dir=str(idx), out=tmp_path / "o2", do_extract=False, features=_fake_features,
                     identity=lambda tasks, feats: {"n": 3, "max_diff": 0.5, "ok": False}, repeats=1)
