"""第 21 包：學習曲線——少給失敗例子的取法、100% 和凍結流程完全相同、判讀規則、和第 20 包的檢查、開發流程（合成資料，不需要 GPU、h5）。"""

import csv
import json

import numpy as np
import pytest

pytest.importorskip("sklearn")

from assembly_monitor import learncurve as lc
from assembly_monitor import perpart as pp
from assembly_monitor import stepcls as sc

SEG_COLS = ["recording_id", "segment_id", "action", "part", "success", "validation_status", "start_unix", "end_unix"]
SK_COLS = ["recording_id", "segment_id", "skill_id", "text", "start_unix", "end_unix", "success", "validation_status"]


# ---------------------------------------------------------------- 少給失敗例子


def test_n_keep():
    assert lc.n_keep(14, 1.0) == 14 and lc.n_keep(14, 0.5) == 7 and lc.n_keep(14, 0.25) == 4   # 3.5 → 4（0.5 進位）
    assert lc.n_keep(8, 0.25) == 2 and lc.n_keep(5, 0.25) == 2 and lc.n_keep(6, 0.75) == 5      # 1.25 → 至少 2；4.5 → 5
    assert lc.n_keep(1, 0.25) == 1 and lc.n_keep(0, 0.5) == 0                                   # 不會超過全部


def test_keep_index_nested_and_keeps_successes():
    ytr = np.array([0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1])
    fail = np.flatnonzero(ytr == 1)
    perm = np.random.default_rng(0).permutation(len(fail))
    sets = {f: set(lc.keep_index(ytr, f, perm).tolist()) for f in lc.FRACS}
    for f in lc.FRACS:
        k = lc.keep_index(ytr, f, perm)
        assert (np.diff(k) > 0).all()                                            # 遞增
        assert set(np.flatnonzero(ytr == 0)) <= set(k.tolist())                   # 成功全部留
        assert int(ytr[k].sum()) == lc.n_keep(len(fail), f)
    assert sets[0.25] <= sets[0.5] <= sets[0.75] <= sets[1.0]                     # 小的包含在大的裡面
    assert sets[1.0] == set(range(len(ytr)))
    with pytest.raises(ValueError):
        lc.keep_index(ytr, 0.5, perm[:-1])


def _data(n_rec=24, per=3, n_fail=14, sep=1.2, d=20, seed=0):
    rng = np.random.default_rng(seed)
    n = n_rec * per
    y = np.zeros(n, int)
    y[rng.choice(n, n_fail, replace=False)] = 1
    X = rng.normal(size=(n, d))
    X[y == 1, 0] += sep
    X[y == 1, 1] -= sep
    groups = [f"rec{i // per:02d}" for i in range(n)]
    return X, y, groups


def test_full_fraction_equals_frozen_nested_cv():
    X, y, groups = _data()
    ref = pp.nested_cv(X, y, groups, "S2", repeats=2)
    cv = lc.curve_cv(X, y, groups, fracs=(0.5, 1.0), repeats=2)
    assert cv[1.0]["bals"] == [p["bal"] for p in ref["repeats"]]
    assert cv[1.0]["fail_rate"] == ref["fail_rate"]
    assert cv[1.0]["bal_first5"] == pytest.approx(ref["bal_mean"])
    assert cv[0.5]["n_fail_train"] < cv[1.0]["n_fail_train"]
    assert cv[1.0]["n_fail_train"] == pytest.approx(14 * 4 / 5, abs=1.0)        # 外層訓練折約 4/5


def test_curve_cv_fractions_and_determinism():
    X, y, groups = _data(sep=2.0, seed=3)
    a = lc.curve_cv(X, y, groups, repeats=2)
    b = lc.curve_cv(X, y, groups, repeats=2)
    assert [a[f]["bals"] for f in lc.FRACS] == [b[f]["bals"] for f in lc.FRACS]      # 同樣的種子，同樣的結果
    n = [a[f]["n_fail_train"] for f in lc.FRACS]
    assert n == sorted(n) and n[0] >= lc.MIN_KEEP
    assert a[1.0]["bal_mean"] >= a[0.25]["bal_mean"]                                  # 訊號清楚時，例子多不會比較差
    assert all(0 <= v <= 1 for f in lc.FRACS for v in a[f]["fail_rate"])


# ---------------------------------------------------------------- 判讀


def test_verdict_rule():
    v = lambda a25, a50, a75, a100: lc.verdict({0.25: a25, 0.5: a50, 0.75: a75, 1.0: a100})
    assert v(0.55, 0.65, 0.70, 0.72) == "rising"         # +7 點，而且比 75% 高
    assert v(0.55, 0.65, 0.70, 0.70) == "unclear"        # +5 點，但 75% → 100% 沒有再上升
    assert v(0.55, 0.65, 0.68, 0.69) == "unclear"        # +4 點
    assert v(0.55, 0.70, 0.71, 0.715) == "flat"          # +1.5 點
    assert v(0.55, 0.72, 0.71, 0.70) == "flat"           # 往下
    assert v(0.55, 0.65, 0.66, 0.70) == "rising"         # 剛好 +5 點而且比 75% 高


def _tr(name, bals, nfail_total, nf=(2.0, 5.6, 8.4, 11.2), skipped=False):
    t = {"name": name, "part": name.split()[0], "step": name.split()[-1], "n": 60, "n_failure": nfail_total,
         "n_success": 60 - nfail_total, "main": nfail_total >= lc.MAIN_MIN_FAIL, "ids": [], "fracs": {}}
    if skipped:
        t["skipped"] = "太少"
        return t
    for f, b, n in zip(lc.FRACS, bals, nf):
        t["fracs"][str(f)] = {"bal_mean": b, "bal_min": b - 0.02, "bal_max": b + 0.02, "bal_first5": b,
                              "bals": [b - 0.01, b + 0.01] * 5, "n_fail_train": n, "fail_rate": []}
    t["paired"] = {str(f): {"diff_mean": bals[-1] - b, "n_higher": 10, "n_lower": 0, "n": 10}
                   for f, b in zip(lc.FRACS[:-1], bals[:-1])}
    return t


def test_summarize_main_and_reference():
    rs = [_tr("BNC Twist", (0.60, 0.70, 0.75, 0.78), 18), _tr("square Align", (0.62, 0.80, 0.85, 0.88), 14),
          _tr("D-SUB Align", (0.50, 0.50, 0.50, 0.50), 7), _tr("X Push", (0,) * 4, 7, skipped=True)]
    s = lc.summarize(rs)
    assert s["main"] == ["BNC Twist", "square Align"] and s["ref"] == ["D-SUB Align"]       # 失敗 7 筆只當參考
    assert s["avg"]["1.0"] == pytest.approx(0.83) and s["gain_100_50"] == pytest.approx(0.08)
    assert s["verdict"] == "rising" and s["task_verdict"]["D-SUB Align"] == "flat"
    assert s["slope_mean"] == pytest.approx(np.mean([0.08 / 5.6, 0.08 / 5.6]))
    assert s["paired_100_50"] == {"n_higher": 10, "n_lower": 0, "n": 10}
    with pytest.raises(lc.Stop):
        lc.summarize([_tr("D-SUB Align", (0.5,) * 4, 7)])


def test_check_against_p20(tmp_path):
    t = _tr("BNC Align", (0.5, 0.6, 0.62, 0.6338), 10)
    t["ids"] = ["a", "b"]
    p = tmp_path / "p20.json"
    p.write_text(json.dumps({"tasks": [{"name": "BNC Align", "ids": ["a", "b"], "cands": {"C0": {"bal_mean": 0.6338}}}]}),
                 encoding="utf-8")
    assert lc.check_against_p20([t], p)["status"] == "same"
    p.write_text(json.dumps({"tasks": [{"name": "BNC Align", "ids": ["a", "b"], "cands": {"C0": {"bal_mean": 0.65}}}]}),
                 encoding="utf-8")
    assert lc.check_against_p20([t], p)["status"] == "different"
    p.write_text(json.dumps({"tasks": [{"name": "BNC Align", "ids": ["a"], "cands": {"C0": {"bal_mean": 0.6338}}}]}),
                 encoding="utf-8")
    assert lc.check_against_p20([t], p)["status"] == "not_comparable"
    assert lc.check_against_p20([t], tmp_path / "none.json")["status"] == "missing"


# ---------------------------------------------------------------- 開發流程


def _index(tmp_path, part="BNC", n_ok=18, n_twist_bad=12, n_align_bad=10):
    """成功段：Approach > Align > Twist；旋轉失敗：Approach > Align > Twist✗；對準失敗：Approach > Align✗。每支錄影 2 段。"""
    d = tmp_path / "index"
    d.mkdir()
    plans = ([[("Approach", 1), ("Align", 1), ("Twist", 1)]] * n_ok + [[("Approach", 1), ("Align", 1), ("Twist", 0)]] * n_twist_bad
             + [[("Approach", 1), ("Align", 0)]] * n_align_bad)
    segs, skills = [], []
    for i, steps in enumerate(plans):
        rec, sid, t0 = f"2025-01-{9 + i // 10:02d}-10-{(i // 2) % 60:02d}-00", 3 + i % 2, 1000.0 + 100 * i
        segs.append({"recording_id": rec, "segment_id": sid, "action": "insert", "part": part,
                     "success": str(all(g for _, g in steps)), "validation_status": "ok", "start_unix": t0,
                     "end_unix": t0 + 5 * len(steps)})
        for k, (name, good) in enumerate(steps):
            skills.append({"recording_id": rec, "segment_id": sid, "skill_id": k, "text": name, "start_unix": t0 + 5 * k,
                           "end_unix": t0 + 5 * k + 5, "success": str(bool(good)), "validation_status": "ok"})
    for name, rows, cols in (("segments.csv", segs, SEG_COLS), ("skills.csv", skills, SK_COLS)):
        with (d / name).open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, cols)
            w.writeheader()
            w.writerows(rows)
    return d


def test_run_dev_end_to_end(tmp_path):
    idx = _index(tmp_path)

    def fake_features(task):
        rng = np.random.default_rng(len(task["name"]))
        out = {}
        for s in task["instances"][1:]:                       # 少一筆 → n_dropped
            v = rng.normal(size=16)
            v[0] += 2.5 * s["label"]
            out[s["segment_id"]] = v
        return out

    out = tmp_path / "out"
    res = lc.run_dev(index_dir=str(idx), out=out, parts=("BNC",), ref_path=tmp_path / "none.json", features=fake_features,
                     repeats=2)
    names = [t["name"] for t in res["tasks"]]
    assert names == ["BNC Align", "BNC Twist"] and all(t["n_dropped"] == 1 for t in res["tasks"])
    s = res["summary"]
    assert set(s["main"]) | set(s["ref"]) == set(names) and s["verdict"] in lc.VERDICT_ZH
    assert res["check_p20"]["status"] == "missing" and res["repeats"] == 2
    rep = (out / "report.md").read_text(encoding="utf-8")
    assert "BNC 對準" in rep and "留 25%" in rep and "判讀" in rep and VERDICT_IN(rep)
    json.loads((out / "result.json").read_text(encoding="utf-8"))
    for bad in ("bolt 4", pp.RESERVED[0], "USB"):
        with pytest.raises(ValueError):
            lc.run_dev(index_dir=str(idx), parts=(bad,), features=fake_features, repeats=1)


def VERDICT_IN(rep):
    return any(f"結果：{v}" in rep for v in lc.VERDICT_ZH.values())


def test_step_index_untouched_and_constants():
    assert lc.EB == 1.0 and lc.FRACS[-1] == 1.0 and lc.REPEATS >= 5
    assert lc.MAIN_MIN_FAIL == 10 and lc.RISE == 0.05 and lc.FLAT == 0.02
    assert sc.TEST_PART == "bolt 4" and lc.OUT_DEV.name == "p21_learncurve_dev"
