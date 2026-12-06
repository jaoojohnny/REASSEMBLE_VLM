"""第 23 包：bolt 4 換時間點——擷取位置、特徵拆位置、同一批步驟、E1＝凍結流程、只看長度、選擇規則、和第 19 包的檢查、整個流程（合成資料，不需要 GPU、h5）。"""

import csv
import json

import numpy as np
import pytest

pytest.importorskip("sklearn")

from assembly_monitor import perpart as pp
from assembly_monitor import stepcls as sc
from assembly_monitor import timestep as ts

SEG_COLS = ["recording_id", "segment_id", "action", "part", "success", "validation_status", "start_unix", "end_unix"]
SK_COLS = ["recording_id", "segment_id", "skill_id", "text", "start_unix", "end_unix", "success", "validation_status"]


# ---------------------------------------------------------------- 擷取位置與特徵


def test_sampling_key_and_positions_inside_step():
    from assembly_monitor.extract import Sampling, target_times

    s = Sampling(n_frames=ts.N_POS, start_buffer=ts.SB_POS, end_buffer=ts.EB_POS)
    assert s.key() == ts.POS_TEMPLATE.format(n=ts.N_POS) == "uniform_n5_sb0_eb0_jpg"
    t = target_times(100.0, 104.0, s)                      # 4 秒的步驟 → 開始、25%、50%、75%、結束
    assert t == [100.0, 101.0, 102.0, 103.0, 104.0]
    assert [ts.FRAC[p] for p in ts.POS] == [0, 0.25, 0.5, 0.75, 1.0]
    assert ts.NEAR_END == tuple(reversed(ts.POS))
    assert Sampling(n_frames=1, start_buffer=0.5, end_buffer=ts.EB).key() == sc.sampling_key(ts.EB)   # E1＝第 19 包


def test_split_positions_skips_missing():
    a = np.arange(5 * 1 * 3, dtype=float).reshape(5, 1, 3)
    a[2] = np.nan
    d = ts.split_positions(a)
    assert list(d) == ["P0", "P25", "P75", "P100"] and np.array_equal(d["P100"], a[4, 0])
    assert ts.split_positions(None) == {}


def test_collect_features_from_cache(tmp_path):
    """快取已有：E1 讀第 19 包的資料夾、5 個位置讀 uniform_n5_sb0_eb0；缺的位置不放。"""
    pytest.importorskip("assembly_monitor.probe")

    class Enc:
        key = "enc"

        def encode(self, paths):
            raise AssertionError("不應該重算")

    task = {"name": "bolt 4 Align", "instances": [{"segment_id": "r__seg301"}, {"segment_id": "r__seg302"}]}
    e1 = tmp_path / "enc" / sc.sampling_key(ts.EB)
    p5 = tmp_path / "enc" / ts.POS_TEMPLATE.format(n=5)
    e1.mkdir(parents=True)
    p5.mkdir(parents=True)
    for i, sid in enumerate(("r__seg301", "r__seg302")):
        np.save(e1 / f"{sid}.npy", np.full((1, 1, 4), float(i), np.float32))
        a = np.tile(np.arange(5, dtype=np.float32)[:, None, None], (1, 1, 4)) + 10 * i
        if i == 1:
            a[3] = np.nan
        np.save(p5 / f"{sid}.npy", a)
    f = ts.collect_features([task], Enc(), tmp_path, str(tmp_path / "frames"))[0]
    assert set(f) == {"E1", *ts.POS} and len(f["E1"]) == 2
    assert np.allclose(f["P50"]["r__seg302"], 12.0) and "r__seg302" not in f["P75"] and len(f["P75"]) == 1


# ---------------------------------------------------------------- 評分


def _task(n_rec=24, per=3, n_fail=14, seed=0):
    rng = np.random.default_rng(seed)
    n = n_rec * per
    y = np.zeros(n, int)
    y[rng.choice(n, n_fail, replace=False)] = 1
    inst = []
    for i in range(n):
        dur = 2.0 + 2.0 * y[i] + rng.normal(scale=0.3)       # 失敗的比較長
        inst.append({"segment_id": f"rec{i // per:02d}__seg{300 + i}", "recording_id": f"rec{i // per:02d}", "label": int(y[i]),
                     "start_unix": 100.0 * i, "end_unix": 100.0 * i + dur, "order": 1, "parent": f"rec{i // per:02d}__seg{i}"})
    return {"name": "bolt 4 Align", "part": "bolt 4", "step": "Align", "instances": inst}, y, rng


def _feats(task, y, rng, sep=(0.0, 0.5, 1.0, 1.5, 2.0), d=12):
    f = {}
    for name, s in zip(("E1",) + ts.POS, (1.0,) + tuple(sep)):
        f[name] = {}
        for st, lab in zip(task["instances"], y):
            v = rng.normal(size=d)
            v[0] += s * lab
            f[name][st["segment_id"]] = v
    return f


def test_e1_equals_frozen_nested_cv_and_duration_feature():
    task, y, rng = _task()
    f = _feats(task, y, rng)
    is_last = {s["segment_id"]: True for s in task["instances"]}
    r = ts.evaluate_task(task, f, is_last, repeats=2)
    ids = r["ids"]
    X = np.vstack([f["E1"][i] for i in ids])
    ref = pp.nested_cv(X, np.array(r["labels"]), [i.split("__")[0] for i in ids], "S2", repeats=2)
    assert r["cands"]["E1"]["bals"] == [p["bal"] for p in ref["repeats"]] and r["cands"]["E1"]["fail_rate"] == ref["fail_rate"]
    dur = np.array([[s["end_unix"] - s["start_unix"]] for s in task["instances"]])
    ref_d = pp.nested_cv(dur, y, [s["recording_id"] for s in task["instances"]], "S2", repeats=2)
    assert r["cands"]["D"]["bals"] == [p["bal"] for p in ref_d["repeats"]]
    assert r["cands"]["D"]["bal_mean"] > 0.8                     # 合成資料：長度就分得出來
    assert r["n_dropped"] == 0 and "E1_full" not in r and r["n_last_fail"] == 14 and r["n_hard"] == 0
    assert r["before_end_median"]["P100"] == 0.0 and r["before_end_median"]["P0"] == pytest.approx(r["duration"]["median"])


def test_same_steps_for_all_and_e1_full_for_check():
    task, y, rng = _task(seed=3)
    f = _feats(task, y, rng)
    drop = [task["instances"][0]["segment_id"], task["instances"][5]["segment_id"]]
    del f["P50"][drop[0]]
    del f["P0"][drop[1]]
    is_last = {s["segment_id"]: True for s in task["instances"]}
    r = ts.evaluate_task(task, f, is_last, repeats=1)
    assert r["n"] == len(y) - 2 and r["n_dropped_positions"] == 2 and not set(drop) & set(r["ids"])
    assert all(len(c["judged"]) == r["n"] for c in r["cands"].values())
    assert len(r["E1_full"]["ids"]) == len(y) and len(r["E1_full"]["judged"]) == len(y)


def test_skipped_when_too_few():
    task, y, rng = _task(n_fail=5)
    f = _feats(task, y, rng)
    r = ts.evaluate_task(task, f, {}, repeats=1)
    assert r["skipped"] and r["cands"] == {}


# ---------------------------------------------------------------- 選擇規則與檢查


def _tr(step, al, hard=None, n_hard=7):
    hard = hard or {}
    return {"name": f"bolt 4 {step}", "part": "bolt 4", "step": step, "n": 80, "n_failure": 15, "n_success": 65,
            "n_hard": n_hard, "n_last_fail": 8, "ids": [],
            "cands": {c: {"bal_mean": al[c], "hard_hit": hard.get(c, 2), "last_hit": 7, "judged": []} for c in ts.CANDS}}


def _ws():
    return {c: {"n_right": 17, "n_failed": 30, "always_most": 16} for c in ts.CANDS}


def _vals(**kw):
    base = {"P0": 0.60, "P25": 0.65, "P50": 0.70, "P75": 0.72, "P100": 0.73, "E1": 0.73, "D": 0.65}
    base.update(kw)
    return base


def test_rule1_main():
    tw = _tr("Twist", _vals(P0=0.70, P25=0.75, P50=0.85, P75=0.90, P100=0.92, E1=0.92, D=0.55), n_hard=0)
    s = ts.summarize([_tr("Align", _vals()), tw], _ws())
    assert s["pick"] == "E1" and not s["improved"] and s["eligible"] == []
    al = _tr("Align", _vals(P75=0.80, P100=0.79), hard={"P75": 3, "P100": 2})
    tw2 = _tr("Twist", _vals(P0=0.7, P25=0.75, P50=0.85, P75=0.92, P100=0.92, E1=0.92, D=0.55), n_hard=0)
    s = ts.summarize([al, tw2], _ws())
    assert s["eligible"] == ["P100", "P75"] and s["pick"] == "P100"      # 差 2 點以內選靠近結束的
    al = _tr("Align", _vals(P75=0.85, P100=0.79), hard={"P75": 3, "P100": 2})
    s = ts.summarize([al, tw2], _ws())
    assert s["pick"] == "P75"                                             # P75 高 3 點 → 不選 P100
    al = _tr("Align", _vals(P75=0.85, P100=0.79), hard={"P75": 1, "P100": 1})
    s = ts.summarize([al, tw2], _ws())
    assert s["pick"] == "E1" and s["eligible"] == []                      # 難題變少 → 不能選
    with pytest.raises(ts.Stop):
        ts.summarize([dict(_tr("Align", _vals()), skipped="太少")], _ws())


def test_rule2_align_and_rule3_duration():
    tw = _tr("Twist", _vals(), n_hard=0)
    s = ts.summarize([_tr("Align", _vals(P75=0.77, P100=0.77), hard={"P75": 2, "P100": 2}), tw], _ws())
    r2 = s["rule2"]
    assert r2["best"] == "P100" and r2["gain"] == pytest.approx(0.04) and r2["improved"]   # 同分選靠近結束的
    s = ts.summarize([_tr("Align", _vals(P75=0.75)), tw], _ws())
    assert s["rule2"]["best"] == "P75" and not s["rule2"]["improved"]                      # 只高 2 點
    s = ts.summarize([_tr("Align", _vals(P75=0.80), hard={"P75": 1}), tw], _ws())
    assert not s["rule2"]["improved"]                                                      # 難題變少
    s = ts.summarize([_tr("Align", _vals(P100=0.74, D=0.70)), tw], _ws())
    assert [r["cand"] for r in s["rule3"]] == ["E1", "P100"] and s["images_limited"]       # E1 只比長度高 3 點
    s = ts.summarize([_tr("Align", _vals(D=0.60)), tw], _ws())
    assert all(r["beats"] for r in s["rule3"]) and not s["images_limited"]


def test_check_vs_p19(tmp_path):
    t = _tr("Align", _vals(E1=0.7313))
    t["ids"] = ["a", "b"]
    t["cands"]["E1"]["judged"] = [1, 0]
    p = tmp_path / "p19.json"
    p.write_text(json.dumps({"tasks": [{"name": "bolt 4 Align", "ids": ["a", "b"], "bal_mean": 0.7313, "judged": [1, 0]}]}), encoding="utf-8")
    assert ts.check_vs_p19([t], p)["status"] == "same"
    p.write_text(json.dumps({"tasks": [{"name": "bolt 4 Align", "ids": ["a", "b"], "bal_mean": 0.7313, "judged": [0, 0]}]}), encoding="utf-8")
    assert ts.check_vs_p19([t], p)["status"] == "different"
    t2 = dict(t, E1_full={"ids": ["a", "b", "c"], "bal_mean": 0.7313, "judged": [1, 0, 0]})   # 有完整清單就用它比
    p.write_text(json.dumps({"tasks": [{"name": "bolt 4 Align", "ids": ["a", "b", "c"], "bal_mean": 0.7313, "judged": [1, 0, 0]}]}), encoding="utf-8")
    assert ts.check_vs_p19([t2], p)["status"] == "same" and ts.check_vs_p19([t], p)["status"] == "not_comparable"
    assert ts.check_vs_p19([t], tmp_path / "none.json")["status"] == "missing"


# ---------------------------------------------------------------- 整個流程


def _index(tmp_path, n_ok=16, n_twist_bad=9, n_align_last=6, n_align_mid=4):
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
                           "end_unix": t0 + 5 * k + 3 + 2 * (1 - good), "success": str(bool(good)), "validation_status": "ok"})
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
        f = {"E1": {}}
        for s in t["instances"][1:]:                                    # 第一筆沒有 E1 → n_dropped
            v = rng.normal(size=12)
            v[0] += 2.0 * s["label"]
            f["E1"][s["segment_id"]] = v
        for k, p in enumerate(ts.POS):
            f[p] = {sid: v + rng.normal(scale=0.3 + 0.2 * k, size=12) for sid, v in f["E1"].items()}
        del f["P25"][t["instances"][2]["segment_id"]]                   # 缺一個位置 → 大家都不算這一步
        out.append(f)
    return out


def test_run_bolt4_end_to_end(tmp_path):
    idx = _index(tmp_path)
    out = tmp_path / "out"
    res = ts.run_bolt4(index_dir=str(idx), out=out, ref_path=tmp_path / "none.json", do_extract=False,
                       features=_fake_features, repeats=1)
    assert [t["name"] for t in res["tasks"]] == ["bolt 4 Align", "bolt 4 Twist"]
    al = res["tasks"][0]
    assert al["n_dropped"] == 2 and al["n_dropped_positions"] == 1 and al["n_full"] == al["n"] + 1 and "E1_full" in al
    assert set(al["cands"]) == set(ts.CANDS) and al["duration"]["median_failure"] > al["duration"]["median_success"]
    s = res["summary"]
    assert s["n_failed"] == 19 and set(s["which_step"]) == set(ts.CANDS) and s["pick"] in ts.CANDS
    assert s["rule2"]["best"] in ts.POS and len(s["rule3"]) >= 1
    rep = (out / "report.md").read_text(encoding="utf-8")
    for key in ("對準難題", "P75", "只看步驟長度", "失敗在哪一步", "第 19 包", "結束前幾秒"):
        assert key in rep
    json.loads((out / "result.json").read_text(encoding="utf-8"))
    with pytest.raises(ts.Stop):                                         # 已經有結果 → 不重跑
        ts.run_bolt4(index_dir=str(idx), out=out, do_extract=False, features=_fake_features, repeats=1)
