"""第 24 包：bolt 4 失敗原因——類別設定、標註工具的 --part、Claude 對資料集參考的比較、裁決後合併標準答案（合成資料，不需要 GPU、h5）。"""

import json
from pathlib import Path

import pytest

from assembly_monitor import reason24 as r24
from assembly_monitor.agreement import compare_sources
from assembly_monitor.schema import normalize_record, write_jsonl

REASONS = ["misalignment", "incomplete_insert", "slip_or_drop", "board_lifted", "wrong_contact", "other", "unknown"]


@pytest.fixture(scope="module")
def cfg():
    return r24.load_cfg()


def _rec(cfg, sid, reason, annotator="claude", atype="ai", status="submitted", ev=(1.0, 3.0), **kw):
    rec, n = sid.split("__seg")
    r = {"segment_id": sid, "recording_id": rec, "segment_index": int(n), "part": "bolt 4", "dataset_result": "failure",
         "result": "failure", "failure_reason": reason, "evidence_start_sec": ev[0], "evidence_end_sec": ev[1],
         "best_camera": "hand" if atype != "reference" else None, "visible_evidence": f"{reason} 的畫面",
         "camera_visibility": {"hama1": "partial", "hama2": "partial", "hand": "clear"} if atype != "reference" else {},
         "visual_difficulty": "clear" if atype != "reference" else None,
         "annotator": annotator, "annotator_type": atype, "label_version": cfg.label_version, "reason_set": cfg.reason_set,
         "review_status": status, "created_at": "2026-12-04T00:00:00+00:00", "updated_at": "2026-12-04T00:00:00+00:00",
         "source": "test", "notes": "低階技能：Approach > Align ✗" if atype == "reference" else ""}
    r.update(kw)
    return normalize_record(r, cfg)


SIDS = [f"2025-01-13-10-51-29__seg{i}" for i in range(10, 16)]


def test_config_reasons_and_fixes(cfg):
    assert cfg.reason_set == "bolt4-v1" and cfg.label_version == "b4v1"
    assert list(cfg.reasons) == REASONS
    for k, v in cfg.reasons.items():
        assert v.get("zh") and v.get("definition") and v.get("fix"), k
    assert "螺柱" in cfg.reasons["misalignment"]["definition"] and "螺帽" in cfg.reasons["incomplete_insert"]["definition"]
    assert cfg.blocking_fields == ["result", "failure_reason"]
    assert cfg.raw["task"] == {"name": r24.TASK, "n_fail": 30, "n_ok": 0, "seed": 0}
    assert r24.fix_for(cfg, "misalignment").startswith("抬高") and r24.fix_for(cfg, None) == ""
    assert r24.zh(cfg, "slip_or_drop") == "滑脫或掉落" and r24.zh(cfg, None) == "—"


def test_compare_second_reference(cfg, tmp_path):
    A = [_rec(cfg, s, r) for s, r in zip(SIDS[:3], ["misalignment", "incomplete_insert", "wrong_contact"])]
    B = [_rec(cfg, s, r, annotator="dataset_lowlevel", atype="reference") for s, r in zip(SIDS[:3], ["misalignment", "misalignment", "wrong_contact"])]
    res = compare_sources({"A": A, "B": B}, cfg, tmp_path / "r1", "t")
    assert res["second"] is None and res["disputes"] == []                 # 預設：資料集參考不決定爭議（和以前一樣）
    res = compare_sources({"A": A, "B": B}, cfg, tmp_path / "r2", "t", second="B")
    assert res["second"] == "B" and [d["segment_id"] for d in res["disputes"]] == [SIDS[1]]
    with pytest.raises(ValueError):
        compare_sources({"A": A, "B": B}, cfg, tmp_path / "r3", "t", second="C")


def test_check_disputes_gold_and_adjudication(cfg, tmp_path):
    ann, tdir = tmp_path / "ann", tmp_path / "pages"
    ann.mkdir()
    tdir.mkdir()
    with pytest.raises(r24.Stop):
        r24.check(ann, tdir, cfg)
    claude = ["misalignment", "incomplete_insert", "slip_or_drop", "wrong_contact", "other", "incomplete_insert"]
    ref = ["misalignment", "misalignment", "incomplete_insert", "wrong_contact", "incomplete_insert", "incomplete_insert"]
    write_jsonl([_rec(cfg, s, r, notes=("螺帽卡在別的零件上" if r == "other" else "")) for s, r in zip(SIDS, claude)], ann / r24.CLAUDE, cfg)
    with pytest.raises(r24.Stop):
        r24.check(ann, tdir, cfg)
    write_jsonl([_rec(cfg, s, r, annotator="dataset_lowlevel", atype="reference") for s, r in zip(SIDS, ref)], ann / r24.REFERENCE, cfg)
    res = r24.check(ann, tdir, cfg)
    assert res["n_agree_reference"] == 3 and res["disputes"] == [SIDS[1], SIDS[2], SIDS[4]]
    assert res["needs_adjudication"] and res["n_gold_final"] == 3 and res["n_unresolved"] == 3
    assert (ann / "reports" / "needs_adjudication.flag").exists() and (tdir / "compare_data.js").exists()
    cmp = (tdir / "compare_data.js").read_text(encoding="utf-8")
    assert '"second": "B"' in cmp and SIDS[1] in cmp
    md = (ann / "reports" / "check_summary.md").read_text(encoding="utf-8")
    assert "要核對的段" in md and "還沒核對" in md and "不是兩份獨立標註" in md
    adj = [_rec(cfg, SIDS[1], "misalignment", annotator="me", atype="human", status="adjudicated"),   # 改成資料集的
           _rec(cfg, SIDS[2], "slip_or_drop", annotator="me", atype="human", status="adjudicated"),   # 同意 Claude
           _rec(cfg, SIDS[4], "board_lifted", annotator="me", atype="human", status="adjudicated")]   # 兩邊都不是
    write_jsonl(adj, ann / "adjudication__me.jsonl", cfg)
    res = r24.check(ann, tdir, cfg)
    assert not res["needs_adjudication"] and res["n_gold_final"] == 6 and res["n_unresolved"] == 0
    assert res["changed_by_user"] == [SIDS[1], SIDS[4]] and not (ann / "reports" / "needs_adjudication.flag").exists()
    gold = {json.loads(x)["segment_id"]: json.loads(x) for x in (ann / "gold.jsonl").read_text(encoding="utf-8").splitlines()}
    assert gold[SIDS[1]]["failure_reason"] == "misalignment" and gold[SIDS[0]]["review_status"] == "approved"
    assert res["gold_reasons"]["misalignment"] == 2 and res["gold_reasons"]["board_lifted"] == 1


def test_annotate_reference_with_part(tmp_path):
    """--part 讓第 4 包的標註工具改做 bolt 4（不改 field_mapping.yaml 的 target_part）。"""
    if not Path("data/index/segments.csv").exists():
        pytest.skip("沒有 data/index")
    from assembly_monitor.cli import annotate_main
    from assembly_monitor.schema import load_segment_infos

    segs = load_segment_infos("data/index", "insert", "bolt 4")
    fails = sorted(s for s, v in segs.items() if v.dataset_result == "failure")
    assert len(fails) == 30
    pages, ann = tmp_path / "pages", tmp_path / "ann"
    (pages / "t").mkdir(parents=True)
    (pages / "t" / "task.json").write_text(json.dumps({"segments": fails[:3]}), encoding="utf-8")
    rc = annotate_main(["reference", "--part", "bolt 4", "--annotation-config", str(r24.ACFG), "--task", "t",
                        "--pages-dir", str(pages), "--ann-dir", str(ann), "--index-dir", "data/index"])
    assert rc == 0
    recs = [json.loads(x) for x in (ann / "t" / r24.REFERENCE).read_text(encoding="utf-8").splitlines()]
    assert [r["segment_id"] for r in recs] == fails[:3] and all(r["part"] == "bolt 4" for r in recs)
    assert {r["failure_reason"] for r in recs} <= set(REASONS) and recs[0]["reason_set"] == "bolt4-v1"


# ---------------------------------------------------------------- 第二步：誰說得出原因


def test_experiment_matches_annotation_and_prompt(cfg):
    from assembly_monitor import vlm

    exp = vlm.load_experiment(r24.EXP)
    vlm.check_task_against_annotation(exp["task"], list(cfg.reasons), exp["cameras"])
    assert exp["frames"] == [8] and exp["sampling_template"].format(n=8) == "uniform_n8_sb0.5_eb1_jpg"
    assert exp["split_dir"] == r24.SPLIT.as_posix() and exp["include"] == ["dev"] and set(exp["models"]) == set(r24.MODELS)
    b = vlm.PromptBuilder.from_experiment(exp)
    text = b.instruction(-0.5, 20.0, 24)
    assert "FAILED" in text and '"fix"' in text and "misalignment:" in text and "black post" in text and "{" in text
    assert all(k in text for k in cfg.reasons)


def test_write_split_and_load(tmp_path):
    if not Path("data/index/segments.csv").exists():
        pytest.skip("沒有 data/index")
    from assembly_monitor.split import load_split, verify_split

    sp = r24.write_split(out=tmp_path / "s")
    assert sp["n"] == 30 and verify_split(tmp_path / "s") == []
    rows = load_split(tmp_path / "s", include=["dev"])
    assert len(rows) == 30 and {r["dataset_result"] for r in rows} == {"failure"}
    assert sorted(r["segment_id"] for r in rows) == r24.fail_ids()


def test_r1_answers_from_step_classifier(tmp_path):
    if not Path("data/index/segments.csv").exists():
        pytest.skip("沒有 data/index")
    from assembly_monitor import stepcls as sc

    inst = sc.step_instances("data/index", "bolt 4")
    tasks = []
    for step in ("Align", "Twist"):
        ss = [s for s in inst if s["step"] == step]
        tasks.append({"name": f"bolt 4 {step}", "step": step, "ids": [s["segment_id"] for s in ss], "judged": [0] * len(ss)})
    target = next(s for s in inst if s["step"] == "Align" and s["label"] == 1)
    tasks[0]["judged"][tasks[0]["ids"].index(target["segment_id"])] = 1
    p = tmp_path / "p19.json"
    p.write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    ans = r24.r1_answers("data/index", p)
    assert len(ans) == 30 and ans[target["parent"]] == "misalignment"
    assert sum(1 for v in ans.values() if v == "unknown") == 29
    with pytest.raises(r24.Stop):
        r24.r1_answers("data/index", tmp_path / "none.json")


def _run_dir(root, mk, rows):
    d = root / "p24" / mk / "f8"
    d.mkdir(parents=True)
    with (d / "predictions.jsonl").open("w", encoding="utf-8") as fp, (d / "raw.jsonl").open("w", encoding="utf-8") as fr:
        for sid, res, reason, fix in rows:
            fp.write(json.dumps({"segment_id": sid, "status": "ok" if res else "invalid", "result": res,
                                 "failure_reason": reason, "visible_evidence": "看到的"}) + "\n")
            fr.write(json.dumps({"segment_id": sid, "raw_text": json.dumps({"result": res, "failure_reason": reason, "fix": fix})}) + "\n")


def test_evaluate_scores_rules_and_report(cfg, tmp_path, monkeypatch):
    from assembly_monitor import vlm

    ann = tmp_path / "ann"
    ann.mkdir()
    gold = ["misalignment", "misalignment", "misalignment", "incomplete_insert", "incomplete_insert", "wrong_contact"]
    write_jsonl([_rec(cfg, s, g, status="approved") for s, g in zip(SIDS, gold)], ann / "gold.jsonl", cfg)
    ref = ["misalignment", "misalignment", "wrong_contact", "incomplete_insert", "incomplete_insert", "wrong_contact"]
    write_jsonl([_rec(cfg, s, r, annotator="dataset_lowlevel", atype="reference") for s, r in zip(SIDS, ref)], ann / r24.REFERENCE, cfg)
    r1 = dict(zip(SIDS, ["unknown", "misalignment", "incomplete_insert", "incomplete_insert", "unknown", "unknown"]))
    monkeypatch.setattr(r24, "r1_answers", lambda *a, **k: r1)
    monkeypatch.setattr(vlm, "load_experiment", lambda p: {"out_dir": str(tmp_path), "name": "p24"})
    _run_dir(tmp_path, "gpt61_sol", [(s, "failure", g, "抬高再對準") for s, g in zip(SIDS, gold)])               # 全對
    _run_dir(tmp_path, "qwen3vl_8b", [(SIDS[0], "success", None, None)] +
             [(s, "failure", "incomplete_insert", None) for s in SIDS[1:]])
    res = r24.evaluate(ann_dir=ann, out=tmp_path / "out", cfg=cfg)
    M = res["methods"]
    assert M["R0"]["main"]["n_right"] == 5 and M["R1"]["main"]["n_right"] == 2 and M["R2"]["main"]["n_right"] == 3
    assert res["r2_reason"] == "misalignment"
    assert M["gpt61_sol"]["main"]["n_right"] == 6 and M["qwen3vl_8b"]["main"]["n_right"] == 2
    assert M["qwen3vl_8b"]["main"]["n_no_answer"] == 1 and M["gpt61_sol"]["main"]["mis_tp"] == 3
    assert res["passed_rule1"] == ["gpt61_sol"] and res["passed_rule3"] == ["gpt61_sol"] and res["models_missing"] == []
    assert res["model_details"]["gpt61_sol"][SIDS[0]]["fix"] == "抬高再對準"
    rep = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    for key in ("說得出原因", "混淆表", "每段的答案", "修正建議", "不是兩份獨立標註", "抬高再對準"):
        assert key in rep
    json.loads((tmp_path / "out" / "result.json").read_text(encoding="utf-8"))
    import shutil
    shutil.rmtree(tmp_path / "p24" / "qwen3vl_8b")                                       # 沒跑的模型：報「沒有跑」
    res = r24.evaluate(ann_dir=ann, out=tmp_path / "out2", cfg=cfg)
    assert res["models_missing"] == ["qwen3vl_8b"] and "沒有跑" in (tmp_path / "out2" / "report.md").read_text(encoding="utf-8")
    write_jsonl([_rec(cfg, SIDS[0], "misalignment", status="disputed")], ann / "gold.jsonl", cfg)
    with pytest.raises(r24.Stop):
        r24.evaluate(ann_dir=ann, out=tmp_path / "out3", cfg=cfg)
