# 標註比較報告：bolt4_fail30

產生時間：2026-12-04T15:12:14+08:00

## 來源

| 代號 | 標註者 | 類型 | 已完成段數 |
|---|---|---|---|
| A | claude | AI（Claude） | 30 |
| B | dataset_lowlevel | 資料集低階技能（規則） | 30 |

說明：κ＝Cohen's kappa（扣除碰巧一致後的一致程度，1＝完全一致、0＝與碰巧相同）；失敗原因只比兩邊都判「失敗」的段（分母 n）；證據區間「命中」＝IoU ≥ 門檻，或起訖都在容許誤差內。
需要裁決的欄位依 configs/annotation.yaml 的 compare.blocking_fields；其他欄位的差異只列入統計。證據區間短於 evidence.min_length_sec（例如起點＝終點）的段一律列入裁決（evidence_length）。

## A vs B

共同段數 30（只有 A：0、只有 B：0）；與參考標籤有差異 6 段 {'failure_reason': 6}

| 項目 | n | 一致 | 一致率 | κ |
|---|---|---|---|---|
| 結果 | 30 | 30 | 100%（95% CI 100%–100%） | 1.00（95% CI 1.00–1.00） |
| 失敗原因 | 30 | 24 | 80%（95% CI 63%–93%） | 0.67（95% CI 0.47–0.88） |
| 最佳視角 | 0 | 0 | — | — |

證據區間（n=30）：平均 IoU 0.88（95% CI 0.83–0.94）、中位 0.99、命中 30/30（100%）、起點平均差 1.14 秒、終點平均差 0.31 秒

失敗原因對照（列＝A、欄＝B）

| | incomplete_insert | misalignment | wrong_contact |
|---|---|---|---|
| incomplete_insert | 15 | 0 | 0 |
| misalignment | 0 | 8 | 5 |
| slip_or_drop | 1 | 0 | 0 |
| wrong_contact | 0 | 0 | 1 |

## 爭議清單（A vs B，共 6 段，需要裁決）

| 段 | 資料集 | 爭議 | 結果 | 原因 | 視角 | 證據區間 / IoU |
|---|---|---|---|---|---|---|
| 2025-01-10-18-12-06__seg36 | failure | failure_reason | failure / failure | misalignment（對不準） / wrong_contact（接觸錯誤） | — / — | [6.0, 17.2] / [0.0, 17.175] IoU 0.6497 |
| 2025-01-10-18-31-44__seg25 | failure | failure_reason | failure / failure | misalignment（對不準） / wrong_contact（接觸錯誤） | — / — | [5.7, 20.3] / [0.0, 20.317] IoU 0.7186 |
| 2025-01-10-18-31-44__seg26 | failure | failure_reason | failure / failure | misalignment（對不準） / wrong_contact（接觸錯誤） | — / — | [4.1, 15.0] / [0.0, 14.518] IoU 0.6945 |
| 2025-01-11-11-12-32__seg8 | failure | failure_reason | failure / failure | misalignment（對不準） / wrong_contact（接觸錯誤） | — / — | [9.2, 18.9] / [0.0, 18.917] IoU 0.5128 |
| 2025-01-13-14-57-37__seg23 | failure | failure_reason | failure / failure | slip_or_drop（滑脫或掉落） / incomplete_insert（沒鎖上） | — / — | [12.5, 17.1] / [12.451, 16.867] IoU 0.9393 |
| 2025-01-13-18-16-38__seg32 | failure | failure_reason | failure / failure | misalignment（對不準） / wrong_contact（接觸錯誤） | — / — | [4.2, 12.4] / [0.0, 12.385] IoU 0.6601 |
