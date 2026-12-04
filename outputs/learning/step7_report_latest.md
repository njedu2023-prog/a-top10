# Step7 自学习报告（latest）

- 生成时间：2026-12-04 19:20:28
- RunMode：auto_daily
- Today：20261204
- LatestSnapshot：20261204
- LabelUpperBound：20261204

## 1) 最新命中

- trade_date：20261203
- verify_date：20261204
- hit/topn：1/10
- hit_rate：0.1
- top1：0/1，hit_rate=0.0
- top3：1/3，hit_rate=0.3333
- top5：1/5，hit_rate=0.2
- top10：1/10，hit_rate=0.1
- note：src=feature_history_v3;ranking=published_file:pred_top10_20261203.csv

## 1.1) 近10日发布排名命中率（done-only）

| trade_date | verify_date | top1_hit_rate | top3_hit_rate | top5_hit_rate | top10_hit_rate |
| --- | --- | --- | --- | --- | --- |
| 20261120 | 20261123 | 1.0 | 1.0 | 0.8 | 0.8 |
| 20261123 | 20261124 | 0.0 | 0.3333 | 0.4 | 0.3 |
| 20261124 | 20261125 | 1.0 | 0.6667 | 0.6 | 0.5 |
| 20261125 | 20261126 | 1.0 | 0.6667 | 0.4 | 0.5 |
| 20261126 | 20261127 | 1.0 | 0.3333 | 0.4 | 0.5 |
| 20261127 | 20261130 | 1.0 | 0.3333 | 0.6 | 0.7 |
| 20261130 | 20261201 | 0.0 | 0.6667 | 0.8 | 0.5 |
| 20261201 | 20261202 | 1.0 | 0.3333 | 0.4 | 0.2 |
| 20261202 | 20261203 | 0.0 | 0.0 | 0.2 | 0.3 |
| 20261203 | 20261204 | 0.0 | 0.3333 | 0.2 | 0.1 |

## 1.2) 发布排名累计指标

| rank | trade_days | sample_count | hit_count | hit_rate |
| --- | --- | --- | --- | --- |
| Top1 | 207 | 207 | 102 | 0.4928 |
| Top3 | 207 | 621 | 271 | 0.4364 |
| Top5 | 207 | 1035 | 393 | 0.3797 |
| Top10 | 207 | 2070 | 665 | 0.3213 |

## 2) 批级闸门

- pass：True
- reason：partial_pass_bad_trade_dates_excluded
- trade_dates：209
- pass_dates：207
- fail_dates：2
- eligible_train_rows：14159

## 2.1) 样本拒绝分布

- total_rows：14284
- learnable_rows：14159
- rejected_rows：125

| reason | count |
| --- | --- |
| pending_next_snapshot | 125 |

## 3) 训练执行结果

- trained：True
- updated：True
- level：level3
- train_rows：14159
- pos/neg：2655/11504
- feature_coverage：1.0
- pass_trade_dates：207
- fail_trade_dates：2
- reason：ok_partial_pass_dates_model_updated

## 4) Warnings

- next_trade_snapshot_missing: trade_date=20260407, expected_verify_date=20260408
