# Step7 自学习报告（latest）

- 生成时间：2026-12-01 19:21:42
- RunMode：auto_daily
- Today：20261201
- LatestSnapshot：20261201
- LabelUpperBound：20261201

## 1) 最新命中

- trade_date：20261130
- verify_date：20261201
- hit/topn：5/10
- hit_rate：0.5
- top1：0/1，hit_rate=0.0
- top3：2/3，hit_rate=0.6667
- top5：4/5，hit_rate=0.8
- top10：5/10，hit_rate=0.5
- note：src=feature_history_v3;ranking=published_file:pred_top10_20261130.csv

## 1.1) 近10日发布排名命中率（done-only）

| trade_date | verify_date | top1_hit_rate | top3_hit_rate | top5_hit_rate | top10_hit_rate |
| --- | --- | --- | --- | --- | --- |
| 20261117 | 20261118 | 0.0 | 0.3333 | 0.4 | 0.4 |
| 20261118 | 20261119 | 1.0 | 0.3333 | 0.2 | 0.1 |
| 20261119 | 20261120 | 0.0 | 0.0 | 0.0 | 0.1 |
| 20261120 | 20261123 | 1.0 | 1.0 | 0.8 | 0.8 |
| 20261123 | 20261124 | 0.0 | 0.3333 | 0.4 | 0.3 |
| 20261124 | 20261125 | 1.0 | 0.6667 | 0.6 | 0.5 |
| 20261125 | 20261126 | 1.0 | 0.6667 | 0.4 | 0.5 |
| 20261126 | 20261127 | 1.0 | 0.3333 | 0.4 | 0.5 |
| 20261127 | 20261130 | 1.0 | 0.3333 | 0.6 | 0.7 |
| 20261130 | 20261201 | 0.0 | 0.6667 | 0.8 | 0.5 |

## 1.2) 发布排名累计指标

| rank | trade_days | sample_count | hit_count | hit_rate |
| --- | --- | --- | --- | --- |
| Top1 | 204 | 204 | 101 | 0.4951 |
| Top3 | 204 | 612 | 269 | 0.4395 |
| Top5 | 204 | 1020 | 389 | 0.3814 |
| Top10 | 204 | 2040 | 659 | 0.323 |

## 2) 批级闸门

- pass：True
- reason：partial_pass_bad_trade_dates_excluded
- trade_dates：206
- pass_dates：204
- fail_dates：2
- eligible_train_rows：13952

## 2.1) 样本拒绝分布

- total_rows：14105
- learnable_rows：13952
- rejected_rows：153

| reason | count |
| --- | --- |
| pending_next_snapshot | 153 |

## 3) 训练执行结果

- trained：True
- updated：True
- level：level3
- train_rows：13952
- pos/neg：2621/11331
- feature_coverage：1.0
- pass_trade_dates：204
- fail_trade_dates：2
- reason：ok_partial_pass_dates_model_updated

## 4) Warnings

- next_trade_snapshot_missing: trade_date=20260407, expected_verify_date=20260408
