# Step7 自学习报告（latest）

- 生成时间：2026-12-03 21:48:06
- RunMode：auto_daily
- Today：20261203
- LatestSnapshot：20261203
- LabelUpperBound：20261203

## 1) 最新命中

- trade_date：20261202
- verify_date：20261203
- hit/topn：3/10
- hit_rate：0.3
- top1：0/1，hit_rate=0.0
- top3：0/3，hit_rate=0.0
- top5：1/5，hit_rate=0.2
- top10：3/10，hit_rate=0.3
- note：src=feature_history_v3;ranking=published_file:pred_top10_20261202.csv

## 1.1) 近10日发布排名命中率（done-only）

| trade_date | verify_date | top1_hit_rate | top3_hit_rate | top5_hit_rate | top10_hit_rate |
| --- | --- | --- | --- | --- | --- |
| 20261119 | 20261120 | 0.0 | 0.0 | 0.0 | 0.1 |
| 20261120 | 20261123 | 1.0 | 1.0 | 0.8 | 0.8 |
| 20261123 | 20261124 | 0.0 | 0.3333 | 0.4 | 0.3 |
| 20261124 | 20261125 | 1.0 | 0.6667 | 0.6 | 0.5 |
| 20261125 | 20261126 | 1.0 | 0.6667 | 0.4 | 0.5 |
| 20261126 | 20261127 | 1.0 | 0.3333 | 0.4 | 0.5 |
| 20261127 | 20261130 | 1.0 | 0.3333 | 0.6 | 0.7 |
| 20261130 | 20261201 | 0.0 | 0.6667 | 0.8 | 0.5 |
| 20261201 | 20261202 | 1.0 | 0.3333 | 0.4 | 0.2 |
| 20261202 | 20261203 | 0.0 | 0.0 | 0.2 | 0.3 |

## 1.2) 发布排名累计指标

| rank | trade_days | sample_count | hit_count | hit_rate |
| --- | --- | --- | --- | --- |
| Top1 | 206 | 206 | 102 | 0.4951 |
| Top3 | 206 | 618 | 270 | 0.4369 |
| Top5 | 206 | 1030 | 392 | 0.3806 |
| Top10 | 206 | 2060 | 664 | 0.3223 |

## 2) 批级闸门

- pass：True
- reason：partial_pass_bad_trade_dates_excluded
- trade_dates：208
- pass_dates：206
- fail_dates：2
- eligible_train_rows：14085

## 2.1) 样本拒绝分布

- total_rows：14252
- learnable_rows：14085
- rejected_rows：167

| reason | count |
| --- | --- |
| pending_next_snapshot | 167 |

## 3) 训练执行结果

- trained：True
- updated：True
- level：level3
- train_rows：14085
- pos/neg：2646/11439
- feature_coverage：1.0
- pass_trade_dates：206
- fail_trade_dates：2
- reason：ok_partial_pass_dates_model_updated

## 4) Warnings

- next_trade_snapshot_missing: trade_date=20260407, expected_verify_date=20260408
