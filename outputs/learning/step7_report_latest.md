# Step7 自学习报告（latest）

- 生成时间：2026-12-08 08:46:31
- RunMode：auto_daily
- Today：20261208
- LatestSnapshot：20261207
- LabelUpperBound：20261207

## 1) 最新命中

- trade_date：20261204
- verify_date：20261207
- hit/topn：5/10
- hit_rate：0.5
- top1：1/1，hit_rate=1.0
- top3：3/3，hit_rate=1.0
- top5：3/5，hit_rate=0.6
- top10：5/10，hit_rate=0.5
- note：src=feature_history_v3;ranking=published_file:pred_top10_20261204.csv

## 1.1) 近10日发布排名命中率（done-only）

| trade_date | verify_date | top1_hit_rate | top3_hit_rate | top5_hit_rate | top10_hit_rate |
| --- | --- | --- | --- | --- | --- |
| 20261123 | 20261124 | 0.0 | 0.3333 | 0.4 | 0.3 |
| 20261124 | 20261125 | 1.0 | 0.6667 | 0.6 | 0.5 |
| 20261125 | 20261126 | 1.0 | 0.6667 | 0.4 | 0.5 |
| 20261126 | 20261127 | 1.0 | 0.3333 | 0.4 | 0.5 |
| 20261127 | 20261130 | 1.0 | 0.3333 | 0.6 | 0.7 |
| 20261130 | 20261201 | 0.0 | 0.6667 | 0.8 | 0.5 |
| 20261201 | 20261202 | 1.0 | 0.3333 | 0.4 | 0.2 |
| 20261202 | 20261203 | 0.0 | 0.0 | 0.2 | 0.3 |
| 20261203 | 20261204 | 0.0 | 0.3333 | 0.2 | 0.1 |
| 20261204 | 20261207 | 1.0 | 1.0 | 0.6 | 0.5 |

## 1.2) 发布排名累计指标

| rank | trade_days | sample_count | hit_count | hit_rate |
| --- | --- | --- | --- | --- |
| Top1 | 208 | 208 | 103 | 0.4952 |
| Top3 | 208 | 624 | 274 | 0.4391 |
| Top5 | 208 | 1040 | 396 | 0.3808 |
| Top10 | 208 | 2080 | 670 | 0.3221 |

## 2) 批级闸门

- pass：True
- reason：partial_pass_bad_trade_dates_excluded
- trade_dates：210
- pass_dates：208
- fail_dates：2
- eligible_train_rows：14191

## 2.1) 样本拒绝分布

- total_rows：14331
- learnable_rows：14191
- rejected_rows：140

| reason | count |
| --- | --- |
| pending_next_snapshot | 140 |

## 3) 训练执行结果

- trained：True
- updated：True
- level：level3
- train_rows：14191
- pos/neg：2665/11526
- feature_coverage：1.0
- pass_trade_dates：208
- fail_trade_dates：2
- reason：ok_partial_pass_dates_model_updated

## 4) Warnings

- next_trade_snapshot_missing: trade_date=20260407, expected_verify_date=20260408
