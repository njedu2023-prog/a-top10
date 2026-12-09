# Step7 自学习报告（latest）

- 生成时间：2026-12-09 19:19:06
- RunMode：auto_daily
- Today：20261209
- LatestSnapshot：20261209
- LabelUpperBound：20261209

## 1) 最新命中

- trade_date：20261208
- verify_date：20261209
- hit/topn：3/10
- hit_rate：0.3
- top1：1/1，hit_rate=1.0
- top3：2/3，hit_rate=0.6667
- top5：3/5，hit_rate=0.6
- top10：3/10，hit_rate=0.3
- note：src=feature_history_v3;ranking=published_file:pred_top10_20261208.csv

## 1.1) 近10日发布排名命中率（done-only）

| trade_date | verify_date | top1_hit_rate | top3_hit_rate | top5_hit_rate | top10_hit_rate |
| --- | --- | --- | --- | --- | --- |
| 20261125 | 20261126 | 1.0 | 0.6667 | 0.4 | 0.5 |
| 20261126 | 20261127 | 1.0 | 0.3333 | 0.4 | 0.5 |
| 20261127 | 20261130 | 1.0 | 0.3333 | 0.6 | 0.7 |
| 20261130 | 20261201 | 0.0 | 0.6667 | 0.8 | 0.5 |
| 20261201 | 20261202 | 1.0 | 0.3333 | 0.4 | 0.2 |
| 20261202 | 20261203 | 0.0 | 0.0 | 0.2 | 0.3 |
| 20261203 | 20261204 | 0.0 | 0.3333 | 0.2 | 0.1 |
| 20261204 | 20261207 | 1.0 | 1.0 | 0.6 | 0.5 |
| 20261207 | 20261208 | 1.0 | 0.3333 | 0.4 | 0.4 |
| 20261208 | 20261209 | 1.0 | 0.6667 | 0.6 | 0.3 |

## 1.2) 发布排名累计指标

| rank | trade_days | sample_count | hit_count | hit_rate |
| --- | --- | --- | --- | --- |
| Top1 | 210 | 210 | 105 | 0.5 |
| Top3 | 210 | 630 | 277 | 0.4397 |
| Top5 | 210 | 1050 | 401 | 0.3819 |
| Top10 | 210 | 2100 | 677 | 0.3224 |

## 2) 批级闸门

- pass：True
- reason：partial_pass_bad_trade_dates_excluded
- trade_dates：212
- pass_dates：210
- fail_dates：2
- eligible_train_rows：14336

## 2.1) 样本拒绝分布

- total_rows：14478
- learnable_rows：14336
- rejected_rows：142

| reason | count |
| --- | --- |
| pending_next_snapshot | 142 |

## 3) 训练执行结果

- trained：True
- updated：True
- level：level3
- train_rows：14336
- pos/neg：2693/11643
- feature_coverage：1.0
- pass_trade_dates：210
- fail_trade_dates：2
- reason：ok_partial_pass_dates_model_updated

## 4) Warnings

- next_trade_snapshot_missing: trade_date=20260407, expected_verify_date=20260408
