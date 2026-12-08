# Step7 自学习报告（latest）

- 生成时间：2026-12-09 06:38:06
- RunMode：auto_daily
- Today：20261209
- LatestSnapshot：20261208
- LabelUpperBound：20261208

## 1) 最新命中

- trade_date：20261207
- verify_date：20261208
- hit/topn：4/10
- hit_rate：0.4
- top1：1/1，hit_rate=1.0
- top3：1/3，hit_rate=0.3333
- top5：2/5，hit_rate=0.4
- top10：4/10，hit_rate=0.4
- note：src=feature_history_v3;ranking=published_file:pred_top10_20261207.csv

## 1.1) 近10日发布排名命中率（done-only）

| trade_date | verify_date | top1_hit_rate | top3_hit_rate | top5_hit_rate | top10_hit_rate |
| --- | --- | --- | --- | --- | --- |
| 20261124 | 20261125 | 1.0 | 0.6667 | 0.6 | 0.5 |
| 20261125 | 20261126 | 1.0 | 0.6667 | 0.4 | 0.5 |
| 20261126 | 20261127 | 1.0 | 0.3333 | 0.4 | 0.5 |
| 20261127 | 20261130 | 1.0 | 0.3333 | 0.6 | 0.7 |
| 20261130 | 20261201 | 0.0 | 0.6667 | 0.8 | 0.5 |
| 20261201 | 20261202 | 1.0 | 0.3333 | 0.4 | 0.2 |
| 20261202 | 20261203 | 0.0 | 0.0 | 0.2 | 0.3 |
| 20261203 | 20261204 | 0.0 | 0.3333 | 0.2 | 0.1 |
| 20261204 | 20261207 | 1.0 | 1.0 | 0.6 | 0.5 |
| 20261207 | 20261208 | 1.0 | 0.3333 | 0.4 | 0.4 |

## 1.2) 发布排名累计指标

| rank | trade_days | sample_count | hit_count | hit_rate |
| --- | --- | --- | --- | --- |
| Top1 | 209 | 209 | 104 | 0.4976 |
| Top3 | 209 | 627 | 275 | 0.4386 |
| Top5 | 209 | 1045 | 398 | 0.3809 |
| Top10 | 209 | 2090 | 674 | 0.3225 |

## 2) 批级闸门

- pass：True
- reason：partial_pass_bad_trade_dates_excluded
- trade_dates：211
- pass_dates：209
- fail_dates：2
- eligible_train_rows：14238

## 2.1) 样本拒绝分布

- total_rows：14429
- learnable_rows：14238
- rejected_rows：191

| reason | count |
| --- | --- |
| pending_next_snapshot | 191 |

## 3) 训练执行结果

- trained：True
- updated：True
- level：level3
- train_rows：14238
- pos/neg：2678/11560
- feature_coverage：1.0
- pass_trade_dates：209
- fail_trade_dates：2
- reason：ok_partial_pass_dates_model_updated

## 4) Warnings

- next_trade_snapshot_missing: trade_date=20260407, expected_verify_date=20260408
