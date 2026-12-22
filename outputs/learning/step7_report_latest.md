# Step7 自学习报告（latest）

- 生成时间：2026-12-22 19:17:14
- RunMode：auto_daily
- Today：20261222
- LatestSnapshot：20261222
- LabelUpperBound：20261222

## 1) 最新命中

- trade_date：20261221
- verify_date：20261222
- hit/topn：2/10
- hit_rate：0.2
- top1：0/1，hit_rate=0.0
- top3：1/3，hit_rate=0.3333
- top5：1/5，hit_rate=0.2
- top10：2/10，hit_rate=0.2
- note：src=feature_history_v3;ranking=published_file:pred_top10_20261221.csv

## 1.1) 近10日发布排名命中率（done-only）

| trade_date | verify_date | top1_hit_rate | top3_hit_rate | top5_hit_rate | top10_hit_rate |
| --- | --- | --- | --- | --- | --- |
| 20261208 | 20261209 | 1.0 | 0.6667 | 0.6 | 0.3 |
| 20261209 | 20261210 | 1.0 | 0.3333 | 0.2 | 0.1 |
| 20261210 | 20261211 | 0.0 | 0.3333 | 0.2 | 0.3 |
| 20261211 | 20261214 | 1.0 | 0.3333 | 0.2 | 0.2 |
| 20261214 | 20261215 | 0.0 | 0.3333 | 0.4 | 0.2 |
| 20261215 | 20261216 | 0.0 | 0.0 | 0.0 | 0.0 |
| 20261216 | 20261217 | 0.0 | 0.6667 | 0.8 | 0.4 |
| 20261217 | 20261218 | 0.0 | 0.0 | 0.0 | 0.2 |
| 20261218 | 20261221 | 1.0 | 1.0 | 0.6 | 0.4 |
| 20261221 | 20261222 | 0.0 | 0.3333 | 0.2 | 0.2 |

## 1.2) 发布排名累计指标

| rank | trade_days | sample_count | hit_count | hit_rate |
| --- | --- | --- | --- | --- |
| Top1 | 219 | 219 | 108 | 0.4932 |
| Top3 | 219 | 657 | 287 | 0.4368 |
| Top5 | 219 | 1095 | 414 | 0.3781 |
| Top10 | 219 | 2190 | 697 | 0.3183 |

## 2) 批级闸门

- pass：True
- reason：partial_pass_bad_trade_dates_excluded
- trade_dates：221
- pass_dates：219
- fail_dates：2
- eligible_train_rows：14771

## 2.1) 样本拒绝分布

- total_rows：14894
- learnable_rows：14771
- rejected_rows：123

| reason | count |
| --- | --- |
| pending_next_snapshot | 123 |

## 3) 训练执行结果

- trained：True
- updated：True
- level：level3
- train_rows：14771
- pos/neg：2785/11986
- feature_coverage：1.0
- pass_trade_dates：219
- fail_trade_dates：2
- reason：ok_partial_pass_dates_model_updated

## 4) Warnings

- next_trade_snapshot_missing: trade_date=20260407, expected_verify_date=20260408
