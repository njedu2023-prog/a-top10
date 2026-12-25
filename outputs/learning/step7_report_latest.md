# Step7 自学习报告（latest）

- 生成时间：2026-12-25 19:19:22
- RunMode：auto_daily
- Today：20261225
- LatestSnapshot：20261225
- LabelUpperBound：20261225

## 1) 最新命中

- trade_date：20261224
- verify_date：20261225
- hit/topn：3/10
- hit_rate：0.3
- top1：0/1，hit_rate=0.0
- top3：0/3，hit_rate=0.0
- top5：1/5，hit_rate=0.2
- top10：3/10，hit_rate=0.3
- note：src=feature_history_v3;ranking=published_file:pred_top10_20261224.csv

## 1.1) 近10日发布排名命中率（done-only）

| trade_date | verify_date | top1_hit_rate | top3_hit_rate | top5_hit_rate | top10_hit_rate |
| --- | --- | --- | --- | --- | --- |
| 20261211 | 20261214 | 1.0 | 0.3333 | 0.2 | 0.2 |
| 20261214 | 20261215 | 0.0 | 0.3333 | 0.4 | 0.2 |
| 20261215 | 20261216 | 0.0 | 0.0 | 0.0 | 0.0 |
| 20261216 | 20261217 | 0.0 | 0.6667 | 0.8 | 0.4 |
| 20261217 | 20261218 | 0.0 | 0.0 | 0.0 | 0.2 |
| 20261218 | 20261221 | 1.0 | 1.0 | 0.6 | 0.4 |
| 20261221 | 20261222 | 0.0 | 0.3333 | 0.2 | 0.2 |
| 20261222 | 20261223 | 1.0 | 0.3333 | 0.4 | 0.3 |
| 20261223 | 20261224 | 1.0 | 0.6667 | 0.6 | 0.4 |
| 20261224 | 20261225 | 0.0 | 0.0 | 0.2 | 0.3 |

## 1.2) 发布排名累计指标

| rank | trade_days | sample_count | hit_count | hit_rate |
| --- | --- | --- | --- | --- |
| Top1 | 222 | 222 | 110 | 0.4955 |
| Top3 | 222 | 666 | 290 | 0.4354 |
| Top5 | 222 | 1110 | 420 | 0.3784 |
| Top10 | 222 | 2220 | 707 | 0.3185 |

## 2) 批级闸门

- pass：True
- reason：partial_pass_bad_trade_dates_excluded
- trade_dates：224
- pass_dates：222
- fail_dates：2
- eligible_train_rows：14889

## 2.1) 样本拒绝分布

- total_rows：15005
- learnable_rows：14889
- rejected_rows：116

| reason | count |
| --- | --- |
| pending_next_snapshot | 116 |

## 3) 训练执行结果

- trained：True
- updated：True
- level：level3
- train_rows：14889
- pos/neg：2805/12084
- feature_coverage：1.0
- pass_trade_dates：222
- fail_trade_dates：2
- reason：ok_partial_pass_dates_model_updated

## 4) Warnings

- next_trade_snapshot_missing: trade_date=20260407, expected_verify_date=20260408
