# Step7 自学习报告（latest）

- 生成时间：2026-12-24 19:30:29
- RunMode：auto_daily
- Today：20261224
- LatestSnapshot：20261224
- LabelUpperBound：20261224

## 1) 最新命中

- trade_date：20261223
- verify_date：20261224
- hit/topn：4/10
- hit_rate：0.4
- top1：1/1，hit_rate=1.0
- top3：2/3，hit_rate=0.6667
- top5：3/5，hit_rate=0.6
- top10：4/10，hit_rate=0.4
- note：src=feature_history_v3;ranking=published_file:pred_top10_20261223.csv

## 1.1) 近10日发布排名命中率（done-only）

| trade_date | verify_date | top1_hit_rate | top3_hit_rate | top5_hit_rate | top10_hit_rate |
| --- | --- | --- | --- | --- | --- |
| 20261210 | 20261211 | 0.0 | 0.3333 | 0.2 | 0.3 |
| 20261211 | 20261214 | 1.0 | 0.3333 | 0.2 | 0.2 |
| 20261214 | 20261215 | 0.0 | 0.3333 | 0.4 | 0.2 |
| 20261215 | 20261216 | 0.0 | 0.0 | 0.0 | 0.0 |
| 20261216 | 20261217 | 0.0 | 0.6667 | 0.8 | 0.4 |
| 20261217 | 20261218 | 0.0 | 0.0 | 0.0 | 0.2 |
| 20261218 | 20261221 | 1.0 | 1.0 | 0.6 | 0.4 |
| 20261221 | 20261222 | 0.0 | 0.3333 | 0.2 | 0.2 |
| 20261222 | 20261223 | 1.0 | 0.3333 | 0.4 | 0.3 |
| 20261223 | 20261224 | 1.0 | 0.6667 | 0.6 | 0.4 |

## 1.2) 发布排名累计指标

| rank | trade_days | sample_count | hit_count | hit_rate |
| --- | --- | --- | --- | --- |
| Top1 | 221 | 221 | 110 | 0.4977 |
| Top3 | 221 | 663 | 290 | 0.4374 |
| Top5 | 221 | 1105 | 419 | 0.3792 |
| Top10 | 221 | 2210 | 704 | 0.3186 |

## 2) 批级闸门

- pass：True
- reason：partial_pass_bad_trade_dates_excluded
- trade_dates：223
- pass_dates：221
- fail_dates：2
- eligible_train_rows：14831

## 2.1) 样本拒绝分布

- total_rows：14982
- learnable_rows：14831
- rejected_rows：151

| reason | count |
| --- | --- |
| pending_next_snapshot | 151 |

## 3) 训练执行结果

- trained：True
- updated：True
- level：level3
- train_rows：14831
- pos/neg：2798/12033
- feature_coverage：1.0
- pass_trade_dates：221
- fail_trade_dates：2
- reason：ok_partial_pass_dates_model_updated

## 4) Warnings

- next_trade_snapshot_missing: trade_date=20260407, expected_verify_date=20260408
