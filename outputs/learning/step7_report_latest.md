# Step7 自学习报告（latest）

- 生成时间：2026-12-16 13:12:37
- RunMode：auto_daily
- Today：20261216
- LatestSnapshot：20261215
- LabelUpperBound：20261215

## 1) 最新命中

- trade_date：20261214
- verify_date：20261215
- hit/topn：2/10
- hit_rate：0.2
- top1：0/1，hit_rate=0.0
- top3：1/3，hit_rate=0.3333
- top5：2/5，hit_rate=0.4
- top10：2/10，hit_rate=0.2
- note：src=feature_history_v3;ranking=published_file:pred_top10_20261214.csv

## 1.1) 近10日发布排名命中率（done-only）

| trade_date | verify_date | top1_hit_rate | top3_hit_rate | top5_hit_rate | top10_hit_rate |
| --- | --- | --- | --- | --- | --- |
| 20261201 | 20261202 | 1.0 | 0.3333 | 0.4 | 0.2 |
| 20261202 | 20261203 | 0.0 | 0.0 | 0.2 | 0.3 |
| 20261203 | 20261204 | 0.0 | 0.3333 | 0.2 | 0.1 |
| 20261204 | 20261207 | 1.0 | 1.0 | 0.6 | 0.5 |
| 20261207 | 20261208 | 1.0 | 0.3333 | 0.4 | 0.4 |
| 20261208 | 20261209 | 1.0 | 0.6667 | 0.6 | 0.3 |
| 20261209 | 20261210 | 1.0 | 0.3333 | 0.2 | 0.1 |
| 20261210 | 20261211 | 0.0 | 0.3333 | 0.2 | 0.3 |
| 20261211 | 20261214 | 1.0 | 0.3333 | 0.2 | 0.2 |
| 20261214 | 20261215 | 0.0 | 0.3333 | 0.4 | 0.2 |

## 1.2) 发布排名累计指标

| rank | trade_days | sample_count | hit_count | hit_rate |
| --- | --- | --- | --- | --- |
| Top1 | 214 | 214 | 107 | 0.5 |
| Top3 | 214 | 642 | 281 | 0.4377 |
| Top5 | 214 | 1070 | 406 | 0.3794 |
| Top10 | 214 | 2140 | 685 | 0.3201 |

## 2) 批级闸门

- pass：True
- reason：partial_pass_bad_trade_dates_excluded
- trade_dates：216
- pass_dates：214
- fail_dates：2
- eligible_train_rows：14542

## 2.1) 样本拒绝分布

- total_rows：14673
- learnable_rows：14542
- rejected_rows：131

| reason | count |
| --- | --- |
| pending_next_snapshot | 131 |

## 3) 训练执行结果

- trained：True
- updated：True
- level：level3
- train_rows：14542
- pos/neg：2743/11799
- feature_coverage：1.0
- pass_trade_dates：214
- fail_trade_dates：2
- reason：ok_partial_pass_dates_model_updated

## 4) Warnings

- next_trade_snapshot_missing: trade_date=20260407, expected_verify_date=20260408
