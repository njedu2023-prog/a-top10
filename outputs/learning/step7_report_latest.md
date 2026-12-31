# Step7 自学习报告（latest）

- 生成时间：2026-12-31 19:33:42
- RunMode：auto_daily
- Today：20261231
- LatestSnapshot：20261231
- LabelUpperBound：20261231

## 1) 最新命中

- trade_date：20261230
- verify_date：20261231
- hit/topn：2/10
- hit_rate：0.2
- top1：0/1，hit_rate=0.0
- top3：0/3，hit_rate=0.0
- top5：0/5，hit_rate=0.0
- top10：2/10，hit_rate=0.2
- note：src=feature_history_v3;ranking=published_file:pred_top10_20261230.csv

## 1.1) 近10日发布排名命中率（done-only）

| trade_date | verify_date | top1_hit_rate | top3_hit_rate | top5_hit_rate | top10_hit_rate |
| --- | --- | --- | --- | --- | --- |
| 20261217 | 20261218 | 0.0 | 0.0 | 0.0 | 0.2 |
| 20261218 | 20261221 | 1.0 | 1.0 | 0.6 | 0.4 |
| 20261221 | 20261222 | 0.0 | 0.3333 | 0.2 | 0.2 |
| 20261222 | 20261223 | 1.0 | 0.3333 | 0.4 | 0.3 |
| 20261223 | 20261224 | 1.0 | 0.6667 | 0.6 | 0.4 |
| 20261224 | 20261225 | 0.0 | 0.0 | 0.2 | 0.3 |
| 20261225 | 20261228 | 0.0 | 0.3333 | 0.2 | 0.3 |
| 20261228 | 20261229 | 0.0 | 0.0 | 0.0 | 0.3 |
| 20261229 | 20261230 | 0.0 | 0.0 | 0.0 | 0.1 |
| 20261230 | 20261231 | 0.0 | 0.0 | 0.0 | 0.2 |

## 1.2) 发布排名累计指标

| rank | trade_days | sample_count | hit_count | hit_rate |
| --- | --- | --- | --- | --- |
| Top1 | 226 | 226 | 110 | 0.4867 |
| Top3 | 226 | 678 | 291 | 0.4292 |
| Top5 | 226 | 1130 | 421 | 0.3726 |
| Top10 | 226 | 2260 | 716 | 0.3168 |

## 2) 批级闸门

- pass：True
- reason：partial_pass_bad_trade_dates_excluded
- trade_dates：228
- pass_dates：226
- fail_dates：2
- eligible_train_rows：15043

## 2.1) 样本拒绝分布

- total_rows：15197
- learnable_rows：15043
- rejected_rows：154

| reason | count |
| --- | --- |
| pending_next_snapshot | 154 |

## 3) 训练执行结果

- trained：True
- updated：True
- level：level3
- train_rows：15043
- pos/neg：2832/12211
- feature_coverage：1.0
- pass_trade_dates：226
- fail_trade_dates：2
- reason：ok_partial_pass_dates_model_updated

## 4) Warnings

- next_trade_snapshot_missing: trade_date=20260407, expected_verify_date=20260408
