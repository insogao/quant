# 第3阶段：新式双低（债底与股性）

## 1. 结论

**主要偏差与数据缺口：违约/退出与三板回收、实际票息、历史ST/财务/股本仍缺；来源 PUREBONDOR/债底与A余额的历史公开时点未认证；正股开盘由分钟汇总得到，复权/首笔时戳未核实；成交额常用容量下界，分钟VWAP集中于2026年近期存续券。以下是不含票息的本地价格路径条件模拟，不能当作实盘或独立样本外认证。** 两种新双低共16个主配置，跨段净增量门槛通过0个。排名和Top50月度年化13.26%、MDD-15.06%；直接和为13.04%/-16.34%。排名和月50的S2 MDD=-5.92%，优于传统-8.90%；但S3 MDD=-11.52%，较传统-9.45%更深，债底保护未跨状态成立。低纯债溢价不能自动解释为信用安全，低价违约券也会出现很低甚至负的该溢价；C半仓仍应单独评估。 未获得替代传统双低的跨状态可投资增量证据。

### 收益汇总

| 策略                    | ALL年化   | S1年化   | S2年化   | S3年化   | 全期最大回撤   |   夏普 | 全期累计收益   |
|:------------------------|:----------|:---------|:---------|:---------|:---------------|-------:|:---------------|
| index000832             | 4.43%     | 7.47%    | -5.59%   | 7.14%    | -16.99%        | 0.4791 | 32.54%         |
| equal_weekly_clean      | 9.57%     | 20.97%   | -7.17%   | 8.86%    | -22.80%        | 0.7436 | 81.04%         |
| dl50_monthly_clean      | 15.12%    | 27.43%   | -3.02%   | 14.42%   | -19.56%        | 1.1192 | 149.47%        |
| ndl_rank20_weekly       | 12.46%    | 32.35%   | -4.30%   | 4.99%    | -23.51%        | 0.9444 | 114.29%        |
| ndl_rank20_monthly      | 13.59%    | 29.49%   | -0.83%   | 7.80%    | -19.98%        | 0.9596 | 128.65%        |
| ndl_rank50_weekly       | 14.32%    | 30.83%   | -0.69%   | 8.39%    | -14.51%        | 1.1141 | 138.41%        |
| ndl_rank50_monthly      | 13.26%    | 25.56%   | -0.15%   | 9.80%    | -15.06%        | 1.0427 | 124.47%        |
| ndl_rank20_weekly_half  | 12.36%    | 31.69%   | -3.74%   | 4.93%    | -19.97%        | 0.9757 | 113.09%        |
| ndl_rank20_monthly_half | 12.92%    | 28.18%   | -1.08%   | 7.40%    | -19.11%        | 0.9412 | 120.03%        |
| ndl_rank50_weekly_half  | 13.91%    | 30.50%   | -0.55%   | 7.61%    | -14.24%        | 1.1072 | 132.88%        |
| ndl_rank50_monthly_half | 12.77%    | 25.10%   | -0.26%   | 9.07%    | -14.95%        | 1.0235 | 118.24%        |
| ndl_sum20_weekly        | 13.79%    | 34.01%   | -4.49%   | 6.92%    | -20.39%        | 1.0411 | 131.29%        |
| ndl_sum20_monthly       | 16.87%    | 32.30%   | -0.74%   | 13.27%   | -18.45%        | 1.1656 | 175.17%        |
| ndl_sum50_weekly        | 12.53%    | 26.06%   | -3.06%   | 9.33%    | -14.91%        | 0.9987 | 115.22%        |
| ndl_sum50_monthly       | 13.04%    | 24.54%   | -1.60%   | 10.94%   | -16.34%        | 1.0427 | 121.56%        |
| ndl_sum20_weekly_half   | 13.38%    | 33.39%   | -4.12%   | 6.23%    | -18.53%        | 1.0579 | 126.02%        |
| ndl_sum20_monthly_half  | 15.81%    | 31.11%   | -0.99%   | 11.86%   | -17.51%        | 1.1350 | 159.38%        |
| ndl_sum50_weekly_half   | 12.16%    | 25.74%   | -2.91%   | 8.62%    | -15.04%        | 0.9868 | 110.69%        |
| ndl_sum50_monthly_half  | 12.65%    | 24.08%   | -1.71%   | 10.45%   | -16.24%        | 1.0259 | 116.68%        |

## 2. 数据版本和样本覆盖率

输入 `ec00bb7eca50db4aa6df3920896e7b5ecfedef54f11d4d1c88b9e406e1d23b49`；panel SHA256 `5e1fe376a78fd2cb2dfdf5c867c76f4ea9e608c8d4f7afece4f43be549b5986e`；代码 `3012813c5a38210304aa43e77ca49a3ac36b235c00fb06f982be9b4384450580`。
批次 `20261128T021309_753023`；基准 `20261128T020319_f44f01`；A/C `20261128T020533_0fd703`；方法修订 `20261128T020627_c25d7e`。
固定窗口2020-01-02—2026-09-30，S1至2022-07、S2为2022-08—2023-12、S3自2024-01。原始文件清单与哈希、派生哈希、源码和每项净值/账本随批次冻结；运行前后验证输入字节。
直接读取本地eastmoney_valuation.PUREBONDOR，单位是百分数，与SWAPOR/面板premium_pct同量纲。
核对 `PUREBONDOR=(来源价/PUREBONDVALUE−1)×100`；缺FCLOSE时仅在审计中由SWAPVALUE×(1+SWAPOR/100)还原来源价。
该还原价不进入策略信号，来源债底亦未变成事实。来源价和本地价误差另列，原始源不改写。

| segment   |   bond_days |   eligible_days | pure_coverage   |   pure_identity_max_error |   pure_repriced_difference_median | b_coverage   | b_vol_coverage   |   d_signal_days |   d_vwap_observed |   d_vwap_eligible | d_vwap_coverage   |   d_no_close_given_signal |
|:----------|------------:|----------------:|:----------------|--------------------------:|----------------------------------:|:-------------|:-----------------|----------------:|------------------:|------------------:|:------------------|--------------------------:|
| ALL       |      681740 |          667768 | 100.00%         |                    0.0000 |                            0.0000 | 96.91%       | 96.91%           |          646066 |             16329 |            232118 | 7.03%             |                         0 |
| S1        |      208719 |          202891 | 100.00%         |                    0.0000 |                            0.0000 | 92.18%       | 92.18%           |          186410 |                 0 |                 0 | NA                |                         0 |
| S2        |      169543 |          166666 | 100.00%         |                    0.0000 |                            0.0000 | 99.24%       | 99.24%           |          165174 |                 0 |                 0 | NA                |                         0 |
| S3        |      303478 |          298211 | 100.00%         |                    0.0000 |                            0.0000 | 98.82%       | 98.82%           |          294482 |             16329 |            232118 | 7.03%             |                         0 |

## 3. 分段结果表

| strategy                | segment   | annual_return   | volatility   |   sharpe | max_drawdown   |   turnover | unfilled_ratio   |
|:------------------------|:----------|:----------------|:-------------|---------:|:---------------|-----------:|:-----------------|
| ndl_rank20_weekly       | ALL       | 12.46%          | 13.38%       |   0.9444 | -23.51%        |    21.7464 | 1.11%            |
| ndl_rank20_weekly       | S1        | 32.35%          | 14.73%       |   1.9768 | -12.88%        |    27.7950 | 0.32%            |
| ndl_rank20_weekly       | S2        | -4.30%          | 7.73%        |  -0.5309 | -11.30%        |    14.0679 | 2.07%            |
| ndl_rank20_weekly       | S3        | 4.99%           | 14.28%       |   0.4118 | -18.05%        |    20.0682 | 1.53%            |
| ndl_rank20_monthly      | ALL       | 13.59%          | 14.34%       |   0.9596 | -19.98%        |     9.1872 | 1.01%            |
| ndl_rank20_monthly      | S1        | 29.49%          | 17.90%       |   1.5330 | -19.15%        |    10.6489 | 0.85%            |
| ndl_rank20_monthly      | S2        | -0.83%          | 7.29%        |  -0.0779 | -7.57%         |     6.7143 | 0.90%            |
| ndl_rank20_monthly      | S3        | 7.80%           | 13.30%       |   0.6314 | -14.40%        |     9.1025 | 1.18%            |
| ndl_rank50_weekly       | ALL       | 14.32%          | 12.74%       |   1.1141 | -14.51%        |    16.6552 | 1.02%            |
| ndl_rank50_weekly       | S1        | 30.83%          | 14.62%       |   1.9126 | -12.20%        |    20.5997 | 0.30%            |
| ndl_rank50_weekly       | S2        | -0.69%          | 7.75%        |  -0.0503 | -6.05%         |    11.2588 | 1.76%            |
| ndl_rank50_weekly       | S3        | 8.39%           | 12.91%       |   0.6883 | -14.03%        |    15.7630 | 1.35%            |
| ndl_rank50_monthly      | ALL       | 13.26%          | 12.72%       |   1.0427 | -15.06%        |     7.0623 | 0.64%            |
| ndl_rank50_monthly      | S1        | 25.56%          | 15.17%       |   1.5768 | -15.06%        |     8.2131 | 0.48%            |
| ndl_rank50_monthly      | S2        | -0.15%          | 7.63%        |   0.0181 | -5.92%         |     4.7177 | 0.84%            |
| ndl_rank50_monthly      | S3        | 9.80%           | 12.31%       |   0.8213 | -11.52%        |     7.2022 | 0.71%            |
| ndl_rank20_weekly_half  | ALL       | 12.36%          | 12.78%       |   0.9757 | -19.97%        |    21.6458 | 1.09%            |
| ndl_rank20_weekly_half  | S1        | 31.69%          | 14.66%       |   1.9519 | -12.72%        |    27.7111 | 0.31%            |
| ndl_rank20_weekly_half  | S2        | -3.74%          | 7.65%        |  -0.4603 | -10.39%        |    14.1076 | 2.02%            |
| ndl_rank20_weekly_half  | S3        | 4.93%           | 12.97%       |   0.4358 | -18.39%        |    19.8793 | 1.51%            |
| ndl_rank20_monthly_half | ALL       | 12.92%          | 13.93%       |   0.9412 | -19.11%        |     9.1129 | 0.97%            |
| ndl_rank20_monthly_half | S1        | 28.18%          | 17.80%       |   1.4837 | -19.05%        |    10.5632 | 0.85%            |
| ndl_rank20_monthly_half | S2        | -1.08%          | 7.28%        |  -0.1128 | -7.99%         |     6.7594 | 0.82%            |
| ndl_rank20_monthly_half | S3        | 7.40%           | 12.32%       |   0.6410 | -13.18%        |     8.9767 | 1.13%            |
| ndl_rank50_weekly_half  | ALL       | 13.91%          | 12.46%       |   1.1072 | -14.24%        |    16.6402 | 0.95%            |
| ndl_rank50_weekly_half  | S1        | 30.50%          | 14.58%       |   1.8995 | -12.08%        |    20.6320 | 0.28%            |
| ndl_rank50_weekly_half  | S2        | -0.55%          | 7.73%        |  -0.0331 | -6.17%         |    11.2699 | 1.70%            |
| ndl_rank50_weekly_half  | S3        | 7.61%           | 12.27%       |   0.6589 | -14.24%        |    15.6902 | 1.25%            |
| ndl_rank50_monthly_half | ALL       | 12.77%          | 12.51%       |   1.0235 | -14.95%        |     7.0482 | 0.59%            |
| ndl_rank50_monthly_half | S1        | 25.10%          | 15.14%       |   1.5553 | -14.95%        |     8.2076 | 0.39%            |
| ndl_rank50_monthly_half | S2        | -0.26%          | 7.62%        |   0.0043 | -6.09%         |     4.7344 | 0.80%            |
| ndl_rank50_monthly_half | S3        | 9.07%           | 11.80%       |   0.7949 | -11.56%        |     7.1641 | 0.69%            |
| ndl_sum20_weekly        | ALL       | 13.79%          | 13.25%       |   1.0411 | -20.39%        |    22.6972 | 1.18%            |
| ndl_sum20_weekly        | S1        | 34.01%          | 13.56%       |   2.2268 | -12.98%        |    27.6093 | 0.29%            |
| ndl_sum20_weekly        | S2        | -4.49%          | 8.25%        |  -0.5156 | -12.22%        |    14.2466 | 2.72%            |
| ndl_sum20_weekly        | S3        | 6.92%           | 14.90%       |   0.5228 | -18.23%        |    22.4851 | 1.44%            |
| ndl_sum20_monthly       | ALL       | 16.87%          | 14.24%       |   1.1656 | -18.45%        |     9.7763 | 1.35%            |
| ndl_sum20_monthly       | S1        | 32.30%          | 17.14%       |   1.7187 | -17.70%        |    10.2874 | 0.84%            |
| ndl_sum20_monthly       | S2        | -0.74%          | 8.02%        |  -0.0530 | -6.81%         |     7.2102 | 1.48%            |
| ndl_sum20_monthly       | S3        | 13.27%          | 13.75%       |   0.9748 | -12.64%        |    10.6305 | 1.65%            |
| ndl_sum50_weekly        | ALL       | 12.53%          | 12.62%       |   0.9987 | -14.91%        |    16.2021 | 0.93%            |
| ndl_sum50_weekly        | S1        | 26.06%          | 13.82%       |   1.7456 | -13.02%        |    18.3385 | 0.60%            |
| ndl_sum50_weekly        | S2        | -3.06%          | 7.98%        |  -0.3494 | -8.99%         |    11.2878 | 1.00%            |
| ndl_sum50_weekly        | S3        | 9.33%           | 13.37%       |   0.7339 | -14.91%        |    16.7536 | 1.14%            |
| ndl_sum50_monthly       | ALL       | 13.04%          | 12.50%       |   1.0427 | -16.34%        |     7.0102 | 0.91%            |
| ndl_sum50_monthly       | S1        | 24.54%          | 14.22%       |   1.6149 | -16.34%        |     7.3677 | 0.60%            |
| ndl_sum50_monthly       | S2        | -1.60%          | 7.88%        |  -0.1661 | -7.12%         |     5.0227 | 0.82%            |
| ndl_sum50_monthly       | S3        | 10.94%          | 12.72%       |   0.8794 | -9.67%         |     7.7078 | 1.13%            |
| ndl_sum20_weekly_half   | ALL       | 13.38%          | 12.63%       |   1.0579 | -18.53%        |    22.6272 | 1.12%            |
| ndl_sum20_weekly_half   | S1        | 33.39%          | 13.49%       |   2.2036 | -12.74%        |    27.5652 | 0.28%            |
| ndl_sum20_weekly_half   | S2        | -4.12%          | 8.17%        |  -0.4742 | -11.57%        |    14.2461 | 2.66%            |
| ndl_sum20_weekly_half   | S3        | 6.23%           | 13.61%       |   0.5122 | -18.53%        |    22.3548 | 1.34%            |
| ndl_sum20_monthly_half  | ALL       | 15.81%          | 13.77%       |   1.1350 | -17.51%        |     9.7233 | 1.35%            |
| ndl_sum20_monthly_half  | S1        | 31.11%          | 17.03%       |   1.6757 | -17.45%        |    10.2313 | 0.83%            |
| ndl_sum20_monthly_half  | S2        | -0.99%          | 8.00%        |  -0.0851 | -7.03%         |     7.2558 | 1.40%            |
| ndl_sum20_monthly_half  | S3        | 11.86%          | 12.64%       |   0.9493 | -10.75%        |    10.5292 | 1.68%            |
| ndl_sum50_weekly_half   | ALL       | 12.16%          | 12.41%       |   0.9868 | -15.04%        |    16.2081 | 0.87%            |
| ndl_sum50_weekly_half   | S1        | 25.74%          | 13.78%       |   1.7315 | -12.90%        |    18.3761 | 0.58%            |
| ndl_sum50_weekly_half   | S2        | -2.91%          | 7.96%        |  -0.3311 | -8.72%         |    11.2846 | 0.95%            |
| ndl_sum50_weekly_half   | S3        | 8.62%           | 12.93%       |   0.7044 | -15.04%        |    16.7347 | 1.05%            |
| ndl_sum50_monthly_half  | ALL       | 12.65%          | 12.36%       |   1.0259 | -16.24%        |     7.0043 | 0.84%            |
| ndl_sum50_monthly_half  | S1        | 24.08%          | 14.19%       |   1.5922 | -16.24%        |     7.3704 | 0.50%            |
| ndl_sum50_monthly_half  | S2        | -1.71%          | 7.87%        |  -0.1798 | -7.03%         |     5.0404 | 0.77%            |
| ndl_sum50_monthly_half  | S3        | 10.45%          | 12.40%       |   0.8633 | -9.71%         |     7.6817 | 1.09%            |

同TopN/同调仓频率传统双低差值（S2/S3重点）：

| strategy                | reference          | segment   | annual_excess   | mdd_improvement   |
|:------------------------|:-------------------|:----------|:----------------|:------------------|
| ndl_rank20_weekly       | dl20_weekly_clean  | S2        | 3.41%           | 3.12%             |
| ndl_rank20_weekly       | dl20_weekly_clean  | S3        | -3.69%          | -2.51%            |
| ndl_rank20_monthly      | dl20_monthly_clean | S2        | 4.81%           | 5.04%             |
| ndl_rank20_monthly      | dl20_monthly_clean | S3        | -5.23%          | -0.87%            |
| ndl_rank50_weekly       | dl50_weekly_clean  | S2        | 3.32%           | 5.01%             |
| ndl_rank50_weekly       | dl50_weekly_clean  | S3        | -5.08%          | -2.38%            |
| ndl_rank50_monthly      | dl50_monthly_clean | S2        | 2.87%           | 2.98%             |
| ndl_rank50_monthly      | dl50_monthly_clean | S3        | -4.62%          | -2.08%            |
| ndl_rank20_weekly_half  | dl20_weekly_clean  | S2        | 3.97%           | 4.02%             |
| ndl_rank20_weekly_half  | dl20_weekly_clean  | S3        | -3.74%          | -2.84%            |
| ndl_rank20_monthly_half | dl20_monthly_clean | S2        | 4.56%           | 4.62%             |
| ndl_rank20_monthly_half | dl20_monthly_clean | S3        | -5.63%          | 0.35%             |
| ndl_rank50_weekly_half  | dl50_weekly_clean  | S2        | 3.46%           | 4.89%             |
| ndl_rank50_weekly_half  | dl50_weekly_clean  | S3        | -5.86%          | -2.59%            |
| ndl_rank50_monthly_half | dl50_monthly_clean | S2        | 2.76%           | 2.81%             |
| ndl_rank50_monthly_half | dl50_monthly_clean | S3        | -5.35%          | -2.11%            |
| ndl_sum20_weekly        | dl20_weekly_clean  | S2        | 3.22%           | 2.19%             |
| ndl_sum20_weekly        | dl20_weekly_clean  | S3        | -1.76%          | -2.69%            |
| ndl_sum20_monthly       | dl20_monthly_clean | S2        | 4.90%           | 5.80%             |
| ndl_sum20_monthly       | dl20_monthly_clean | S3        | 0.24%           | 0.90%             |
| ndl_sum50_weekly        | dl50_weekly_clean  | S2        | 0.95%           | 2.07%             |
| ndl_sum50_weekly        | dl50_weekly_clean  | S3        | -4.13%          | -3.26%            |
| ndl_sum50_monthly       | dl50_monthly_clean | S2        | 1.42%           | 1.78%             |
| ndl_sum50_monthly       | dl50_monthly_clean | S3        | -3.49%          | -0.22%            |
| ndl_sum20_weekly_half   | dl20_weekly_clean  | S2        | 3.59%           | 2.84%             |
| ndl_sum20_weekly_half   | dl20_weekly_clean  | S3        | -2.45%          | -2.99%            |
| ndl_sum20_monthly_half  | dl20_monthly_clean | S2        | 4.65%           | 5.59%             |
| ndl_sum20_monthly_half  | dl20_monthly_clean | S3        | -1.18%          | 2.79%             |
| ndl_sum50_weekly_half   | dl50_weekly_clean  | S2        | 1.10%           | 2.34%             |
| ndl_sum50_weekly_half   | dl50_weekly_clean  | S3        | -4.84%          | -3.38%            |
| ndl_sum50_monthly_half  | dl50_monthly_clean | S2        | 1.31%           | 1.87%             |
| ndl_sum50_monthly_half  | dl50_monthly_clean | S3        | -3.98%          | -0.26%            |

## 4. 归因与信用事件暴露

先验1：同日可交易且PUREBONDOR有效的池内，两个百分位秩等权相加；先验2：两项百分数直接相加，均取最低N。
Top20/50×周/月全列；半仓版沿用C三硬预警任一命中后目标×0.5，差额留现金、不向其他券转移。
传统同覆盖对照 `ndl_common_dl*` 区分新增源缺失和排序定义变化。
信号T收盘、成交T+1；2024-07后有效VWAP，否则沿用已披露开盘回退与成本/容量。

| strategy                | segment   |   bond_code | credit_name   |   held_days | max_weight   | mean_calendar_weight   |
|:------------------------|:----------|------------:|:--------------|------------:|:-------------|:-----------------------|
| ndl_rank20_weekly       | S2        |      128100 | 搜特          |          62 | 4.60%        | 0.72%                  |
| ndl_rank20_weekly       | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_rank20_monthly      | S2        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_rank20_monthly      | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_rank50_weekly       | S2        |      128100 | 搜特          |          62 | 1.87%        | 0.29%                  |
| ndl_rank50_weekly       | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_rank50_monthly      | S2        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_rank50_monthly      | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_rank20_weekly_half  | S2        |      128100 | 搜特          |          62 | 2.30%        | 0.36%                  |
| ndl_rank20_weekly_half  | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_rank20_monthly_half | S2        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_rank20_monthly_half | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_rank50_weekly_half  | S2        |      128100 | 搜特          |          62 | 0.94%        | 0.14%                  |
| ndl_rank50_weekly_half  | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_rank50_monthly_half | S2        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_rank50_monthly_half | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_sum20_weekly        | S2        |      128100 | 搜特          |          62 | 4.57%        | 0.73%                  |
| ndl_sum20_weekly        | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_sum20_monthly       | S2        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_sum20_monthly       | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_sum50_weekly        | S2        |      128100 | 搜特          |          62 | 1.88%        | 0.29%                  |
| ndl_sum50_weekly        | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_sum50_monthly       | S2        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_sum50_monthly       | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_sum20_weekly_half   | S2        |      128100 | 搜特          |          62 | 2.30%        | 0.36%                  |
| ndl_sum20_weekly_half   | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_sum20_monthly_half  | S2        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_sum20_monthly_half  | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_sum50_weekly_half   | S2        |      128100 | 搜特          |          62 | 0.94%        | 0.14%                  |
| ndl_sum50_weekly_half   | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_sum50_monthly_half  | S2        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| ndl_sum50_monthly_half  | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| dl20_weekly_clean       | S2        |      128100 | 搜特          |         251 | 5.06%        | 3.34%                  |
| dl20_weekly_clean       | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| dl20_monthly_clean      | S2        |      128100 | 搜特          |         251 | 5.07%        | 2.84%                  |
| dl20_monthly_clean      | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| dl50_weekly_clean       | S2        |      128100 | 搜特          |         251 | 2.03%        | 1.35%                  |
| dl50_weekly_clean       | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| dl50_monthly_clean      | S2        |      128100 | 搜特          |         251 | 2.03%        | 1.13%                  |
| dl50_monthly_clean      | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |
| c_half_dl50_monthly     | S2        |      128100 | 搜特          |         251 | 1.02%        | 0.57%                  |
| c_half_dl50_monthly     | S3        |      128100 | 搜特          |           0 | 0.00%        | 0.00%                  |

上表搜特；所有五只重点券见new_dl_credit_exposure.csv，实际持有日数、峰值与全段日均权重均列。
信用贡献见new_dl_credit_contributions.csv，尾部与全段最差券见credit_tail.csv；未命中重点券的信用结果仍未知。

| strategy                |   DSR_effective_iid |   N_selection |   N_eff |
|:------------------------|--------------------:|--------------:|--------:|
| ndl_rank50_monthly      |              0.8269 |            83 |       2 |
| ndl_rank50_monthly_half |              0.8138 |            83 |       2 |
| ndl_sum50_monthly       |              0.8273 |            83 |       2 |
| ndl_sum50_monthly_half  |              0.8158 |            83 |       2 |
| dl50_monthly_clean      |              0.8694 |            83 |       2 |

| family                      | candidates                                                                                    |   candidates_n |    PBO |   splits |
|:----------------------------|:----------------------------------------------------------------------------------------------|---------------:|-------:|---------:|
| ndl_rank_top_frequency      | ndl_rank20_weekly;ndl_rank20_monthly;ndl_rank50_weekly;ndl_rank50_monthly                     |              4 | 0.4857 |       70 |
| ndl_rank_half_top_frequency | ndl_rank20_weekly_half;ndl_rank20_monthly_half;ndl_rank50_weekly_half;ndl_rank50_monthly_half |              4 | 0.4429 |       70 |
| ndl_sum_top_frequency       | ndl_sum20_weekly;ndl_sum20_monthly;ndl_sum50_weekly;ndl_sum50_monthly                         |              4 | 0.5286 |       70 |
| ndl_sum_half_top_frequency  | ndl_sum20_weekly_half;ndl_sum20_monthly_half;ndl_sum50_weekly_half;ndl_sum50_monthly_half     |              4 | 0.5571 |       70 |

## 5. 敏感性测试

| 策略                         | ALL年化   | S1年化   | S2年化   | S3年化   | 全期最大回撤   |   夏普 | 全期累计收益   |
|:-----------------------------|:----------|:---------|:---------|:---------|:---------------|-------:|:---------------|
| index000832                  | 4.43%     | 7.47%    | -5.59%   | 7.14%    | -16.99%        | 0.4791 | 32.54%         |
| equal_weekly_clean           | 9.57%     | 20.97%   | -7.17%   | 8.86%    | -22.80%        | 0.7436 | 81.04%         |
| dl50_monthly_clean           | 15.12%    | 27.43%   | -3.02%   | 14.42%   | -19.56%        | 1.1192 | 149.47%        |
| ndl_common_dl50_monthly      | 15.12%    | 27.43%   | -3.02%   | 14.42%   | -19.56%        | 1.1192 | 149.47%        |
| ndl_rank50_monthly_lag1      | 12.77%    | 25.75%   | -1.07%   | 9.00%    | -14.85%        | 1.0214 | 118.18%        |
| ndl_rank50_monthly_cost10    | 12.63%    | 24.74%   | -0.53%   | 9.18%    | -15.27%        | 0.9994 | 116.45%        |
| ndl_rank50_monthly_spread3   | 12.88%    | 25.03%   | -0.38%   | 9.46%    | -15.20%        | 1.0169 | 119.64%        |
| ndl_rank50_monthly_inclusive | 12.99%    | 25.05%   | -0.26%   | 9.64%    | -14.91%        | 1.0293 | 121.02%        |

来源值滞后1日只检验数值稳健性，不能解决事后重算/历史公开时点问题；质量inclusive重新生成其池，A残差本身仍沿用已冻结主模型。
没有把其他先验输掉后的最佳新式版本命名主版本。宏观债底、信用和条款不可精确分离，来源纯债价值不代表可实现的违约回收值。

## 6. 本次新增的尝试次数

新式双低2定义×4TopN/频率×2风险处理=16个策略选择；同覆盖传统对照与执行/公开时点压力单列干扰敏感性。
累计去重可投资策略选择 **N=83**，相关聚类 **N_eff=2**，相对来源方法修订批增加 **40** 个定义，本次执行新唯一选择 **0**；另有 **3** 个无日净值行业定义单列。成本/质量/公开时点压力、IC分档和流水线不计新选择；相同配置重跑去重。相关距离与簇内等权沿用方法修订，DSR用簇间日Sharpe方差、偏度/峰度修正；仍是iid近似。所有阈值事前固定，没有用全样本择优调参；S1/S2/S3为状态验证，不冒称嵌套样本外。聚类从前批N_eff=14变为2；簇大小{'0': 81, '1': 2}。稀疏同日D的历史零段与候选集变化会主导轮廓系数，N_eff降低不代表证据增强。共同支持期与排除稀疏D的计算仅为方法敏感性，不删除失败选择或替换主计数。

## 7. 未解决的问题

继续P1-08，新增P1-16开盘/复权时戳核验、P1-17纯债溢价异常/历史重算留痕；P0退出与回收优先。
不等待、不抓外部数据、不写cb_quant_db，不改cb_intraday。复现：`cb_research/.venv/bin/python -m cb_research.run --stage all`；已有匹配基准/A/C/方法修订时可用 `cb_research/.venv/bin/python -m cb_research.run --stage extended`；`cb_research/.venv/bin/python -m pytest cb_research/tests -q`；`cb_research/.venv/bin/python -m cb_research.compare OLD_BATCH NEW_BATCH`。本次止于第3阶段，不实施第4阶段。
