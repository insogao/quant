# 第3阶段想法：全市场中位数温度择时

## 1. 结论

**主要偏差先列：退出/违约与三板回收、实际付息、历史 ST/财务/股本仍缺；容量大量用成交额下界且成交回退开盘；A 候选余额与来源债底的公开时点未知。行业只有 2026-11-25 快照，倒填有前视与幸存偏差；因此所有结果是不含票息的本地价格路径条件模拟。** 独立高低周期太少，默认结论为**市场状态观察**；全样本收益优势不足以推断未来择时有效。
价格中位数会受利率/债底、期限结构、上市退出和新规影响；来源纯债溢价率版本还带债底事后计算风险。
没有用本样本收益优化110/125或分位数映射。
固定价位叠加dl50月度，主版年化 13.10%，
低于原dl50月度 15.12%；MDD从
-19.56%变为
-17.14%。
删除本地2024最低点±3个月后，8个主版本的年化超额全部为负，不能说择时创造了稳定增量。

### 一眼可读的收益汇总表

| 策略                                      | ALL年化   | S1年化   | S2年化   | S3年化   | 全期最大回撤   |   夏普 | 全期累计收益   |
|:------------------------------------------|:----------|:---------|:---------|:---------|:---------------|-------:|:---------------|
| index000832                               | 4.43%     | 7.47%    | -5.59%   | 7.14%    | -16.99%        | 0.4791 | 32.54%         |
| equal_weekly_clean                        | 9.57%     | 20.97%   | -7.17%   | 8.86%    | -22.80%        | 0.7436 | 81.04%         |
| dl50_monthly_clean                        | 15.12%    | 27.43%   | -3.02%   | 14.42%   | -19.56%        | 1.1192 | 149.47%        |
| median_equal_price_fixed_cash0            | 9.12%     | 18.61%   | -2.81%   | 7.18%    | -14.95%        | 0.9492 | 76.24%         |
| median_equal_price_expanding_cash0        | 8.50%     | 17.68%   | -3.29%   | 6.74%    | -16.18%        | 0.8163 | 69.82%         |
| median_equal_premium_expanding_cash0      | 7.29%     | 15.74%   | -4.60%   | 6.22%    | -14.26%        | 0.7543 | 57.91%         |
| median_equal_pure_premium_expanding_cash0 | 9.21%     | 18.17%   | -4.44%   | 8.72%    | -18.92%        | 0.8056 | 77.17%         |
| median_dl50_price_fixed_cash0             | 13.10%    | 22.29%   | -0.62%   | 12.42%   | -17.14%        | 1.2523 | 122.39%        |
| median_dl50_price_expanding_cash0         | 12.87%    | 22.58%   | -0.91%   | 11.78%   | -19.53%        | 1.1173 | 119.43%        |
| median_dl50_premium_expanding_cash0       | 10.93%    | 20.92%   | -2.07%   | 9.16%    | -16.05%        | 1.0415 | 96.07%         |
| median_dl50_pure_premium_expanding_cash0  | 13.72%    | 23.11%   | -1.41%   | 13.70%   | -19.15%        | 1.1065 | 130.40%        |

## 2. 数据版本和样本覆盖率

核心输入 `ec00bb7eca50db4aa6df3920896e7b5ecfedef54f11d4d1c88b9e406e1d23b49`；面板 SHA256 `5e1fe376a78fd2cb2dfdf5c867c76f4ea9e608c8d4f7afece4f43be549b5986e`；代码 `a54fa4de9f840f597e109d6e0bebb14c3df67e7925663cb4ec1e4ded54b3fa36`。
批次 `20261128T020627_c25d7e`，基准 `20261128T020319_f44f01`，A/C `20261128T020533_0fd703`。固定窗口 2020-01-02—2026-09-30；所有产物位于 `output/runs/20261128T020627_c25d7e/`。额外行业源 SHA256 见 revision_input_manifest.json；核心输入清单完整归档，运行前后验证原始字节未变。
T日可交易 clean-bound 池逐日中位数：价格、转股溢价率、逐券 `(价格/来源纯债价值−1)`；并存价格中位数/债底中位数供结构核对。
有效交易日 1636，可交易券数中位数 407；债底可用比例均值 100.00%。
它是可交易研究池的市场温度，不是已证明完整全市场；退出缺失偏差仍在。

## 3. 分段结果表

| strategy                                  | segment   | annual_return   | volatility   |   sharpe | max_drawdown   |   turnover | unfilled_ratio   |
|:------------------------------------------|:----------|:----------------|:-------------|---------:|:---------------|-----------:|:-----------------|
| median_equal_price_fixed_cash0            | ALL       | 9.12%           | 9.69%        |   0.9492 | -14.95%        |     5.6197 | 0.13%            |
| median_equal_price_fixed_cash0            | S1        | 18.61%          | 10.90%       |   1.6215 | -10.79%        |     7.6995 | 0.11%            |
| median_equal_price_fixed_cash0            | S2        | -2.81%          | 6.08%        |  -0.4381 | -7.06%         |     5.5142 | 0.08%            |
| median_equal_price_fixed_cash0            | S3        | 7.18%           | 10.00%       |   0.7430 | -11.32%        |     3.7258 | 0.19%            |
| median_equal_price_expanding_cash0        | ALL       | 8.50%           | 10.70%       |   0.8163 | -16.18%        |     5.0056 | 0.15%            |
| median_equal_price_expanding_cash0        | S1        | 17.68%          | 12.90%       |   1.3269 | -12.32%        |     5.8146 | 0.15%            |
| median_equal_price_expanding_cash0        | S2        | -3.29%          | 6.56%        |  -0.4773 | -7.90%         |     5.7585 | 0.08%            |
| median_equal_price_expanding_cash0        | S3        | 6.74%           | 10.12%       |   0.6948 | -11.44%        |     3.8565 | 0.22%            |
| median_equal_premium_expanding_cash0      | ALL       | 7.29%           | 9.99%        |   0.7543 | -14.26%        |     4.1727 | 0.18%            |
| median_equal_premium_expanding_cash0      | S1        | 15.74%          | 12.12%       |   1.2675 | -9.13%         |     5.5643 | 0.15%            |
| median_equal_premium_expanding_cash0      | S2        | -4.60%          | 5.47%        |  -0.8331 | -8.88%         |     3.2802 | 0.09%            |
| median_equal_premium_expanding_cash0      | S3        | 6.22%           | 9.59%        |   0.6773 | -7.94%         |     3.3326 | 0.26%            |
| median_equal_pure_premium_expanding_cash0 | ALL       | 9.21%           | 11.80%       |   0.8056 | -18.92%        |     5.2307 | 0.18%            |
| median_equal_pure_premium_expanding_cash0 | S1        | 18.17%          | 13.15%       |   1.3359 | -12.20%        |     6.0227 | 0.15%            |
| median_equal_pure_premium_expanding_cash0 | S2        | -4.44%          | 7.61%        |  -0.5583 | -9.72%         |     5.6695 | 0.07%            |
| median_equal_pure_premium_expanding_cash0 | S3        | 8.72%           | 12.25%       |   0.7439 | -12.77%        |     4.2606 | 0.29%            |
| median_dl50_price_fixed_cash0             | ALL       | 13.10%          | 10.25%       |   1.2523 | -17.14%        |     9.9717 | 0.52%            |
| median_dl50_price_fixed_cash0             | S1        | 22.29%          | 11.81%       |   1.7644 | -17.14%        |    11.9602 | 0.35%            |
| median_dl50_price_fixed_cash0             | S2        | -0.62%          | 5.36%        |  -0.0893 | -4.65%         |     8.7825 | 0.47%            |
| median_dl50_price_fixed_cash0             | S3        | 12.42%          | 10.60%       |   1.1577 | -8.31%         |     8.7264 | 0.71%            |
| median_dl50_price_expanding_cash0         | ALL       | 12.87%          | 11.42%       |   1.1173 | -19.53%        |     9.7871 | 0.64%            |
| median_dl50_price_expanding_cash0         | S1        | 22.58%          | 14.15%       |   1.5104 | -19.53%        |    10.1217 | 0.58%            |
| median_dl50_price_expanding_cash0         | S2        | -0.91%          | 5.77%        |  -0.1302 | -5.32%         |     9.2874 | 0.46%            |
| median_dl50_price_expanding_cash0         | S3        | 11.78%          | 10.73%       |   1.0914 | -8.61%         |     9.7332 | 0.77%            |
| median_dl50_premium_expanding_cash0       | ALL       | 10.93%          | 10.49%       |   1.0415 | -16.05%        |     8.6990 | 0.67%            |
| median_dl50_premium_expanding_cash0       | S1        | 20.92%          | 13.39%       |   1.4865 | -16.05%        |     9.5073 | 0.60%            |
| median_dl50_premium_expanding_cash0       | S2        | -2.07%          | 4.79%        |  -0.4134 | -5.65%         |     6.2846 | 0.44%            |
| median_dl50_premium_expanding_cash0       | S3        | 9.16%           | 9.49%        |   0.9715 | -7.63%         |     9.1960 | 0.80%            |
| median_dl50_pure_premium_expanding_cash0  | ALL       | 13.72%          | 12.31%       |   1.1065 | -19.15%        |    10.7920 | 0.70%            |
| median_dl50_pure_premium_expanding_cash0  | S1        | 23.11%          | 14.33%       |   1.5236 | -19.15%        |    10.4921 | 0.56%            |
| median_dl50_pure_premium_expanding_cash0  | S2        | -1.41%          | 6.68%        |  -0.1798 | -6.39%         |     9.7887 | 0.46%            |
| median_dl50_pure_premium_expanding_cash0  | S3        | 13.70%          | 12.49%       |   1.0901 | -9.56%         |    11.5942 | 0.88%            |

## 4. 规则、周期与归因

固定阈值**来源是本研究先验/业内常见价位经验，没有引用外部博主的可验证交易记录，也不是样本优化**：价格≤110仓位1，110—125线性由1降至0.5，≥125仓位0.5。
另三个口径各用截至T−1的扩展历史中位数分位：至少200个过去交易日，仓位 `1−0.5×历史分位`。
2020作为预热全仓；2021起启用分位数。主全期含此预热，post_warmup 单列2021起。
信号T收盘、T+1执行；等权仍周选券、双低仍月选券，非选券日仅按现持仓比例改变总仓位，不额外每日换券。
现金按0%主版、有效年化2%压力；佣金、价差、冲击、容量与冻结持仓规则仍由同一引擎逐笔计算。

### 经历几个完整周期

| indicator           |   complete_cycles |   extremes |
|:--------------------|------------------:|-----------:|
| price               |                 2 |          6 |
| premium             |                 0 |          1 |
| pure_premium        |                 3 |          8 |
| price_fixed_110_125 |                 1 |          4 |

用20/80%极端历史分位的低→高→低或高→低→高非重叠路径计完整周期；不把每次日内反复或不完整首尾算周期。
详细极端状态切换日在 *_cycle_extremes.csv；这是规则定义的周期数量，并非已证明相互独立宏观周期。

### 删除2024年低点前后3个月及去预热

本地价格中位数2024年最低日 **2024-08-22**、中位数 **104.101**；
删除该低点前后各3个自然月 **2024-05-22—2024-11-22**。
另单列用户提示的2024年8月底附近固定窗口 **2024-05-31—2024-11-30**，避免混淆本地低点与外部观察。
从策略和基准日收益中共同删除后重新复利，不是利用删除窗口重选阈值或重新训练；被删期间仍影响随后原策略状态。

| strategy                                  | sample           | annual_return   | annual_excess   | max_drawdown   |   sharpe | total_return   |
|:------------------------------------------|:-----------------|:----------------|:----------------|:---------------|---------:|:---------------|
| median_equal_price_fixed_cash0            | drop_2024_low    | 9.39%           | -0.85%          | -13.88%        |   1.0302 | 71.26%         |
| median_equal_price_fixed_cash0            | drop_2024_august | 9.01%           | -0.74%          | -13.88%        |   0.9932 | 67.85%         |
| median_equal_price_fixed_cash0            | post_warmup      | 7.54%           | -0.49%          | -14.95%        |   0.8410 | 49.46%         |
| median_equal_price_expanding_cash0        | drop_2024_low    | 8.89%           | -1.35%          | -14.83%        |   0.8795 | 66.62%         |
| median_equal_price_expanding_cash0        | drop_2024_august | 8.49%           | -1.26%          | -14.83%        |   0.8449 | 63.13%         |
| median_equal_price_expanding_cash0        | post_warmup      | 6.79%           | -1.24%          | -16.18%        |   0.7587 | 43.78%         |
| median_equal_premium_expanding_cash0      | drop_2024_low    | 7.80%           | -2.43%          | -13.12%        |   0.8051 | 56.91%         |
| median_equal_premium_expanding_cash0      | drop_2024_august | 7.45%           | -2.31%          | -13.12%        |   0.7727 | 53.91%         |
| median_equal_premium_expanding_cash0      | post_warmup      | 5.39%           | -2.64%          | -14.26%        |   0.6788 | 33.70%         |
| median_equal_pure_premium_expanding_cash0 | drop_2024_low    | 9.83%           | -0.40%          | -17.15%        |   0.8789 | 75.47%         |
| median_equal_pure_premium_expanding_cash0 | drop_2024_august | 9.37%           | -0.38%          | -17.15%        |   0.8432 | 71.26%         |
| median_equal_pure_premium_expanding_cash0 | post_warmup      | 7.61%           | -0.42%          | -18.92%        |   0.7397 | 50.00%         |
| median_dl50_price_fixed_cash0             | drop_2024_low    | 11.32%          | -2.34%          | -17.14%        |   1.2087 | 90.27%         |
| median_dl50_price_fixed_cash0             | drop_2024_august | 10.68%          | -2.19%          | -17.14%        |   1.1471 | 83.89%         |
| median_dl50_price_fixed_cash0             | post_warmup      | 11.45%          | -1.69%          | -11.44%        |   1.2005 | 82.08%         |
| median_dl50_price_expanding_cash0         | drop_2024_low    | 11.33%          | -2.34%          | -19.53%        |   1.0610 | 90.29%         |
| median_dl50_price_expanding_cash0         | drop_2024_august | 10.65%          | -2.22%          | -19.53%        |   1.0046 | 83.58%         |
| median_dl50_price_expanding_cash0         | post_warmup      | 10.54%          | -2.60%          | -11.56%        |   1.1074 | 74.02%         |
| median_dl50_premium_expanding_cash0       | drop_2024_low    | 10.20%          | -3.46%          | -16.05%        |   0.9996 | 79.07%         |
| median_dl50_premium_expanding_cash0       | drop_2024_august | 9.61%           | -3.26%          | -16.05%        |   0.9479 | 73.45%         |
| median_dl50_premium_expanding_cash0       | post_warmup      | 8.31%           | -4.82%          | -9.04%         |   1.0282 | 55.49%         |
| median_dl50_pure_premium_expanding_cash0  | drop_2024_low    | 12.25%          | -1.41%          | -19.15%        |   1.0631 | 99.98%         |
| median_dl50_pure_premium_expanding_cash0  | drop_2024_august | 11.47%          | -1.39%          | -19.15%        |   1.0035 | 91.95%         |
| median_dl50_pure_premium_expanding_cash0  | post_warmup      | 11.52%          | -1.62%          | -11.14%        |   1.0744 | 82.72%         |

annual_excess 为策略CAGR减同区间原底层CAGR，不能解释为独立 alpha；减仓首先减少市场 beta。
各期 exposure/原始口径、覆盖数、历史分位保存在 market_temperature.parquet，可逐日复算T时点。

## 5. 敏感性测试

| 策略                                      | ALL年化   | S1年化   | S2年化   | S3年化   | 全期最大回撤   |   夏普 | 全期累计收益   |
|:------------------------------------------|:----------|:---------|:---------|:---------|:---------------|-------:|:---------------|
| index000832                               | 4.43%     | 7.47%    | -5.59%   | 7.14%    | -16.99%        | 0.4791 | 32.54%         |
| equal_weekly_clean                        | 9.57%     | 20.97%   | -7.17%   | 8.86%    | -22.80%        | 0.7436 | 81.04%         |
| dl50_monthly_clean                        | 15.12%    | 27.43%   | -3.02%   | 14.42%   | -19.56%        | 1.1192 | 149.47%        |
| median_equal_price_fixed_cash2            | 9.80%     | 19.22%   | -2.08%   | 7.89%    | -14.02%        | 1.0134 | 83.49%         |
| median_equal_price_expanding_cash2        | 9.07%     | 18.09%   | -2.67%   | 7.40%    | -15.39%        | 0.8651 | 75.66%         |
| median_equal_premium_expanding_cash2      | 7.97%     | 16.30%   | -3.81%   | 6.93%    | -12.84%        | 0.8175 | 64.51%         |
| median_equal_pure_premium_expanding_cash2 | 9.55%     | 18.52%   | -4.05%   | 9.02%    | -18.48%        | 0.8322 | 80.81%         |
| median_dl50_price_fixed_cash2             | 13.82%    | 22.92%   | 0.12%    | 13.20%   | -17.06%        | 1.3143 | 131.72%        |
| median_dl50_price_expanding_cash2         | 13.46%    | 23.02%   | -0.28%   | 12.47%   | -19.52%        | 1.1631 | 126.98%        |
| median_dl50_premium_expanding_cash2       | 11.63%    | 21.52%   | -1.27%   | 9.89%    | -15.98%        | 1.1017 | 104.27%        |
| median_dl50_pure_premium_expanding_cash2  | 14.08%    | 23.50%   | -1.01%   | 14.01%   | -19.13%        | 1.1323 | 135.17%        |

| strategy                          | segment   | annual_return   | volatility   |   sharpe | max_drawdown   |   turnover | unfilled_ratio   |
|:----------------------------------|:----------|:----------------|:-------------|---------:|:---------------|-----------:|:-----------------|
| median_equal_price_fixed_cost10   | ALL       | 8.63%           | 9.69%        |   0.9031 | -15.69%        |     5.6200 | 0.13%            |
| median_equal_price_fixed_cost10   | S1        | 17.89%          | 10.89%       |   1.5658 | -10.93%        |     7.7001 | 0.12%            |
| median_equal_price_fixed_cost10   | S2        | -3.24%          | 6.08%        |  -0.5107 | -7.53%         |     5.5143 | 0.08%            |
| median_equal_price_fixed_cost10   | S3        | 6.86%           | 10.00%       |   0.7133 | -11.40%        |     3.7260 | 0.20%            |
| median_equal_price_fixed_spread3  | ALL       | 8.80%           | 9.69%        |   0.9189 | -15.44%        |     5.6200 | 0.13%            |
| median_equal_price_fixed_spread3  | S1        | 18.13%          | 10.89%       |   1.5844 | -10.88%        |     7.7001 | 0.11%            |
| median_equal_price_fixed_spread3  | S2        | -3.09%          | 6.08%        |  -0.4864 | -7.37%         |     5.5144 | 0.08%            |
| median_equal_price_fixed_spread3  | S3        | 6.98%           | 10.00%       |   0.7243 | -11.37%        |     3.7260 | 0.20%            |
| median_dl50_price_fixed_cost10    | ALL       | 12.21%          | 10.24%       |   1.1763 | -17.39%        |     9.9728 | 0.52%            |
| median_dl50_price_fixed_cost10    | S1        | 21.13%          | 11.79%       |   1.6855 | -17.39%        |    11.9616 | 0.36%            |
| median_dl50_price_fixed_cost10    | S2        | -1.31%          | 5.35%        |  -0.2205 | -5.41%         |     8.7831 | 0.47%            |
| median_dl50_price_fixed_cost10    | S3        | 11.65%          | 10.59%       |   1.0938 | -8.37%         |     8.7274 | 0.72%            |
| median_dl50_price_fixed_spread3   | ALL       | 12.53%          | 10.24%       |   1.2041 | -17.31%        |     9.9727 | 0.52%            |
| median_dl50_price_fixed_spread3   | S1        | 21.52%          | 11.80%       |   1.7119 | -17.31%        |    11.9614 | 0.36%            |
| median_dl50_price_fixed_spread3   | S2        | -1.06%          | 5.35%        |  -0.1722 | -5.14%         |     8.7832 | 0.47%            |
| median_dl50_price_fixed_spread3   | S3        | 11.96%          | 10.59%       |   1.1197 | -8.35%         |     8.7274 | 0.71%            |
| median_dl50_price_fixed_inclusive | ALL       | 13.22%          | 10.31%       |   1.2554 | -16.87%        |     9.8955 | 0.55%            |
| median_dl50_price_fixed_inclusive | S1        | 22.81%          | 11.94%       |   1.7819 | -16.87%        |    11.8823 | 0.36%            |
| median_dl50_price_fixed_inclusive | S2        | -0.57%          | 5.36%        |  -0.0807 | -4.58%         |     8.6712 | 0.47%            |
| median_dl50_price_fixed_inclusive | S3        | 12.24%          | 10.61%       |   1.1411 | -8.31%         |     8.6701 | 0.77%            |

频率反映底层既定周/月配置而非挑选最优频率；三种分位数口径和固定价位并列，不按全期表现指定优胜者。
债底版本即使更好也不能解除其历史可知日期和信用利差口径缺失。

## 6. 本次新增的尝试次数

8个策略选择：4温度规则×2底层；8个现金2%与5个成本/质量敏感性单列不计 N。
预热、删除低点为同净值诊断，不当作独立策略。无全样本阈值寻优。

## 7. 未解决的问题

P1-08来源债底口径及发布日期、P1-05票息与指数总回报仍缺。只有6.75年且完整极端周期有限，
非平稳的价格中位数不能直接解释成低估/高估；未来验证须新增独立时间段，当前不延长窗口或补采。

复现：`cb_research/.venv/bin/python -m cb_research.run --stage all`；同版本已有 A/C 可只跑 `cb_research/.venv/bin/python -m cb_research.run --stage revision`；`cb_research/.venv/bin/python -m pytest cb_research/tests -q`；`cb_research/.venv/bin/python -m cb_research.compare OLD NEW`。本次停止于方法/A/C/两项想法，不做因子 B、D、新式双低或第4阶段。
