# 第3阶段方法修订：尝试计数、DSR/PBO 与 A 的独立性

## 1. 结论

**主要偏差先列：退出/违约与三板回收、实际付息、历史 ST/财务/股本仍缺；容量大量用成交额下界且成交回退开盘；A 候选余额与来源债底的公开时点未知。行业只有 2026-11-25 快照，倒填有前视与幸存偏差；因此所有结果是不含票息的本地价格路径条件模拟。** 控制双低后仍有正的截面关联，但不能据此确认可投资独立 alpha。 不能把 A 的较高全期收益等同于分散风险；逐券与逐月回撤归因见下。
5日partial RankIC全期 0.0406，
HAC(5)t=7.05，
正IC分段数 3/3；
A的四个主版本对dl50月度全期增量截距最大 |HAC t|=1.37。
因此回答是：**存在双低得分之外的截面统计信息，但目前没有稳定可投资独立增量的证据**；样本内IC也可能吸收遗漏信用/条款风险。
A20周/月主回撤均到2024-06-24触底，峰值分别在2022-08/2022-01；五只重点信用券占负贡献绝对和约10%/14%，
其余亏损分布在多券及多个阶段，不能把深回撤全归于五券，也不能把其余未知信用标签说成无信用风险。
旧 1,876 是运行记录上界，不是独立策略数。原第1—3阶段去重选择数 **27**，相关聚类 **N_eff=14**；
连同本批次可投资新选择为 **43**，**N_eff=14**。另有3个行业事件信号定义没有独立日净值，单列而不伪造可聚类路径。
DSR 为 iid 近似、聚类为全样本诊断，均不能认证样本外显著性。

### 一眼可读的收益汇总表

| 策略                 | ALL年化   | S1年化   | S2年化   | S3年化   | 全期最大回撤   |   夏普 | 全期累计收益   |
|:---------------------|:----------|:---------|:---------|:---------|:---------------|-------:|:---------------|
| index000832          | 4.43%     | 7.47%    | -5.59%   | 7.14%    | -16.99%        | 0.4791 | 32.54%         |
| equal_weekly_clean   | 9.57%     | 20.97%   | -7.17%   | 8.86%    | -22.80%        | 0.7436 | 81.04%         |
| dl50_monthly_clean   | 15.12%    | 27.43%   | -3.02%   | 14.42%   | -19.56%        | 1.1192 | 149.47%        |
| a50_weekly_lag20     | 16.03%    | 33.96%   | -6.67%   | 13.56%   | -28.67%        | 1.0401 | 162.54%        |
| a20_weekly_no_size   | 15.05%    | 31.33%   | -12.88%  | 17.42%   | -41.96%        | 0.8738 | 148.42%        |
| blend50_monthly      | 14.08%    | 26.40%   | -4.84%   | 13.86%   | -19.72%        | 1.0883 | 135.14%        |
| a20_monthly_lag20    | 16.65%    | 33.25%   | -5.42%   | 14.82%   | -33.91%        | 0.9546 | 171.71%        |
| a50_weekly_no_size   | 14.37%    | 31.22%   | -9.92%   | 13.83%   | -28.62%        | 0.9930 | 139.08%        |
| blend50_weekly       | 14.65%    | 29.38%   | -4.32%   | 12.46%   | -17.49%        | 1.1080 | 142.96%        |
| a50_monthly_no_size  | 14.55%    | 28.20%   | -6.22%   | 14.37%   | -24.95%        | 1.0436 | 141.55%        |
| a50_monthly_lag20    | 15.49%    | 29.18%   | -5.07%   | 15.13%   | -24.69%        | 1.0516 | 154.67%        |
| a20_weekly_cost10    | 13.80%    | 31.22%   | -13.01%  | 14.50%   | -43.04%        | 0.7614 | 131.48%        |
| blend20_weekly       | 10.24%    | 25.77%   | -9.89%   | 8.20%    | -30.04%        | 0.7364 | 88.33%         |
| a20_weekly_inclusive | 16.31%    | 34.29%   | -11.32%  | 17.04%   | -40.76%        | 0.8742 | 166.71%        |
| a20_weekly_spread3   | 14.73%    | 32.25%   | -12.34%  | 15.50%   | -42.27%        | 0.8032 | 144.03%        |
| blend20_monthly      | 12.88%    | 20.63%   | -8.81%   | 18.49%   | -28.95%        | 0.9459 | 119.52%        |
| a20_weekly_lag20     | 17.04%    | 38.97%   | -14.30%  | 17.15%   | -44.13%        | 0.9140 | 177.74%        |
| a20_monthly_no_size  | 14.49%    | 29.60%   | -10.43%  | 15.80%   | -39.85%        | 0.8924 | 140.72%        |
| a20_weekly_main      | 16.17%    | 34.11%   | -11.35%  | 16.87%   | -41.08%        | 0.8671 | 164.67%        |
| a20_monthly_main     | 16.13%    | 30.95%   | -4.72%   | 15.02%   | -33.44%        | 0.9127 | 164.06%        |
| a50_weekly_main      | 15.94%    | 34.06%   | -6.48%   | 13.14%   | -28.35%        | 1.0276 | 161.18%        |
| a50_monthly_main     | 15.42%    | 29.82%   | -5.75%   | 14.85%   | -25.34%        | 1.0477 | 153.66%        |

## 2. 数据版本和样本覆盖率

核心输入 `ec00bb7eca50db4aa6df3920896e7b5ecfedef54f11d4d1c88b9e406e1d23b49`；面板 SHA256 `5e1fe376a78fd2cb2dfdf5c867c76f4ea9e608c8d4f7afece4f43be549b5986e`；代码 `a54fa4de9f840f597e109d6e0bebb14c3df67e7925663cb4ec1e4ded54b3fa36`。
批次 `20261128T020627_c25d7e`，基准 `20261128T020319_f44f01`，A/C `20261128T020533_0fd703`。固定窗口 2020-01-02—2026-09-30；所有产物位于 `output/runs/20261128T020627_c25d7e/`。额外行业源 SHA256 见 revision_input_manifest.json；核心输入清单完整归档，运行前后验证原始字节未变。
A 控制检验仍需60日完整正股波动预热。逐日有效截面数/缺开盘比例沿用 factor_panel 与原A报告；本次 partial_ic_daily 明确保留 n。
所有可投资的现有执行/质量压力版本也重算 DSR，见 revised_dsr.csv；压力版本不增加选择 N。原阶段2只做归因，没有新增策略。

## 3. 分段结果表

| strategy         | segment   | annual_return   | volatility   |   sharpe | max_drawdown   |   turnover | unfilled_ratio   |
|:-----------------|:----------|:----------------|:-------------|---------:|:---------------|-----------:|:-----------------|
| blend50_monthly  | ALL       | 14.08%          | 12.86%       |   1.0883 | -19.72%        |     8.0305 | 0.96%            |
| blend50_monthly  | S1        | 26.40%          | 14.02%       |   1.7412 | -18.26%        |     7.8173 | 0.56%            |
| blend50_monthly  | S2        | -4.84%          | 8.62%        |  -0.5332 | -11.33%        |     7.0738 | 1.02%            |
| blend50_monthly  | S3        | 13.86%          | 13.53%       |   1.0274 | -12.77%        |     8.7274 | 1.19%            |
| blend50_weekly   | ALL       | 14.65%          | 13.12%       |   1.1080 | -17.49%        |    18.8754 | 0.66%            |
| blend50_weekly   | S1        | 29.38%          | 13.63%       |   1.9585 | -15.70%        |    20.1660 | 0.44%            |
| blend50_weekly   | S2        | -4.32%          | 8.88%        |  -0.4525 | -10.55%        |    16.2522 | 0.72%            |
| blend50_weekly   | S3        | 12.46%          | 14.38%       |   0.8885 | -12.94%        |    19.0291 | 0.78%            |
| blend20_weekly   | ALL       | 10.24%          | 14.70%       |   0.7364 | -30.04%        |    24.7727 | 1.32%            |
| blend20_weekly   | S1        | 25.77%          | 14.94%       |   1.6092 | -18.75%        |    26.7849 | 0.60%            |
| blend20_weekly   | S2        | -9.89%          | 9.10%        |  -1.0983 | -17.32%        |    22.7819 | 1.96%            |
| blend20_weekly   | S3        | 8.20%           | 16.67%       |   0.5558 | -18.56%        |    23.9217 | 1.65%            |
| blend20_monthly  | ALL       | 12.88%          | 13.81%       |   0.9459 | -28.95%        |    10.2111 | 1.85%            |
| blend20_monthly  | S1        | 20.63%          | 14.60%       |   1.3577 | -20.56%        |     9.3173 | 1.41%            |
| blend20_monthly  | S2        | -8.81%          | 8.81%        |  -1.0030 | -18.35%        |     9.7772 | 1.83%            |
| blend20_monthly  | S3        | 18.49%          | 15.09%       |   1.1997 | -15.48%        |    11.2738 | 2.16%            |
| a20_weekly_main  | ALL       | 16.17%          | 19.45%       |   0.8671 | -41.08%        |    26.4324 | 1.43%            |
| a20_weekly_main  | S1        | 34.11%          | 20.61%       |   1.5258 | -18.86%        |    27.7653 | 0.44%            |
| a20_weekly_main  | S2        | -11.35%         | 13.07%       |  -0.8566 | -20.90%        |    23.9426 | 1.32%            |
| a20_weekly_main  | S3        | 16.87%          | 21.00%       |   0.8468 | -28.76%        |    26.4770 | 2.16%            |
| a20_monthly_main | ALL       | 16.13%          | 18.19%       |   0.9127 | -33.44%        |    10.6931 | 1.78%            |
| a20_monthly_main | S1        | 30.95%          | 19.44%       |   1.4832 | -24.87%        |     9.8270 | 1.47%            |
| a20_monthly_main | S2        | -4.72%          | 11.84%       |  -0.3493 | -12.43%        |    10.4943 | 1.63%            |
| a20_monthly_main | S3        | 15.02%          | 19.62%       |   0.8107 | -28.10%        |    11.6079 | 2.03%            |
| a50_weekly_main  | ALL       | 15.94%          | 15.57%       |   1.0276 | -28.35%        |    20.1945 | 0.82%            |
| a50_weekly_main  | S1        | 34.06%          | 16.78%       |   1.8307 | -15.99%        |    21.1182 | 0.38%            |
| a50_weekly_main  | S2        | -6.48%          | 10.53%       |  -0.5840 | -13.63%        |    18.8515 | 0.67%            |
| a50_weekly_main  | S3        | 13.14%          | 16.51%       |   0.8298 | -20.24%        |    20.0267 | 1.19%            |
| a50_monthly_main | ALL       | 15.42%          | 14.72%       |   1.0477 | -25.34%        |     8.8992 | 0.85%            |
| a50_monthly_main | S1        | 29.82%          | 15.91%       |   1.7208 | -18.71%        |     8.2040 | 0.64%            |
| a50_monthly_main | S2        | -5.75%          | 9.71%        |  -0.5616 | -12.38%        |     8.6721 | 0.98%            |
| a50_monthly_main | S3        | 14.85%          | 15.66%       |   0.9621 | -18.26%        |     9.6685 | 0.91%            |

### A 与双低持券重合：每次 A 决策对比截至该日最近的双低决策

| strategy         | reference          | segment   | mean_jaccard   | median_jaccard   |   decisions |
|:-----------------|:-------------------|:----------|:---------------|:-----------------|------------:|
| a20_monthly_main | dl20_monthly_clean | ALL       | 20.90%         | 17.65%           |          81 |
| a20_monthly_main | dl50_monthly_clean | ALL       | 15.54%         | 14.75%           |          81 |
| a20_weekly_main  | dl20_weekly_clean  | ALL       | 21.31%         | 17.65%           |         346 |
| a20_weekly_main  | dl50_monthly_clean | ALL       | 14.08%         | 12.90%           |         346 |
| a50_monthly_main | dl50_monthly_clean | ALL       | 26.15%         | 25.00%           |          81 |
| a50_weekly_main  | dl50_monthly_clean | ALL       | 23.84%         | 23.46%           |         346 |
| a50_weekly_main  | dl50_weekly_clean  | ALL       | 26.58%         | 26.58%           |         346 |
| a20_monthly_main | dl20_monthly_clean | S1        | 10.60%         | 11.11%           |          32 |
| a20_monthly_main | dl50_monthly_clean | S1        | 11.32%         | 12.90%           |          32 |
| a20_weekly_main  | dl20_weekly_clean  | S1        | 10.37%         | 11.11%           |         134 |
| a20_weekly_main  | dl50_monthly_clean | S1        | 10.78%         | 11.11%           |         134 |
| a50_monthly_main | dl50_monthly_clean | S1        | 19.77%         | 19.76%           |          32 |
| a50_weekly_main  | dl50_monthly_clean | S1        | 19.17%         | 20.48%           |         134 |
| a50_weekly_main  | dl50_weekly_clean  | S1        | 20.52%         | 21.95%           |         134 |
| a20_monthly_main | dl20_monthly_clean | S2        | 23.01%         | 21.21%           |          17 |
| a20_monthly_main | dl50_monthly_clean | S2        | 17.01%         | 14.75%           |          17 |
| a20_weekly_main  | dl20_weekly_clean  | S2        | 23.09%         | 21.21%           |          71 |
| a20_weekly_main  | dl50_monthly_clean | S2        | 14.73%         | 12.90%           |          71 |
| a50_monthly_main | dl50_monthly_clean | S2        | 26.18%         | 23.46%           |          17 |
| a50_weekly_main  | dl50_monthly_clean | S2        | 23.40%         | 21.95%           |          71 |
| a50_weekly_main  | dl50_weekly_clean  | S2        | 26.10%         | 23.46%           |          71 |
| a20_monthly_main | dl20_monthly_clean | S3        | 30.09%         | 31.18%           |          32 |
| a20_monthly_main | dl50_monthly_clean | S3        | 18.97%         | 20.69%           |          32 |
| a20_weekly_main  | dl20_weekly_clean  | S3        | 30.80%         | 29.03%           |         141 |
| a20_weekly_main  | dl50_monthly_clean | S3        | 16.88%         | 16.67%           |         141 |
| a50_monthly_main | dl50_monthly_clean | S3        | 32.51%         | 33.33%           |          32 |
| a50_weekly_main  | dl50_monthly_clean | S3        | 28.50%         | 28.21%           |         141 |
| a50_weekly_main  | dl50_weekly_clean  | S3        | 32.59%         | 31.58%           |         141 |

完整逐期 Jaccard、两侧数量与交集见 a_dl_jaccard.csv；A 预热期空集也保留，汇总不以未来收益筛选。

## 4. 归因与方法

### 双向日收益回归

超额基准统一为可投资等权；A_on_DL 为 `(A−等权)=alpha+beta×(DL−等权)+误差`，反向交换。
使用 HAC(5)，截距的年化是算术年化，非可交易 CAGR；收益相关性使用两组合绝对日收益。每日截距未校正多重检验。

| strategy         | reference          | segment   | direction   | term             |    beta |       t |     r2 |   return_correlation | contribution_annual   |
|:-----------------|:-------------------|:----------|:------------|:-----------------|--------:|--------:|-------:|---------------------:|:----------------------|
| a20_weekly_main  | dl50_monthly_clean | ALL       | A_on_DL     | alpha            |  0.0002 |  0.8780 | 0.0548 |               0.7025 | 4.50%                 |
| a20_weekly_main  | dl50_monthly_clean | ALL       | A_on_DL     | reference_excess |  0.4668 |  2.8358 | 0.0548 |               0.7025 | 2.30%                 |
| a20_weekly_main  | dl50_monthly_clean | ALL       | DL_on_A     | alpha            |  0.0002 |  1.6031 | 0.0548 |               0.7025 | 4.12%                 |
| a20_weekly_main  | dl50_monthly_clean | ALL       | DL_on_A     | reference_excess |  0.1174 |  3.6439 | 0.0548 |               0.7025 | 0.80%                 |
| a20_weekly_main  | dl50_monthly_clean | S1        | A_on_DL     | alpha            |  0.0004 |  1.0411 | 0.0379 |               0.6471 | 9.28%                 |
| a20_weekly_main  | dl50_monthly_clean | S1        | A_on_DL     | reference_excess |  0.3811 |  1.2916 | 0.0379 |               0.6471 | 2.04%                 |
| a20_weekly_main  | dl50_monthly_clean | S1        | DL_on_A     | alpha            |  0.0002 |  0.8880 | 0.0379 |               0.6471 | 4.22%                 |
| a20_weekly_main  | dl50_monthly_clean | S1        | DL_on_A     | reference_excess |  0.0995 |  1.6313 | 0.0379 |               0.6471 | 1.13%                 |
| a20_weekly_main  | dl50_monthly_clean | S2        | A_on_DL     | alpha            | -0.0002 | -0.6348 | 0.0011 |               0.6497 | -4.47%                |
| a20_weekly_main  | dl50_monthly_clean | S2        | A_on_DL     | reference_excess |  0.0619 |  0.4497 | 0.0011 |               0.6497 | 0.26%                 |
| a20_weekly_main  | dl50_monthly_clean | S2        | DL_on_A     | alpha            |  0.0002 |  1.0223 | 0.0011 |               0.6497 | 4.32%                 |
| a20_weekly_main  | dl50_monthly_clean | S2        | DL_on_A     | reference_excess |  0.0173 |  0.4448 | 0.0011 |               0.6497 | -0.07%                |
| a20_weekly_main  | dl50_monthly_clean | S3        | A_on_DL     | alpha            |  0.0002 |  0.5812 | 0.1062 |               0.7774 | 5.02%                 |
| a20_weekly_main  | dl50_monthly_clean | S3        | A_on_DL     | reference_excess |  0.6715 |  3.6031 | 0.1062 |               0.7774 | 3.27%                 |
| a20_weekly_main  | dl50_monthly_clean | S3        | DL_on_A     | alpha            |  0.0001 |  0.9146 | 0.1062 |               0.7774 | 3.56%                 |
| a20_weekly_main  | dl50_monthly_clean | S3        | DL_on_A     | reference_excess |  0.1582 |  4.2879 | 0.1062 |               0.7774 | 1.31%                 |
| a20_monthly_main | dl50_monthly_clean | ALL       | A_on_DL     | alpha            |  0.0001 |  0.7408 | 0.0990 |               0.7033 | 3.54%                 |
| a20_monthly_main | dl50_monthly_clean | ALL       | A_on_DL     | reference_excess |  0.6093 |  4.1609 | 0.0990 |               0.7033 | 3.00%                 |
| a20_monthly_main | dl50_monthly_clean | ALL       | DL_on_A     | alpha            |  0.0002 |  1.5657 | 0.0990 |               0.7033 | 3.86%                 |
| a20_monthly_main | dl50_monthly_clean | ALL       | DL_on_A     | reference_excess |  0.1625 |  5.6887 | 0.0990 |               0.7033 | 1.06%                 |
| a20_monthly_main | dl50_monthly_clean | S1        | A_on_DL     | alpha            |  0.0003 |  0.7663 | 0.0497 |               0.6345 | 6.43%                 |
| a20_monthly_main | dl50_monthly_clean | S1        | A_on_DL     | reference_excess |  0.4273 |  1.6288 | 0.0497 |               0.6345 | 2.28%                 |
| a20_monthly_main | dl50_monthly_clean | S1        | DL_on_A     | alpha            |  0.0002 |  0.9341 | 0.0497 |               0.6345 | 4.33%                 |
| a20_monthly_main | dl50_monthly_clean | S1        | DL_on_A     | reference_excess |  0.1163 |  2.0167 | 0.0497 |               0.6345 | 1.01%                 |
| a20_monthly_main | dl50_monthly_clean | S2        | A_on_DL     | alpha            |  0.0001 |  0.2214 | 0.0378 |               0.6661 | 1.38%                 |
| a20_monthly_main | dl50_monthly_clean | S2        | A_on_DL     | reference_excess |  0.3483 |  2.7369 | 0.0378 |               0.6661 | 1.48%                 |
| a20_monthly_main | dl50_monthly_clean | S2        | DL_on_A     | alpha            |  0.0002 |  0.9744 | 0.0378 |               0.6661 | 3.94%                 |
| a20_monthly_main | dl50_monthly_clean | S2        | DL_on_A     | reference_excess |  0.1087 |  3.0312 | 0.0378 |               0.6661 | 0.31%                 |
| a20_monthly_main | dl50_monthly_clean | S3        | A_on_DL     | alpha            |  0.0001 |  0.2554 | 0.2026 |               0.7894 | 2.04%                 |
| a20_monthly_main | dl50_monthly_clean | S3        | A_on_DL     | reference_excess |  0.8977 |  5.3842 | 0.2026 |               0.7894 | 4.37%                 |
| a20_monthly_main | dl50_monthly_clean | S3        | DL_on_A     | alpha            |  0.0001 |  0.9292 | 0.2026 |               0.7894 | 3.42%                 |
| a20_monthly_main | dl50_monthly_clean | S3        | DL_on_A     | reference_excess |  0.2257 |  8.6854 | 0.2026 |               0.7894 | 1.45%                 |
| a50_weekly_main  | dl50_monthly_clean | ALL       | A_on_DL     | alpha            |  0.0002 |  1.3686 | 0.0839 |               0.7995 | 4.14%                 |
| a50_weekly_main  | dl50_monthly_clean | ALL       | A_on_DL     | reference_excess |  0.3656 |  3.7745 | 0.0839 |               0.7995 | 1.80%                 |
| a50_weekly_main  | dl50_monthly_clean | ALL       | DL_on_A     | alpha            |  0.0001 |  1.4186 | 0.0839 |               0.7995 | 3.56%                 |
| a50_weekly_main  | dl50_monthly_clean | ALL       | DL_on_A     | reference_excess |  0.2294 |  3.7901 | 0.0839 |               0.7995 | 1.36%                 |
| a50_weekly_main  | dl50_monthly_clean | S1        | A_on_DL     | alpha            |  0.0004 |  1.6171 | 0.0358 |               0.7219 | 9.21%                 |
| a50_weekly_main  | dl50_monthly_clean | S1        | A_on_DL     | reference_excess |  0.2606 |  1.4341 | 0.0358 |               0.7219 | 1.39%                 |
| a50_weekly_main  | dl50_monthly_clean | S1        | DL_on_A     | alpha            |  0.0002 |  0.8230 | 0.0358 |               0.7219 | 3.89%                 |
| a50_weekly_main  | dl50_monthly_clean | S1        | DL_on_A     | reference_excess |  0.1374 |  1.4631 | 0.0358 |               0.7219 | 1.46%                 |
| a50_weekly_main  | dl50_monthly_clean | S2        | A_on_DL     | alpha            |  0.0000 |  0.0936 | 0.0148 |               0.8057 | 0.33%                 |
| a50_weekly_main  | dl50_monthly_clean | S2        | A_on_DL     | reference_excess |  0.1217 |  1.7917 | 0.0148 |               0.8057 | 0.52%                 |
| a50_weekly_main  | dl50_monthly_clean | S2        | DL_on_A     | alpha            |  0.0002 |  1.0014 | 0.0148 |               0.8057 | 4.15%                 |
| a50_weekly_main  | dl50_monthly_clean | S2        | DL_on_A     | reference_excess |  0.1218 |  1.7771 | 0.0148 |               0.8057 | 0.10%                 |
| a50_weekly_main  | dl50_monthly_clean | S3        | A_on_DL     | alpha            |  0.0001 |  0.3229 | 0.2256 |               0.8890 | 1.51%                 |
| a50_weekly_main  | dl50_monthly_clean | S3        | A_on_DL     | reference_excess |  0.5548 |  6.9015 | 0.2256 |               0.8890 | 2.70%                 |
| a50_weekly_main  | dl50_monthly_clean | S3        | DL_on_A     | alpha            |  0.0001 |  0.8668 | 0.2256 |               0.8890 | 3.16%                 |
| a50_weekly_main  | dl50_monthly_clean | S3        | DL_on_A     | reference_excess |  0.4066 |  7.0206 | 0.2256 |               0.8890 | 1.71%                 |
| a50_monthly_main | dl50_monthly_clean | ALL       | A_on_DL     | alpha            |  0.0001 |  1.0586 | 0.1505 |               0.8129 | 2.97%                 |
| a50_monthly_main | dl50_monthly_clean | ALL       | A_on_DL     | reference_excess |  0.4849 |  5.2606 | 0.1505 |               0.8129 | 2.39%                 |
| a50_monthly_main | dl50_monthly_clean | ALL       | DL_on_A     | alpha            |  0.0001 |  1.3793 | 0.1505 |               0.8129 | 3.26%                 |
| a50_monthly_main | dl50_monthly_clean | ALL       | DL_on_A     | reference_excess |  0.3104 |  4.7744 | 0.1505 |               0.8129 | 1.66%                 |
| a50_monthly_main | dl50_monthly_clean | S1        | A_on_DL     | alpha            |  0.0002 |  0.9911 | 0.0592 |               0.7218 | 5.45%                 |
| a50_monthly_main | dl50_monthly_clean | S1        | A_on_DL     | reference_excess |  0.3359 |  1.9636 | 0.0592 |               0.7218 | 1.79%                 |
| a50_monthly_main | dl50_monthly_clean | S1        | DL_on_A     | alpha            |  0.0002 |  0.8846 | 0.0592 |               0.7218 | 4.07%                 |
| a50_monthly_main | dl50_monthly_clean | S1        | DL_on_A     | reference_excess |  0.1764 |  1.9163 | 0.0592 |               0.7218 | 1.28%                 |
| a50_monthly_main | dl50_monthly_clean | S2        | A_on_DL     | alpha            |  0.0000 |  0.0570 | 0.1027 |               0.8252 | 0.18%                 |
| a50_monthly_main | dl50_monthly_clean | S2        | A_on_DL     | reference_excess |  0.3188 |  4.9736 | 0.1027 |               0.8252 | 1.35%                 |
| a50_monthly_main | dl50_monthly_clean | S2        | DL_on_A     | alpha            |  0.0001 |  1.0166 | 0.1027 |               0.8252 | 3.75%                 |
| a50_monthly_main | dl50_monthly_clean | S2        | DL_on_A     | reference_excess |  0.3223 |  5.5028 | 0.1027 |               0.8252 | 0.50%                 |
| a50_monthly_main | dl50_monthly_clean | S3        | A_on_DL     | alpha            |  0.0001 |  0.5123 | 0.3931 |               0.9160 | 2.12%                 |
| a50_monthly_main | dl50_monthly_clean | S3        | A_on_DL     | reference_excess |  0.7094 | 10.4619 | 0.3931 |               0.9160 | 3.46%                 |
| a50_monthly_main | dl50_monthly_clean | S3        | DL_on_A     | alpha            |  0.0001 |  0.5300 | 0.3931 |               0.9160 | 1.78%                 |
| a50_monthly_main | dl50_monthly_clean | S3        | DL_on_A     | reference_excess |  0.5541 | 11.9023 | 0.3931 |               0.9160 | 3.09%                 |

同 TopN/同频率的双低对照和全部回归也在 a_dl_regressions.csv；反向显著不构成方向因果。

### 控制双低得分后的截面信息

双低百分位的一、二、三次项及五组固定效应同时残差化 A 秩与未来收益秩，计算 partial RankIC；
另在双低五分组内计算 A 的 IC，并先按双低再按 A 五分组，报告低残差端减高残差端的远期收益差。
收益为 T+1 开盘至 T+h 收盘，未买到留现金，退出后缺末价冻结；重叠收益的均值检验 HAC(h)。
不是将未来收益用于拟合信号；这一回归仅为事后检验。

| segment   |   horizon |   days | partial_rank_ic   |   partial_rank_ic_hac_t | within_dl_ic   |   within_dl_ic_hac_t | double_sort_spread   |   double_sort_spread_hac_t |
|:----------|----------:|-------:|:------------------|------------------------:|:---------------|---------------------:|:---------------------|---------------------------:|
| ALL       |         5 |   1571 | 4.06%             |                  7.0537 | 3.96%          |               6.8656 | 0.40%                |                     6.2873 |
| ALL       |        20 |   1556 | 6.42%             |                  5.3660 | 6.38%          |               5.2185 | 1.14%                |                     4.9001 |
| S1        |         5 |    564 | 3.56%             |                  3.7547 | 3.68%          |               3.8655 | 0.57%                |                     4.3207 |
| S1        |        20 |    564 | 5.37%             |                  2.7152 | 5.34%          |               2.7305 | 1.68%                |                     4.0434 |
| S2        |         5 |    346 | 3.86%             |                  4.5122 | 4.08%          |               4.7810 | 0.27%                |                     3.7769 |
| S2        |        20 |    346 | 6.90%             |                  4.3951 | 7.38%          |               4.3758 | 0.92%                |                     4.2782 |
| S3        |         5 |    661 | 4.59%             |                  4.5735 | 4.13%          |               4.1049 | 0.31%                |                     3.5045 |
| S3        |        20 |    646 | 7.08%             |                  3.3015 | 6.76%          |               3.0504 | 0.78%                |                     1.9904 |

### A 深回撤来自哪里

| strategy         | peak_date   | first_loss_date   | trough_date   | max_drawdown   | focus_credit_negative_contribution   | all_negative_contribution   | focus_fraction_of_negative   | other_credit_events_unknown   |
|:-----------------|:------------|:------------------|:--------------|:---------------|:-------------------------------------|:----------------------------|:-----------------------------|:------------------------------|
| a20_weekly_main  | 2022-08-18  | 2022-08-19        | 2024-06-24    | -41.08%        | -6.88%                               | -69.27%                     | 9.94%                        | True                          |
| a20_monthly_main | 2022-01-04  | 2022-01-05        | 2024-06-24    | -33.44%        | -10.03%                              | -70.76%                     | 14.18%                       | True                          |
| a50_weekly_main  | 2022-08-17  | 2022-08-18        | 2024-06-24    | -28.35%        | -3.42%                               | -47.01%                     | 7.27%                        | True                          |
| a50_monthly_main | 2022-08-17  | 2022-08-18        | 2024-06-24    | -25.34%        | -3.60%                               | -42.59%                     | 8.46%                        | True                          |

|   bond_code | drawdown_contribution   | name     | focus_credit_event   | strategy         |
|------------:|:------------------------|:---------|:---------------------|:-----------------|
|      128085 | -2.42%                  | 鸿达转债 | True                 | a20_weekly_main  |
|      110072 | -2.35%                  | 广汇转债 | True                 | a20_weekly_main  |
|      127033 | -2.25%                  | 中装转2  | False                | a20_weekly_main  |
|      110092 | -2.13%                  | 三房转债 | False                | a20_weekly_main  |
|      128100 | -2.11%                  | 搜特转债 | True                 | a20_weekly_main  |
|      128100 | -4.97%                  | 搜特转债 | True                 | a20_monthly_main |
|      123012 | -3.23%                  | 万顺转债 | False                | a20_monthly_main |
|      110072 | -2.59%                  | 广汇转债 | True                 | a20_monthly_main |
|      110092 | -2.57%                  | 三房转债 | False                | a20_monthly_main |
|      128044 | -2.56%                  | 岭南转债 | False                | a20_monthly_main |
|      128085 | -1.27%                  | 鸿达转债 | True                 | a50_weekly_main  |
|      110092 | -1.17%                  | 三房转债 | False                | a50_weekly_main  |
|      128044 | -1.13%                  | 岭南转债 | False                | a50_weekly_main  |
|      110072 | -1.07%                  | 广汇转债 | True                 | a50_weekly_main  |
|      123156 | -1.02%                  | 博汇转债 | False                | a50_weekly_main  |
|      128100 | -1.80%                  | 搜特转债 | True                 | a50_monthly_main |
|      123012 | -1.39%                  | 万顺转债 | False                | a50_monthly_main |
|      110092 | -1.20%                  | 三房转债 | False                | a50_monthly_main |
|      128044 | -1.16%                  | 岭南转债 | False                | a50_monthly_main |
|      127047 | -1.03%                  | 帝欧转债 | False                | a50_monthly_main |

| date    | drawdown_contribution   | strategy         |
|:--------|:------------------------|:-----------------|
| 2024-06 | -18.43%                 | a20_monthly_main |
| 2024-06 | -17.50%                 | a20_weekly_main  |
| 2024-06 | -14.64%                 | a50_weekly_main  |
| 2024-06 | -13.43%                 | a50_monthly_main |
| 2024-01 | -8.55%                  | a20_monthly_main |
| 2024-01 | -8.48%                  | a20_weekly_main  |
| 2024-01 | -8.01%                  | a50_weekly_main  |
| 2024-01 | -7.54%                  | a50_monthly_main |
| 2022-08 | -7.44%                  | a20_weekly_main  |
| 2022-08 | -7.17%                  | a50_weekly_main  |
| 2022-01 | -7.04%                  | a20_monthly_main |
| 2023-05 | -4.93%                  | a20_monthly_main |

逐券金额账本包含日内交易修正和实际成本，加总精确等于峰至谷回撤；全20券见 a_drawdown_bonds.csv。
“信用事件”只标五只已指定重点券，其余券缺完整信用标签，**不能将未命中重点券说成没有信用风险**。
focus_fraction 分母为所有负贡献绝对值，避免用净回撤分母把对冲收益掩盖。

### 选择尝试计数

| category                      |   started |   selection_first |
|:------------------------------|----------:|------------------:|
| diagnostic_or_pipeline        |       481 |                 0 |
| failed_or_incomplete          |       162 |                 0 |
| nuisance_sensitivity          |       802 |                 0 |
| random_benchmark              |       936 |                 0 |
| self_check_or_noninvestable   |        64 |                 0 |
| strategy_selection            |       265 |                43 |
| strategy_selection_definition |        12 |                 3 |

以 Spec 默认值补齐历史字段，只哈希信号、TopN、频率、合成/风险/仓位规则与退出政策；执行成本、资本、质量等干扰参数不进入选择键，历史主模型变更不重复计数。
自检、随机基准、成本/容量/质量/成交/陈旧估值/债底敏感性、诊断、流水线及失败/不完整批次单列不计 N；相同配置不同代码/数据版本重跑不加 N。
历史日志不改写，attempt_census.csv 保留每次开始、类别、配置键、是否重复；选取同配置最新完成批次的日净收益。

相关距离 `sqrt((1-rho)/2)`，average-linkage，k=2…N−1 中平均轮廓系数最高者；单元素簇轮廓为0，相同路径可回退1簇。
簇内日收益等权形成簇代表；N_eff=簇数，簇代表日 Sharpe 的样本方差用于预期最大 Sharpe，
再用偏度/非超额峰度修正的概率 Sharpe 公式计算 DSR。选择k不看收益高低。配置相关性与聚类误差会影响估计。
聚类诊断：silhouette=0.4880，簇间日Sharpe方差=0.00007004。

| strategy           |   DSR_effective_iid |   N_selection |   N_eff |   DSR_legacy_1876 |   DSR_legacy_current |
|:-------------------|--------------------:|--------------:|--------:|------------------:|---------------------:|
| dl50_monthly_clean |              0.9870 |            43 |      14 |            0.0000 |               0.0000 |
| equal_weekly_clean |              0.9013 |            43 |      14 |            0.0000 |               0.0000 |
| index000832        |              0.7351 |            43 |      14 |            0.0000 |               0.0000 |
| blend50_monthly    |              0.9855 |            43 |      14 |            0.0000 |               0.0000 |
| a20_monthly_main   |              0.9635 |            43 |      14 |            0.0000 |               0.0000 |
| blend50_weekly     |              0.9876 |            43 |      14 |            0.0000 |               0.0000 |
| a20_weekly_main    |              0.9540 |            43 |      14 |            0.0000 |               0.0000 |
| blend20_weekly     |              0.9046 |            43 |      14 |            0.0000 |               0.0000 |
| a50_weekly_main    |              0.9806 |            43 |      14 |            0.0000 |               0.0000 |
| blend20_monthly    |              0.9683 |            43 |      14 |            0.0000 |               0.0000 |
| a50_monthly_main   |              0.9825 |            43 |      14 |            0.0000 |               0.0000 |

表中原上界对照仍按旧配方的控制/重复样本 Sharpe 方差计算；legacy_1876 冻结前1876个 started 及其完成记录的原方差，
legacy_current 使用当前所有记录的旧配方方差与started上界。preexisting_revised_dsr.csv 另外保存未加入本批新策略之前的全部第1—3阶段校正值。
selection_clusters.csv/cluster_returns.parquet 可核查每个簇；若把3个无日路径的行业定义都当额外独立试验，应另加3做保守敏感性，不能宣称其已被相关聚类验证。

### PBO 的候选集合

| family                   | candidates                                                                        |   candidates_n |    PBO |   splits |
|:-------------------------|:----------------------------------------------------------------------------------|---------------:|-------:|---------:|
| DL_top_frequency         | dl20_weekly_clean;dl20_monthly_clean;dl50_weekly_clean;dl50_monthly_clean         |              4 | 0.2429 |       70 |
| A_main_top_frequency     | a20_weekly_main;a20_monthly_main;a50_weekly_main;a50_monthly_main                 |              4 | 0.5571 |       70 |
| A_no_size_top_frequency  | a20_weekly_no_size;a20_monthly_no_size;a50_weekly_no_size;a50_monthly_no_size     |              4 | 0.5857 |       70 |
| A_lag20_top_frequency    | a20_weekly_lag20;a20_monthly_lag20;a50_weekly_lag20;a50_monthly_lag20             |              4 | 0.5857 |       70 |
| A_DL_blend_top_frequency | blend20_weekly;blend20_monthly;blend50_weekly;blend50_monthly                     |              4 | 0.7571 |       70 |
| C_original_top_frequency | c_dl20_weekly;c_dl20_monthly;c_dl50_weekly;c_dl50_monthly                         |              4 | 0.1714 |       70 |
| C_light_top_frequency    | c_light_dl20_weekly;c_light_dl20_monthly;c_light_dl50_weekly;c_light_dl50_monthly |              4 | 0.1714 |       70 |
| C_half_top_frequency     | c_half_dl20_weekly;c_half_dl20_monthly;c_half_dl50_weekly;c_half_dl50_monthly     |              4 | 0.2429 |       70 |

每行只比较同一信号定义内 Top20/50 × 周/月四参数；不再把 A 主版、不用规模、滞后20日和合成混成一个“因子A家族”。
CSCV 使用8连续块、两边各剔5日、70个四/四分割。**高 PBO 只说明该家族内参数排名对未来排名没信息，不等于因子无效**；
因子是否有效仍看条件 IC、跨状态增量和可投资净收益。相反低 PBO 也不证明超额为正。

## 5. 敏感性测试

A 无规模/滞后20日、成本10bp/价差×3、inclusive 的旧净值均参与 revised_dsr.csv；原始定义不变。
新聚类的 N_eff 依赖距离、候选网格与簇代表选择，是方法诊断而非 IID 事实；主版穷举所有有效簇数，不用收益挑簇数。
簇数搜索上限6/12/20以及3个行业定义按额外独立试验处理的敏感性见 cluster_dsr_sensitivity.csv。
现金、温度口径与删除2024低点、C轻过滤等新敏感性见另三份报告，不以最高收益决定主版本。

## 6. 本次新增的尝试次数

全部登记于执行前。A 4个原配置重放不增加选择N；新C8个、温度8个主配置，其他均为压力或现金敏感性；
行业3个先验信号定义单列，证据门槛通过才产生持有期策略网格。累计数以 attempt_census.csv 为准，不再使用 started 总数作 N。

## 7. 未解决的问题

DSR未修正日收益自相关，聚类全样本与候选网格选择仍有估计误差；候选余额和行业快照的时点问题尚未解决。
P1-14历史行业及编码字典、P1-15可成交涨停/竞价事实、P1-08债底计算可知时点仍缺；已有退出/票息请求继续有效。

复现：`cb_research/.venv/bin/python -m cb_research.run --stage all`；同版本已有 A/C 可只跑 `cb_research/.venv/bin/python -m cb_research.run --stage revision`；`cb_research/.venv/bin/python -m pytest cb_research/tests -q`；`cb_research/.venv/bin/python -m cb_research.compare OLD NEW`。本次停止于方法/A/C/两项想法，不做因子 B、D、新式双低或第4阶段。
