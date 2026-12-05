# 第3阶段研究汇总与第4阶段候选清单

## 1. 结论

**主要偏差与数据缺口：违约/退出与三板回收、实际票息、历史ST/财务/股本仍缺；来源 PUREBONDOR/债底与A余额的历史公开时点未认证；正股开盘由分钟汇总得到，复权/首笔时戳未核实；成交额常用容量下界，分钟VWAP集中于2026年近期存续券。以下是不含票息的本地价格路径条件模拟，不能当作实盘或独立样本外认证。** 数据缺口不等待；本次完成新式双低、A池内、B、D和全部第3阶段汇总，未实施第4阶段组合。
是否有效须分清截面统计、跨状态可投资净增量、防御与可成交性，不能把高IC或高DSR单独当alpha。

### 收益汇总

| 策略                          | ALL年化   | S1年化   | S2年化   | S3年化   | 全期最大回撤   |    夏普 | 全期累计收益   |
|:------------------------------|:----------|:---------|:---------|:---------|:---------------|--------:|:---------------|
| index000832                   | 4.43%     | 7.47%    | -5.59%   | 7.14%    | -16.99%        |  0.4791 | 32.54%         |
| equal_weekly_clean            | 9.57%     | 20.97%   | -7.17%   | 8.86%    | -22.80%        |  0.7436 | 81.04%         |
| dl50_monthly_clean            | 15.12%    | 27.43%   | -3.02%   | 14.42%   | -19.56%        |  1.1192 | 149.47%        |
| c_half_dl50_monthly           | 14.55%    | 26.93%   | -2.43%   | 13.10%   | -19.47%        |  1.0965 | 141.56%        |
| a50_monthly_main              | 15.42%    | 29.82%   | -5.75%   | 14.85%   | -25.34%        |  1.0477 | 153.66%        |
| median_dl50_price_fixed_cash0 | 13.10%    | 22.29%   | -0.62%   | 12.42%   | -17.14%        |  1.2523 | 122.39%        |
| ndl_rank50_monthly            | 13.26%    | 25.56%   | -0.15%   | 9.80%    | -15.06%        |  1.0427 | 124.47%        |
| ndl_sum50_monthly             | 13.04%    | 24.54%   | -1.60%   | 10.94%   | -16.34%        |  1.0427 | 121.56%        |
| ap_pool50_monthly             | 13.57%    | 23.43%   | -3.34%   | 14.23%   | -18.67%        |  1.0645 | 128.41%        |
| ap_tilt50_monthly             | 15.17%    | 27.71%   | -4.73%   | 15.37%   | -20.14%        |  1.1059 | 150.17%        |
| b_mom20_pool50_monthly        | 12.78%    | 24.09%   | -3.62%   | 11.88%   | -15.73%        |  0.9573 | 118.26%        |
| b_mom20_filter50_monthly      | 12.46%    | 22.61%   | -2.98%   | 11.98%   | -15.85%        |  1.1771 | 114.33%        |
| b_mom60_pool50_monthly        | 13.16%    | 26.13%   | -3.05%   | 10.77%   | -16.63%        |  0.9688 | 123.15%        |
| b_mom60_filter50_monthly      | 12.26%    | 22.51%   | -1.40%   | 10.65%   | -14.81%        |  1.1534 | 111.87%        |
| b_rev5_pool50_monthly         | 12.80%    | 21.07%   | -5.63%   | 15.82%   | -18.30%        |  1.0099 | 118.60%        |
| b_rev5_filter50_monthly       | 11.23%    | 20.82%   | -3.98%   | 11.11%   | -15.31%        |  1.0974 | 99.56%         |
| b_vol60_pool50_monthly        | 12.20%    | 20.03%   | -0.61%   | 12.18%   | -15.45%        |  1.1427 | 111.17%        |
| b_vol60_filter50_monthly      | 10.74%    | 19.67%   | 0.12%    | 8.52%    | -15.68%        |  1.1063 | 93.91%         |
| b_amount20_pool50_monthly     | 14.15%    | 21.08%   | 1.03%    | 15.08%   | -16.37%        |  1.2094 | 136.07%        |
| b_amount20_filter50_monthly   | 11.72%    | 20.33%   | 0.67%    | 10.01%   | -15.62%        |  1.1513 | 105.39%        |
| d_score_nextopen50            | -20.04%   | -12.47%  | -31.48%  | -20.39%  | -77.58%        | -1.2441 | -76.58%        |
| d_vwap_intraday50             | -3.01%    | 0.00%    | 0.00%    | -7.23%   | -18.10%        | -0.9103 | -18.00%        |

## 2. 数据版本和样本覆盖率

输入 `ec00bb7eca50db4aa6df3920896e7b5ecfedef54f11d4d1c88b9e406e1d23b49`；panel SHA256 `5e1fe376a78fd2cb2dfdf5c867c76f4ea9e608c8d4f7afece4f43be549b5986e`；代码 `3012813c5a38210304aa43e77ca49a3ac36b235c00fb06f982be9b4384450580`。
批次 `20261128T021309_753023`；基准 `20261128T020319_f44f01`；A/C `20261128T020533_0fd703`；方法修订 `20261128T020627_c25d7e`。
固定窗口2020-01-02—2026-09-30，S1至2022-07、S2为2022-08—2023-12、S3自2024-01。原始文件清单与哈希、派生哈希、源码和每项净值/账本随批次冻结；运行前后验证输入字节。
| segment   |   bond_days |   eligible_days | pure_coverage   |   pure_identity_max_error |   pure_repriced_difference_median | b_coverage   | b_vol_coverage   |   d_signal_days |   d_vwap_observed |   d_vwap_eligible | d_vwap_coverage   |   d_no_close_given_signal |
|:----------|------------:|----------------:|:----------------|--------------------------:|----------------------------------:|:-------------|:-----------------|----------------:|------------------:|------------------:|:------------------|--------------------------:|
| ALL       |      681740 |          667768 | 100.00%         |                    0.0000 |                            0.0000 | 96.91%       | 96.91%           |          646066 |             16329 |            232118 | 7.03%             |                         0 |
| S1        |      208719 |          202891 | 100.00%         |                    0.0000 |                            0.0000 | 92.18%       | 92.18%           |          186410 |                 0 |                 0 | NA                |                         0 |
| S2        |      169543 |          166666 | 100.00%         |                    0.0000 |                            0.0000 | 99.24%       | 99.24%           |          165174 |                 0 |                 0 | NA                |                         0 |
| S3        |      303478 |          298211 | 100.00%         |                    0.0000 |                            0.0000 | 98.82%       | 98.82%           |          294482 |             16329 |            232118 | 7.03%             |                         0 |

## 3. 全部因子与想法结论表

| 研究           | 是否有效               | 分段                           | 证据                                       | 推荐用途                    |
|:---------------|:-----------------------|:-------------------------------|:-------------------------------------------|:----------------------------|
| 传统双低       | 条件有效               | S1/S3正收益，S2亏损            | dl50月年化15.12%；PBO见表                  | 选券核心基准                |
| A独立/排名合成 | 截面有效；净增量未证实 | 条件IC三段同正；收益回撤不稳定 | partial IC 0.0406 / t 7.05；独立增量t≤1.37 | 相对价值观察                |
| C信用防御      | 部分防御价值           | 特定信用尾部，非普遍MDD改善    | dl50月半仓MDD约-19.47%；完整误杀率NA       | 风险券半权重/风险预算       |
| 中位数温度     | 未证实择时             | 删除2024低点后全部年化超额负   | 有效独立周期不足；固定版以收益换回撤       | 仓位观察，不自动择时        |
| 板块启动       | 未通过                 | S2失败；0/3先验跨段过门        | 行业快照前视、个股映射另检验               | 放弃当前可交易规则          |
| 新式双低       | 0/16配置通过净增量门槛 | 详见S2/S3回撤/信用暴露         | 债底PIT未认证；DSR/PBO见下                 | 观察，不替代双低            |
| A池内应用      | 0/8配置通过净增量门槛  | 配对增量t和各段见A池内报告     | 2N先筛及1.5/0.5倾斜，无调参                | 观察，不进收益组合          |
| B个股映射      | 0/10配置通过净增量门槛 | 个股5/20日IC与低Delta证伪并列  | 成交额替代换手，partial控制DL/平价/弹性    | 观察，放弃当前增强规则      |
| D跳空消化      | 0/4延迟配置通过        | 同日仅2024-07后且覆盖稀疏      | 不可成交open诊断与VWAP/延迟净收益分离      | 仅观察，时点/分钟补验后再议 |

## 4. 证据强度与第4阶段候选

统一净增量门槛：对dl50月度S1/S2/S3 CAGR差均正、ALL配对日净收益差HAC(5)t>1.96。
这项严于只跑赢000832/等权，但仍不是样本外认证，C作为防御模块不按收益门槛筛掉。

- 传统双低：保留Top20/50×周/月候选网格，dl50月度作为固定比较基准，避免按全期赢家挑参数。
- C半仓风险预算：预先固定三项可观察硬预警；风险券目标减半留现金，作为防御模块，承认完整误杀率未知。

A独立/合成、市场温度、板块启动和D当前不列核心收益来源；B未过门规则不进入组合。
若新式双低或A池内通过，也只能列条件候选，先检查信用/风格和时点局限。此处仅给候选及理由，没有拟合组合权重。

| strategy                      |   DSR_effective_iid |   N_selection |   N_eff |
|:------------------------------|--------------------:|--------------:|--------:|
| ndl_rank50_monthly            |              0.8269 |            83 |       2 |
| ndl_sum50_monthly             |              0.8273 |            83 |       2 |
| ap_pool50_monthly             |              0.8421 |            83 |       2 |
| ap_tilt50_monthly             |              0.8638 |            83 |       2 |
| b_mom20_pool50_monthly        |              0.7659 |            83 |       2 |
| b_mom20_filter50_monthly      |              0.8935 |            83 |       2 |
| b_mom60_pool50_monthly        |              0.7744 |            83 |       2 |
| b_mom60_filter50_monthly      |              0.8826 |            83 |       2 |
| b_rev5_pool50_monthly         |              0.8044 |            83 |       2 |
| b_rev5_filter50_monthly       |              0.8537 |            83 |       2 |
| b_vol60_pool50_monthly        |              0.8836 |            83 |       2 |
| b_vol60_filter50_monthly      |              0.8572 |            83 |       2 |
| b_amount20_pool50_monthly     |              0.9134 |            83 |       2 |
| b_amount20_filter50_monthly   |              0.8811 |            83 |       2 |
| d_score_nextopen50            |              0.0000 |            83 |       2 |
| d_vwap_intraday50             |              0.0003 |            83 |       2 |
| dl50_monthly_clean            |              0.8694 |            83 |       2 |
| c_half_dl50_monthly           |              0.8565 |            83 |       2 |
| a50_monthly_main              |              0.8344 |            83 |       2 |
| median_dl50_price_fixed_cash0 |              0.9298 |            83 |       2 |

| family                      | candidates                                                                                    |   candidates_n |    PBO |   splits |
|:----------------------------|:----------------------------------------------------------------------------------------------|---------------:|-------:|---------:|
| DL_top_frequency            | dl20_weekly_clean;dl20_monthly_clean;dl50_weekly_clean;dl50_monthly_clean                     |              4 | 0.2429 |       70 |
| A_main_top_frequency        | a20_weekly_main;a20_monthly_main;a50_weekly_main;a50_monthly_main                             |              4 | 0.5571 |       70 |
| A_no_size_top_frequency     | a20_weekly_no_size;a20_monthly_no_size;a50_weekly_no_size;a50_monthly_no_size                 |              4 | 0.5857 |       70 |
| A_lag20_top_frequency       | a20_weekly_lag20;a20_monthly_lag20;a50_weekly_lag20;a50_monthly_lag20                         |              4 | 0.5857 |       70 |
| A_DL_blend_top_frequency    | blend20_weekly;blend20_monthly;blend50_weekly;blend50_monthly                                 |              4 | 0.7571 |       70 |
| C_original_top_frequency    | c_dl20_weekly;c_dl20_monthly;c_dl50_weekly;c_dl50_monthly                                     |              4 | 0.1714 |       70 |
| C_light_top_frequency       | c_light_dl20_weekly;c_light_dl20_monthly;c_light_dl50_weekly;c_light_dl50_monthly             |              4 | 0.1714 |       70 |
| C_half_top_frequency        | c_half_dl20_weekly;c_half_dl20_monthly;c_half_dl50_weekly;c_half_dl50_monthly                 |              4 | 0.2429 |       70 |
| ndl_rank_top_frequency      | ndl_rank20_weekly;ndl_rank20_monthly;ndl_rank50_weekly;ndl_rank50_monthly                     |              4 | 0.4857 |       70 |
| ndl_rank_half_top_frequency | ndl_rank20_weekly_half;ndl_rank20_monthly_half;ndl_rank50_weekly_half;ndl_rank50_monthly_half |              4 | 0.4429 |       70 |
| ndl_sum_top_frequency       | ndl_sum20_weekly;ndl_sum20_monthly;ndl_sum50_weekly;ndl_sum50_monthly                         |              4 | 0.5286 |       70 |
| ndl_sum_half_top_frequency  | ndl_sum20_weekly_half;ndl_sum20_monthly_half;ndl_sum50_weekly_half;ndl_sum50_monthly_half     |              4 | 0.5571 |       70 |
| A_pool_top_frequency        | ap_pool20_weekly;ap_pool20_monthly;ap_pool50_weekly;ap_pool50_monthly                         |              4 | 0.9286 |       70 |
| A_tilt_top_frequency        | ap_tilt20_weekly;ap_tilt20_monthly;ap_tilt50_weekly;ap_tilt50_monthly                         |              4 | 0.1143 |       70 |
| d_score_nextopen_top        | d_score_nextopen20;d_score_nextopen50                                                         |              2 | 0.8000 |       70 |
| d_up_score_nextopen_top     | d_up_score_nextopen20;d_up_score_nextopen50                                                   |              2 | 0.0286 |       70 |
| D_vwap_top                  | d_vwap_intraday20;d_vwap_intraday50                                                           |              2 | 0.5429 |       70 |

聚类从前批N_eff=14变为2；簇大小{'0': 81, '1': 2}。稀疏同日D的历史零段与候选集变化会主导轮廓系数，N_eff降低不代表证据增强。共同支持期与排除稀疏D的计算仅为方法敏感性，不删除失败选择或替换主计数。

| sample                | strategy               |   N_selection |   N_eff |   silhouette |   cluster_daily_sharpe_variance |   days |   DSR_iid |
|:----------------------|:-----------------------|--------------:|--------:|-------------:|--------------------------------:|-------:|----------:|
| full_calendar         | dl50_monthly_clean     |            83 |       2 |       0.5681 |                          0.0066 |   1636 |    0.8694 |
| full_calendar         | ndl_rank50_monthly     |            83 |       2 |       0.5681 |                          0.0066 |   1636 |    0.8269 |
| full_calendar         | ap_tilt50_monthly      |            83 |       2 |       0.5681 |                          0.0066 |   1636 |    0.8638 |
| full_calendar         | b_vol60_pool50_monthly |            83 |       2 |       0.5681 |                          0.0066 |   1636 |    0.8836 |
| common_2024_07        | dl50_monthly_clean     |            83 |       2 |       0.6128 |                          0.0148 |    549 |    0.7154 |
| common_2024_07        | ndl_rank50_monthly     |            83 |       2 |       0.6128 |                          0.0148 |    549 |    0.6227 |
| common_2024_07        | ap_tilt50_monthly      |            83 |       2 |       0.6128 |                          0.0148 |    549 |    0.7741 |
| common_2024_07        | b_vol60_pool50_monthly |            83 |       2 |       0.6128 |                          0.0148 |    549 |    0.7298 |
| exclude_sparse_D_vwap | dl50_monthly_clean     |            81 |      30 |       0.4496 |                          0.0019 |   1636 |    0.2180 |
| exclude_sparse_D_vwap | ndl_rank50_monthly     |            81 |      30 |       0.4496 |                          0.0019 |   1636 |    0.1632 |
| exclude_sparse_D_vwap | ap_tilt50_monthly      |            81 |      30 |       0.4496 |                          0.0019 |   1636 |    0.2068 |
| exclude_sparse_D_vwap | b_vol60_pool50_monthly |            81 |      30 |       0.4496 |                          0.0019 |   1636 |    0.2337 |

| strategy               |   N_eff_plus_unmapped |   DSR_iid |
|:-----------------------|----------------------:|----------:|
| ndl_rank50_monthly     |                     5 |    0.1037 |
| ap_tilt50_monthly      |                     5 |    0.1367 |
| b_vol60_pool50_monthly |                     5 |    0.1575 |
| dl50_monthly_clean     |                     5 |    0.1457 |

DSR是正Sharpe相对多重选择基准的概率近似，非相对dl50超额显著概率；PBO只在同信号TopN/频率内比较，不能把高PBO等同无效。
B每个定义/用法只有一个参数点，PBO不适用；3个无日路径行业定义加到独立试验数的压力表见dsr_unmapped_sensitivity.csv。

## 5. 归因与敏感性纪律

新式双低同覆盖传统对照、C半仓和五只重点券权重/贡献；A同池重排与预算中性倾斜；B平价/Delta、控制DL/平价/弹性的partial IC；
D不可交易开盘收益、同日严格VWAP与次日执行明确分离，控制转债缺口自身反转。统计原始结果与全部失败版本都归档。
执行压力只检验先验代表配置，不根据成本压力再挑新信号；未重算未知真实票息、违约回收与财务事实。

## 6. 尝试数与复现

本批主选择：新式双低16、A池内8、B10、D6，共40；其余为诊断/干扰敏感性，不改写旧日志。
累计去重可投资策略选择 **N=83**，相关聚类 **N_eff=2**，相对来源方法修订批增加 **40** 个定义，本次执行新唯一选择 **0**；另有 **3** 个无日净值行业定义单列。成本/质量/公开时点压力、IC分档和流水线不计新选择；相同配置重跑去重。相关距离与簇内等权沿用方法修订，DSR用簇间日Sharpe方差、偏度/峰度修正；仍是iid近似。所有阈值事前固定，没有用全样本择优调参；S1/S2/S3为状态验证，不冒称嵌套样本外。聚类从前批N_eff=14变为2；簇大小{'0': 81, '1': 2}。稀疏同日D的历史零段与候选集变化会主导轮廓系数，N_eff降低不代表证据增强。共同支持期与排除稀疏D的计算仅为方法敏感性，不删除失败选择或替换主计数。
新增请求P1-16开盘/复权时戳、P1-17债底历史重算留痕、P1-18窗口/收盘可成交深度；P1-07/08和P0尾部继续优先。
复现：`cb_research/.venv/bin/python -m cb_research.run --stage all`；已有匹配基准/A/C/方法修订时可用 `cb_research/.venv/bin/python -m cb_research.run --stage extended`；`cb_research/.venv/bin/python -m pytest cb_research/tests -q`；`cb_research/.venv/bin/python -m cb_research.compare OLD_BATCH NEW_BATCH`。本次止于第3阶段，不实施第4阶段。

## 7. 未解决的问题

完整历史时点、票息/退出实际损失、正股股本和分钟覆盖仍是主要限制。第4阶段只能在这些限制显式保留的前提下后续开展。
本次不抓外部数据、不写数据库、不修改cb_intraday，交付后停止。
