# 客户流失分析与生存模型

用生存分析回答一个电商最实际的问题：**客户第一次下单之后，还能活多久？谁在什么时候会走？**

基于 UCI Online Retail 数据集（54 万行交易、4,292 名可识别客户），全部指标手动实现，不依赖 `lifelines` 等生存分析库。

## 核心结论

| 指标 | 数值 |
|---|---|
| 首购后 3 个月仍活跃 | **58.5%** |
| 首购后 6 个月仍活跃 | 47.6% |
| 首购后 9 个月仍活跃 | 33.6% |
| 高价值 vs 低价值组差异 | log-rank χ² = 59.92, p ≈ 9.9×10⁻¹⁵ |
| 离散时间风险模型 样本外 AUC | **0.903** |
| Person-Month 样本量 / 月事件率 | 24,184 / 11.04% |

一句话解读：**客户流失在首购后半年内最剧烈（3→9 个月活跃率从 58.5% 掉到 33.6%），拉回窗口就在前 3 个月。**

## 方法

1. **Kaplan-Meier 生存函数**——手动实现，含右删失处理，月粒度。
2. **log-rank 检验**——手动实现，对比「首月购买额高于中位数」的高/低价值两组生存曲线。
3. **离散时间 logistic 风险模型**——把每个客户按月展开为 Person-Month 面板，用 logistic 回归估计月度流失风险，优势比 OR 解读。

## 口径定义（关键，先看这里）

- **观察窗**：2010-12-01 ~ 2011-11-30。原始数据末日为 2011-12-09，该月不完整，**截断至 11-30** 以保证各月可比。
- **流失定义**：客户进入 **连续 ≥ 60 天无购买** 的区间。
- **事件月**：活跃中断后的第一个月。
- **删失**：至期末仍活跃、且距最后活跃日不足 60 天，无法确认是否流失，按删失处理（1,621 人）。

## 特征工程中的一个刻意取舍

模型**没有**使用「上月是否活跃」作为特征。

因为事件月定义为「活跃中断后第一个月」，该特征与事件定义互为镜像，属同义反复——加进去能把 AUC 虚推到 0.99 以上，但毫无业务含义。改用**过去 3 个月活跃度的滚动均值**（`recent_active`，OR = 33.10），既保留信息又不自证。

## 复现

```bash
pip install pandas numpy scipy scikit-learn matplotlib
python src/analysis.py        # 输出 output/ 图表 + metrics.json
python src/build_report.py    # 生成 public/index.html 静态报告
```

依赖 `data/Online_Retail.xlsx`（见下方数据说明）。脚本会自动跳过不完整月份、剔除退货单（InvoiceNo 以 `C` 开头）与无效价格行。

## 目录结构

```
src/analysis.py        分析主脚本：数据清洗 → KM → log-rank → 离散时间风险模型
src/build_report.py    生成静态报告页
public/index.html      报告页（图文结论 + 局限说明）
public/charts/         报告引用的图表
output/                脚本输出：01_km_curves.png / 02_or_factors.png / metrics.json
data/Online_Retail.xlsx   原始数据
```

## 已知局限

- 60 天流失阈值是**业务约定**而非统计估计。更严谨的做法是用购买间隔分布（帕累托/NBD）反推，或对阈值做敏感性分析。
- 离散时间 logistic 是 Cox 比例风险模型的分组近似，基线风险未随时间灵活化；可加时间哑变量放松比例风险假设。
- 删失客户在最后活跃时点之后即停止贡献风险信息；更精细的实现应把删失月也纳入风险集直至其退出时点。
- 可扩展方向：与 Pareto/NBD、BG/NBD 概率模型对比 CLV 预测；引入购物篮多样性等行为特征。

## 数据说明

`data/Online_Retail.xlsx`（23.7 MB）为 UCI Machine Learning Repository 的 *Online Retail* 数据集，公开可下载。此文件与作品集中 `ecommerce-behavior` 项目**完全同一份**，如需节省空间可只在一处保留、另一处改为按脚本下载：

```
https://archive.ics.uci.edu/dataset/352/online+retail
```

## License

MIT
