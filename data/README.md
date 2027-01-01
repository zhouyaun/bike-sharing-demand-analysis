# 数据说明 / Data Notes

## 来源与许可

- 数据集：**Bike Sharing**，UCI Machine Learning Repository
- 页面：<https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset>
- DOI：[10.24432/C5W894](https://doi.org/10.24432/C5W894)
- 许可：[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- 内容：美国华盛顿特区 Capital Bikeshare 系统 2011–2012 年的租车记录，
  本项目只使用日度文件 `day.csv`（731 行），并合并了天气与日历信息。

引用方式：

> Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C5W894

原始研究：

> Fanaee-T, H., & Gama, J. (2013). Event labeling combining ensemble detectors
> and background knowledge. *Progress in Artificial Intelligence*, 1–15.
> https://doi.org/10.1007/s13748-013-0040-3

本仓库中的 `day.csv` 为上述数据集的原样副本（未改动数值），按 CC BY 4.0
署名再分发；分析脚本对它的变换见下文与 `src/analysis.py`。

## 字段

| 字段 | 含义 |
|---|---|
| `instant` | 记录序号 |
| `dteday` | 日期 |
| `season` | 季节编码（见下方核对说明） |
| `yr` | 年份：0 = 2011，1 = 2012 |
| `mnth` | 月份 1–12 |
| `holiday` | 是否节假日 |
| `weekday` | 星期（0 = 周日） |
| `workingday` | 是否工作日（非周末且非节假日） |
| `weathersit` | 天气：1 = 晴/少云，2 = 雾/多云，3 = 小雨雪等，4 = 恶劣天气（本数据中未出现） |
| `temp` | 归一化温度（真实 °C = `temp` × 41） |
| `atemp` | 归一化体感温度（真实 °C = `atemp` × 50） |
| `hum` | 归一化湿度（真实 % = `hum` × 100） |
| `windspeed` | 归一化风速（真实 km/h = `windspeed` × 67） |
| `casual` | 临时用户租量 |
| `registered` | 注册用户租量 |
| `cnt` | 总租量，恒等于 `casual + registered`（本项目目标变量） |

## 使用前核对出的三件事

1. **季节编码与说明文本不一致。** 数据集 Readme 写的是
   “1: spring, 2: summer, 3: fall, 4: winter”，但用月份交叉表核对实际数据后，
   `season=1` 覆盖 12–3 月、`2` 覆盖 3–6 月、`3` 覆盖 6–9 月、`4` 覆盖 9–12 月，
   即实际编码为 **1 = 冬、2 = 春、3 = 夏、4 = 秋**。本项目以数据本身为准。
2. **`casual` / `registered` 不能做自变量。** 两者之和恒等于目标变量 `cnt`，
   放入模型是目标泄漏，拟合会虚假地接近完美。本项目只把它们用于校验恒等式。
3. **一处可疑的湿度记录。** 2011-03-10 的 `hum = 0`（湿度 0%）不符合常理，
   疑似传感器/记录缺失被填 0。该日租量 623 辆次、天气为小雨雪等。
   主分析保留该行（731 天中仅 1 天），并在敏感性分析中检验极端日的影响；
   若做生产级建模，应把该值标记为缺失并插补或剔除后复核。
