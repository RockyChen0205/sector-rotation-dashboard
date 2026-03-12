# Sector Rotation Dashboard

面向场外基金/行业基金配置的 A 股板块轮动研究看板原型。

V1 实现了三件事：

- 从东方财富公开接口抓取行业板块、ETF、全市场快照和板块历史 K 线。
- 计算板块轮动评分、市场状态机、候选板块标签和可解释原因。
- 生成一份静态 HTML 报告和若干 CSV 输出，便于日更和二次分析。

## 功能范围

- 默认覆盖东方财富行业板块（`m:90+t:2`）。
- 以板块历史价格、主力净流入、上涨/下跌家数等指标构建评分。
- 市场状态分为：`风险偏好上行`、`指数好看个股难受`、`存量轮动`、`风险释放`。
- 输出标签：`轮动进行中`、`进入观察`、`过热谨慎`、`中性`。

当前没有接入真实 PE/PB 行业估值，V1 用 252 日价格分位作为“拥挤度/估值代理”。如果后续接入付费或更稳定的数据源，可以只替换数据适配器。

## 运行方式

在项目根目录执行：

```bash
python3 -m sector_rotation_dashboard.cli --data-mode sample --output-dir outputs/sample
```

如果本机可以访问东方财富接口，可以跑实时模式：

```bash
python3 -m sector_rotation_dashboard.cli --data-mode live --output-dir outputs/live --workers 10
```

常用参数：

- `--data-mode sample|live`
- `--board-type industry|concept`
- `--board-limit N`
- `--top-n N`
- `--workers N`
- `--no-curl-fallback`

输出文件：

- `report.html`
- `board_scores.csv`
- `market_summary.json`
- `etf_snapshot.csv`

## 实现结构

- `sector_rotation_dashboard/data.py`: 东方财富抓取器和 sample 数据生成器
- `sector_rotation_dashboard/analytics.py`: 指标工程、评分、状态机、解释文本
- `sector_rotation_dashboard/report.py`: HTML 报告渲染
- `sector_rotation_dashboard/cli.py`: 命令行入口

## 说明

- 实时模式会为每个板块抓取历史 K 线，首次运行可能需要几十秒到几分钟。
- `requests` 失败时默认会降级到 `curl`，方便应对本机代理/证书问题。
- 如果只是想看整体结构或跑测试，优先使用 `sample` 模式。
