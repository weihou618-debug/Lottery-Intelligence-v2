# Lottery Intelligence v2

Windows 本地彩票历史数据分析工具，支持双色球与大乐透。项目定位为统计研究和娱乐用途，不承诺预测中奖。

## 当前功能
- 内置历史 CSV：双色球 3,528 条、大乐透 2,948 条（上游数据集记录于 2026-11-16；以 `data/source_validation.json` 为准）。
- 启动时尝试联网刷新；失败时继续使用内置数据。成功下载的数据保存在本机 `%LOCALAPPDATA%/LotteryIntelligence/data`。
- 号码频次、出现比例、当前遗漏、近期开奖列表。
- 近 100 期频次平滑加权组合建议，公开展示方法。
- 时间顺序滚动回测，并与随机选号基线比较。
- GitHub Actions 在 Windows 环境运行测试并构建便携版 ZIP。

## 使用
推荐 Windows 10/11。解压 GitHub Actions 生成的 `LotteryIntelligence-Windows.zip`，运行其中的 `LotteryIntelligence.exe`。

本地开发运行：
```powershell
python -m unittest discover -s tests -v
python app.py
```

## 自动构建
每次推送到 main 会自动运行测试和打包。打开仓库 Actions，进入最新的 `Windows build and tests` 运行记录，在成功的运行页面下载 `LotteryIntelligence-Windows` artifact。

## 数据来源与限制
内置数据来自公开 GitHub 数据镜像 `cs4745/PickWise` 的 `data/ssq.csv` 和 `data/dlt.csv`。上游数据说明其来源包含中国福彩网/中国体育彩票等。请查看 `data/source_validation.json` 中的采集时间、校验摘要和缺失日期警告。程序启动时尝试从该镜像拉取最新 CSV；这依赖网络及上游维护状态，不等同于官方实时接口保证。

## 重要声明
彩票开奖结果具有随机性。历史频次、遗漏、和值等统计不改变理论中奖概率；回测也不能证明未来预测能力。本软件仅供娱乐与数据分析研究，请理性购彩。
