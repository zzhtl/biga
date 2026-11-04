# 📈 BigA - 大A股票智能预测系统

**Claude / Codex AI 股票预测工作台 | 本地与 SSH 接入 + 行情缓存 + 文字与图表报告**

[![下载最新版](https://img.shields.io/github/v/release/zzhtl/biga?label=%E4%B8%8B%E8%BD%BD%E6%9C%80%E6%96%B0%E7%89%88&color=31b5c8&style=for-the-badge)](https://github.com/zzhtl/biga/releases/latest)
[![Release](https://github.com/zzhtl/biga/actions/workflows/release.yml/badge.svg)](https://github.com/zzhtl/biga/actions/workflows/release.yml)
[![CI](https://github.com/zzhtl/biga/actions/workflows/ci.yml/badge.svg)](https://github.com/zzhtl/biga/actions/workflows/ci.yml)

### ⬇️ [点此前往 Releases 下载安装包](https://github.com/zzhtl/biga/releases/latest)

Windows / Linux / macOS（Apple Silicon）三平台安装包由 GitHub Actions 自动构建，
选好对应文件下载即可，各平台该拿哪个文件见下方「下载安装」。

## 项目概述

BigA 是一个跨平台的股票数据分析与预测系统，采用 Rust + Svelte 构建，具有清晰的模块化架构：

- 📊 **沪深股市数据采集与管理**
- 🤖 **Claude / Codex AI 预测**（本地 CLI / SSH、受控数据查询、报告历史）
- 🧠 **深度学习股票预测**（Candle 框架）
- 💎 **金融级预测策略**（多因子评分、买卖点识别）
- 📈 **技术指标分析**（MACD、KDJ、RSI、布林带等）
- 🛡️ **交易纪律引擎**（止损棘轮、头寸规模、违纪留痕、守纪复盘）
- 📱 **跨平台支持**（Windows、macOS、Linux）

## 定时任务

侧栏「定时任务」统一管理内置交易日流程和自定义脚本。自定义脚本支持指定星期和多个时间、每 N 分钟（每天北京时间零点起算）、
有效日期、启停、手动执行、取消和执行记录。配置、执行时的参数快照、退出码和输出保存在应用数据库中。
时间统一为北京时间；星期规则包含节假日，是否为交易日由任务逻辑判断。

**仅在 BigA 运行时调度**，切换页面不影响执行。退出会终止运行中的任务及其子进程；
再次启动不会追补错过的时间，也不会自动重试同一计划时点。任务运行期间不会重叠启动。
停用只停止后续调度，要终止当前运行请点击「取消执行」。自定义脚本手动执行不受启停和有效日期限制；内置模拟手动执行仍受交易窗口和阶段幂等限制。
异常退出留下的运行标记会在重启时记为「执行中断」，不能据此判断业务是否已完成。

创建外部脚本任务时，可执行文件填解释器或程序路径，首个参数填脚本绝对路径，其余参数逐个填写，
工作目录填已存在的绝对路径。参数直接传给程序，包含空格时无需增加引号，不支持把整条 shell 命令当成可执行文件。
可选 JSON 配置通过标准输入传入，由脚本读取，例如：

```python
import json
import sys

config = json.load(sys.stdin)
print(f"本次预算：{config['budget']}")
# 正常退出表示脚本成功；业务失败应以非 0 退出码结束。
```

「导入现有模拟交易」现在创建 BigA 内置 Rust 任务。选股调用应用内的 Rust AI 服务，
行情、买卖时窗和费用记账均由 BigA 执行，状态保存在应用数据库；不启动 Python，不依赖项目目录、
`target/debug/examples` 或开发机路径。安装包在本机启动 BigA 后即可运行，前提是本机已配置 AI 连接并有可用的股票历史数据。
已有旧版 `paper_trading.py` 任务会在启动时自动升级为内置任务，原有计划日期和执行记录保留。

### release 常驻前向模拟（09:45 前退出）

`biga-scheduler DATABASE_PATH [REPORT_JSON]` 是无桌面会话的 release 入口，与桌面版共用 Rust 调度、AI 选股及模拟账本。
本机服务定义在 `deploy/biga-paper.service`，由用户级 systemd 开机启动并在进程退出后重启；主机需保持开机且网络可用。
同一数据库只允许一个调度进程。后台运行期间可打开桌面查看已有数据、定时任务和执行记录；定时任务页为只读，关闭该窗口不会中断后台测试。
`.data/paper-live/report.html` 持续展示模拟收益。桌面独立运行且没有后台调度时，仍可正常管理任务。

北京时间 14:15 开始当日唯一一次选股，14:50–14:57 用新鲜实时报价模拟买入，次一交易日 09:30 开始尝试卖出，必须在 09:45 前完成。
选股前批量核验当日交易状态，排除当日无成交、停牌、风险警示及退市标的，保存原始报价与排除依据；每天重新核验，不永久移除临时停牌股。
09:45 后停止当日报价和卖出尝试；未退出时记录超时并保留持仓，下一交易日早盘继续处理，禁止新增或覆盖旧仓，不编造卖出。
内置任务固定使用交易日流程：准备选股每天至多一次，选股前持久化尝试标记；失败不重新发起 AI。买入报价最多尝试 3 次，卖出最多 8 次，失败重试间隔至少 2 分钟；成交即停止，休市和无待办阶段不产生执行日志。未在 14:57 完成的选股任务会取消。手动执行也遵守交易窗口和次数限制。
执行记录每个交易日一行，关联股票名称、代码、股数、买卖时间和价格、双边费用、扣费净盈亏和收益率；空仓、异常和未退出单独标明，未卖出不显示已实现盈利。技术日志可展开查看。
初始资金及单笔上限为 5 万元，佣金、印花税、过户费和双边各 10bp 滑点沿用既有假设；月度已实现回撤达到 10% 暂停新增买入。

有效日指完整行情支持的策略空仓，或尾盘买入且次一交易日 09:45 前已平仓。有数据缺口、未执行、超时退出的日期不计有效日，保留失败记录并自动补足后续交易日。
所有成交（包括无效日的亏损）均计入累计已实现盈亏；旧仓未退出或有效日不足 10 时最终净收益率为 null。
达到 10 个有效日且无持仓后自动停用任务。连续空仓只说明没有交易机会，不能证明策略盈利；本测试也不能证明长期稳定盈利。

首次部署通过 `paper_admin DB init` 复用已有任务并初始化新实验；已有内置账本时拒绝覆盖。当天已过准备时点则从下一交易日开始，不补历史成交。
计划、完整报价及逐笔费用保存在 `native_paper_state`，完整 AI 报告关联 `ai_prediction_jobs`；常驻进程每 30 秒导出 `status.json` 和 `report.html`。
部署前可用 `paper_admin DB check` 核验 AI 连接与完整候选池日线，用 `paper_admin DB screen` 走真实选股流程；这些预检不计为交易日，不写模拟成交。
交易日日历依据[上交所 2026 年休市安排](https://www.sse.com.cn/disclosure/announcement/general/c/c_20251222_10802507.shtml)。

本机部署从项目根目录执行 `bash scripts/deploy_paper_release.sh`，读取 `.tools/release-target/release/` 中已构建的程序，
按时间保留 release、二进制和源码哈希及部署前数据库备份，再切换 `current` 并启动服务。成功标识为输出 `active`，且报告中的 `release` 为 true、检查时间持续更新。
暂停或首次部署回退执行 `systemctl --user stop biga-paper.service`；已有旧 release 时可在停服后将 `current` 切回 `previous` 指向的目录，再启动服务。
仅回退程序，不回退或清空账本；旧程序不支持当前账本版本时保持停止，避免重放成交。旧实验与本次记录均保留。

## Claude / Codex AI 预测

应用默认进入「AI 股票预测」。在「系统设置 → Claude / Codex 连接」添加本机或远程
连接，再选择股票与预测交易日，点击「生成 AI 预测」。无需训练 Candle 模型；既有
技术指标作为 AI 的分析依据，原有训练、回测等功能保留在「量化预测」。

### 连接要求

- **本地**：先安装并登录 `claude` 或 `codex`；桌面应用的 PATH 找不到命令时，填写可执行文件的绝对路径。
- **SSH**：服务器支持 Linux/macOS，已安装并登录对应 CLI；复用本机 OpenSSH 配置、密钥或 agent。
  主机可填写 `~/.ssh/config` 中的别名。使用别名时端口和用户留空以继承配置。
  首次请在终端连接并验证主机指纹，应用不会跳过主机身份检查。
- CLI 需要支持结构化输出及隔离参数；「检查连接」会检查参数能力，不生成报告、不消耗模型额度。
- 分析在临时目录中运行，不加载个人项目工具与 MCP 配置。Codex 使用 `--ignore-user-config`，
  仍复用 CLI 登录，但不会继承个人 `config.toml` 中的模型、代理提供方或工具；模型可在连接配置中指定。
  Claude 同样不加载项目与用户 settings。第一版不提供自定义 HTTP 模型服务或 SSH 密码认证。

### 数据与额度

- 历史行情、股本估值、基本面均复用 SQLite，与已有「刷新行情」共用缓存。
  日线缓存到下一个可更新的交易日 16:00（上海时间），估值 15 分钟，基本面 24 小时。
- 同一接口、同一股票的并发请求合并。股票代码的前缀、后缀写法共用缓存；查询不同历史范围从本地截取。
- 每次预测最多 **3 次行情请求**，失败尝试计数；失败不自动重试，至少冷却 60 秒，429 遵循 `Retry-After`。
  空财务结果也缓存。界面显示本次请求和命中数，不表示供应商账户剩余额度。
- AI 可通过结构化请求补充本股数据，由 Rust 数据层执行；不向 AI 或远程机器提供行情密钥。
  每个任务最多 3 轮 CLI 分析，每轮约 3 分钟，应用不自动重新生成；CLI 自身的模型请求策略由 CLI 管理。
- 相同连接、模型选项、周期、数据版本和提示词版本复用报告。「重新生成」只绕过报告缓存，
  不绕过行情缓存；「刷新行情」同样遵循缓存时效。打开历史报告不调用行情或 AI。
- 无法更新时显示旧数据的截止日期与警告；日线不足 60 根不生成价格预测。未来日期以该数据日期为起点，
  使用仓库交易日工具。日历覆盖范围之外的节假日需维护现有日历规则。

### 报告与实现决策

报告提供中文摘要、证据来源、乐观/基准/悲观情景、风险和失效条件，配合历史价格、
未来情景范围及真实成交量图。图表与文字共用通过后端校验的 JSON 数据；情景范围未作概率校准，
不标为方向命中率或 80%/95% 置信区间。报告保留数据快照、生成时间和 CLI 实际返回的用量。

实现选择沿用 Tauri/Rust 服务层与 SQLite，不部署额外常驻服务。CLI 只负责分析并返回报告或
受限查询请求，数据取用与预算统一由本机控制；这样本地和 SSH 可以共享协议、缓存与验收用例。
新增迁移保存连接、查询时间与报告；任务中断后标记为中断，重启不自动调用付费服务。
SSH 意外断开时，远端看门狗会在本轮超时后结束 CLI；断开连接不保证撤销供应商已接收的请求。

### 验收与复现

```bash
bun test
bun run check
bun run build
bun x playwright install chromium
bun run test:e2e
cd src-tauri
cargo test
cargo clippy --all-targets --all-features
```

浏览器测试模拟 Tauri，不使用真实行情或模型。Rust 测试覆盖本地/SSH 包装脚本、两种 CLI 的
结构化输出、超时取消、并发去重、缓存重启、空结果、429 冷却、行情修订和报告校验。
已有 Chrome 可通过 `BIGA_CHROME_PATH=/path/to/chrome bun run test:e2e` 使用。

真实联调工具读取已有数据库并复制行情到临时数据库，不改动用户的行情或持仓：

```bash
cd src-tauri
# 一次真实 AI 任务，行情 API 请求为 0；不自动重试。
cargo run --example ai_smoke -- db/stock_data.db 600111 codex /absolute/path/to/codex
# 可选：允许最多 3 次行情补齐；本次任务仍只有一次模型报告生成。
cargo run --example ai_smoke -- db/stock_data.db 601899 codex /absolute/path/to/codex --refresh
# SSH 使用已配置的主机别名。
cargo run --example ai_smoke -- db/stock_data.db 600111 claude /remote/path/to/claude research-server
```

报告输出到 `src-tauri/target/ai-smoke-股票代码-提供方.json`。
2026-10-12 本机 Codex 已用三只股票完成真实报告验证，累计行情请求 **4 次**，有效 AI 报告 **3 份**。
后两份报告使用截至 2026-10-09 的日线；第三份验证了基于技术事实独立推导价格的流程。
Claude 与真实 SSH 服务器尚未配置，因此只完成离线协议验收，
不计为真实联调通过。

## 📦 下载安装

从 **[Releases 页面](https://github.com/zzhtl/biga/releases/latest)** 下载对应平台的安装包：

| 平台 | 下载文件 | 说明 |
|------|---------|------|
| Windows 10/11 x64 | `BigA_*_x64-setup.exe` | 推荐；也提供 `BigA_*_x64_en-US.msi` |
| Linux x86_64 | `BigA_*_amd64.AppImage` | 免安装，`chmod +x` 后直接运行 |
| Linux（Debian/Ubuntu） | `BigA_*_amd64.deb` | `sudo dpkg -i BigA_*_amd64.deb` |
| macOS Apple Silicon | `BigA_*_aarch64.dmg` | **仅 M 系列芯片**，不提供 Intel 版 |

> Linux 包在 Ubuntu 22.04（glibc 2.35）上构建，更老的发行版请自行编译。

### 首次启动

本项目没有购买代码签名证书，系统会拦截，属正常现象：

- **Windows**：SmartScreen 弹「已保护你的电脑」→ 点「更多信息」→「仍要运行」
- **macOS**：提示「已损坏，无法打开」是 Gatekeeper 的隔离属性所致，执行一次
  `xattr -cr /Applications/BigA.app` 后即可正常打开
- **Linux**：无此问题

行情数据来自 zhituapi（接口域名 `api.zhituapi.com`），需自备 API 密钥，在应用的 **系统设置**
页填写后才能取数。密钥交由**系统钥匙串**保管（服务名 `com.biga.app`），不写进项目目录、
不进日志，界面上只显示末 4 位；也可用环境变量 `STOCK_API_TOKEN` 覆盖。

数据库首次启动自动创建，**卸载不会删除**——持仓与成交记录都在里面：

| 平台 | 路径 |
|------|------|
| Windows | `%APPDATA%\com.biga.app\stock_data.db` |
| Linux | `~/.local/share/com.biga.app/stock_data.db` |
| macOS | `~/Library/Application Support/com.biga.app/stock_data.db` |

> 从源码以 `bun run tauri dev` 运行时，库仍放在 `src-tauri/db/stock_data.db`，
> 开发和安装版互不干扰。

## 🏗️ 项目架构

```
src-tauri/src/
├── lib.rs                 # 应用入口
├── error.rs               # 统一错误处理
│
├── config/                # 📋 配置模块
│   ├── constants.rs       # 常量定义
│   └── weights.rs         # 策略权重配置
│
├── utils/                 # 🔧 工具模块
│   ├── date.rs            # 日期处理
│   └── math.rs            # 数学计算
│
├── db/                    # 💾 数据层
│   ├── connection.rs      # 数据库连接池
│   ├── models.rs          # 数据模型
│   └── repository.rs      # 数据仓库（CRUD）
│
├── api/                   # 🌐 外部 API
│   └── stock.rs           # 股票数据接口
│
├── prediction/            # 🎯 预测核心模块
│   ├── types.rs           # 类型定义
│   │
│   ├── indicators/        # 📊 技术指标（MACD/KDJ/RSI/布林/OBV/CCI/DMI/ATR/量比换手等）
│   │
│   ├── analysis/          # 📈 分析模块（按职责拆分为文件夹模块）
│   │   ├── trend.rs / volume.rs / pattern.rs / support_resistance.rs
│   │   ├── divergence/          # 背离检测（detectors/checks/extremes/action）
│   │   ├── market_regime/       # 市场状态分类（indicators/volatility/classifier）
│   │   └── signal_confirmation/ # 信号确认（sources/conflict/weights/combination）
│   │
│   ├── strategy/          # 💡 策略模块
│   │   ├── multi_factor/        # 多因子评分（factors/weights/transform）
│   │   ├── professional_engine/ # 专业预测引擎（signals/direction/change/risk/output）
│   │   ├── adaptive_weights.rs / price_model.rs / multi_timeframe.rs
│   │
│   ├── model/             # 🤖 机器学习（Candle MLP）
│   │   ├── features.rs    # 特征工程（含量比/换手率）
│   │   ├── network.rs     # MLP + 训练（train_and_save/train_eval/train_predict）
│   │   ├── inference.rs   # 规则引擎编排 + analyze()  ／ ml_inference.rs
│   │   └── training.rs / management.rs
│   │
│   ├── backtest/          # 📉 真实走步回测（方向准确率/MAPE/朴素基准/edge/高置信）
│   ├── factor.rs          # 🧮 截面因子库（含 量比×换手率 组合因子）
│   └── cross_section.rs   # 🎯 滚动截面多因子排序（市场中性，有正样本外 IC）
│
├── discipline/            # 🛡️ 交易纪律引擎（执行约束层，全部为无 IO 纯函数）
│   ├── rules.rs           # 阈值配置 + 默认值的数学含义
│   ├── stop.rs            # 止损线：四候选取最严 + 棘轮只上移
│   ├── sizing.rs          # 头寸规模：单笔风险反推股数 + A股手数取整（科创板 200 股起）
│   ├── facts.rs           # 从日线提取客观事实（ATR/支撑位/持仓最高价/除权检测）
│   ├── exit.rs            # 卖出纪律（硬止损/移动止盈/分批止盈/时间止损/放量破位）
│   ├── entry.rs           # 买入准入清单（只否决，不推荐）
│   └── replay.rs          # 严格守纪回放（复盘的反事实对照）
│
├── services/              # ⚙️ 服务层
│   ├── stock.rs           # 股票服务
│   ├── historical.rs      # 历史数据服务
│   └── prediction.rs      # 预测服务
│
└── commands/              # 🎮 Tauri 命令
    ├── stock.rs           # 股票命令
    ├── stock_list.rs      # 股票列表
    ├── stock_realtime.rs  # 实时数据
    ├── stock_historical.rs # 历史数据
    ├── stock_prediction.rs # 预测命令
    ├── watchlist.rs       # 收藏池
    └── discipline.rs      # 交易纪律（账户/持仓/成交/裁决/复盘）
```

## 技术栈

### 前端
- **Svelte + TypeScript**：响应式用户界面
- **原生 CSS 设计变量**：专业深色数据工作台

### 后端
- **Rust**：高性能后端逻辑
- **Tauri**：跨平台桌面应用框架
- **SQLite + SQLx**：异步数据库操作

### 机器学习
- **Candle**：Rust 原生深度学习框架
- **4层深度神经网络**：256→128→64→32 + 残差连接
- **训练优化**：AdamW、学习率调度、早停、L2 正则化、Dropout

## 🚀 核心功能

### 📊 技术指标（8大指标）
| 指标 | 说明 | 用途 |
|------|------|------|
| MACD | 指数平滑异同移动平均线 | 趋势判断、金叉死叉 |
| KDJ | 随机指标 | 超买超卖、短期转折 |
| RSI | 相对强弱指数 | 超买超卖判断 |
| 布林带 | Bollinger Bands | 波动区间、突破信号 |
| OBV | 能量潮指标 | 量价配合分析 |
| CCI | 商品通道指数 | 异常波动检测 |
| DMI | 趋向指标 | 趋势强度判断 |
| ATR | 真实波动幅度 | 波动率、止损设置 |

### 💎 金融级分析
- ✅ **趋势分析**：MA 多周期趋势、趋势强度量化
- ✅ **量价分析**：量价配合、OBV 趋势、吸筹信号
- ✅ **K线形态**：10+ 经典形态识别（锤子线、早晨之星等）
- ✅ **支撑阻力**：5类关键价位（MA/高低点/整数关口/密集区/斐波那契）
- ✅ **多因子评分**：7大维度综合评分
- ✅ **多周期共振**：日/周/月三重确认

### 🤖 深度学习预测
- ✅ **模型训练**：自定义训练参数、批量训练（Candle MLP，真实训练 + 保存）
- ✅ **智能预测**：价格预测 + 方向预测 + 置信度（有模型走 ML，否则规则引擎）
- ✅ **预测理由**：每个预测带详细理由和关键因素
- ✅ **模型管理**：保存、加载、删除、评估

### 🛡️ 交易纪律（执行约束层）

分析给结论，纪律管执行。这一层**不预测方向**——输入全是客观事实（成本价、收盘价、
持仓期最高价、ATR、支撑位、持有交易日数、账户资金），只回答两件事：
什么条件下不该继续持有，以及这笔买入是否符合资金管理。

| 机制 | 做法 |
|------|------|
| **单笔风险恒定** | 最大亏损锁死在总资产 2%，由此反推可买股数。止损放宽则股数同比例减少、敞口不变——堵掉「放宽止损多买一点」这条路 |
| **止损棘轮** | 固定 8% / 3.5×ATR / 支撑位下方，三者取最严；此后**只上移不下移**。补跌摊薄成本不能成为放宽止损的借口 |
| **先想好怎么输** | 买入前必须填止损价与目标价，盈亏比 < 2:1 直接拒绝；按风险预算买不到一手时诚实拒绝，不给整手凑合 |
| **违纪留痕** | 不执行必须填 ≥10 字理由（后端校验，前端 `if` 不算数）；标记「已执行」必须先有关联成交 |
| **复盘对账** | 逐笔对比「严格守纪」与「实际」的盈亏差额，并与当时填的那句理由并排展示 |

其余规则：移动止盈（盈 10% 后回撤 8%）、分批止盈（+15% / +30% 各减半）、
时间止损（20 个交易日未达 +3%）、放量破位、单票 25% / 总仓 80% / 持股 5 只上限、
止损后 10 个交易日冷静期、连亏 3 笔熔断停手 5 个交易日。阈值均可在界面调整。

**几处刻意的口径**（改动前请先读对应模块的文档注释）：

- 触发判定一律用**收盘价**，不用盘中价——盘中插针会制造大量无法复现的假信号；
  但持仓最高价取**日线 high**，用收盘价记峰值会系统性低估回撤、让移动止盈晚触发。
- 行情源为不复权日线，检测到除权除息（比对接口 `pre_close` 与上一根收盘）会
  **挂起全部卖出规则**并提示手工修正成本价——宁可不判，也不能拿错基准逼人割肉。
- 复盘成交价取**触发次日开盘价**而非止损价，跳空如实计入；一字跌停与停牌顺延，
  顺延超限的笔从统计中剔除并单独计数。它只回答「纪律会不会让你更早离场」，
  不合成组合净值曲线——那需要假设止损释放的资金去了哪里。

### 🧮 量化因子研究（截面相对强弱，市场中性）
经严格走步回测（每期滚动重估因子权重，逐日累计样本外指标）得到的核心结论：

- **单股"次日涨跌方向"预测无超额**：规则引擎/单股 ML 方向准确率 ~46–48%，**低于"总猜多数方向"的朴素基准**（市场有效性使然）。
- **滚动截面多因子有真实 alpha**：前向 Rank IC ≈ **+0.05**，多空（top20%-bot20%）毛 +0.57%/5日，扣 0.3%/期双边成本后**净 ≈ +0.27%/5日**。
- **量比 × 换手率组合**显著强于单独使用（IC 强 3–4 倍）；主力因子为低振幅、低换手、低波动。
- **广度是最大杠杆**：扩大票池可持续提升 IC。

实现见 `prediction/factor.rs`（因子库）与 `prediction/cross_section.rs`（截面标准化 + 滚动 IC 加权 + 正交化 + 走步评估）；命令 `cross_sectional_ranking` 输出全市场相对强弱排名。

## 开发环境配置

### 前置要求
- Node.js（推荐 LTS 版本）
- Rust 工具链（最新稳定版）
- bun 包管理器

### 初始化步骤
```bash
# 克隆仓库
git clone https://github.com/zzhtl/biga.git
cd biga

# 安装依赖
bun install

# 运行开发环境
bun run tauri dev
```

### 运行示例 / 量化评测工具
```bash
cd src-tauri

# 单元 + 集成测试
cargo test

# —— 量化研究工具（务必 --release，否则训练/回测很慢）——
# 截面多因子评测：单因子 IC、前向滚动 Rank IC、正交化对比、加成本净多空、最新排名
cargo run --release --example cross_sectional

# 批量拉取更多股票历史+股本（改 examples/fetch_more_data.rs 的 CODES 列表）
cargo run --release --example fetch_more_data

# 全库回填股本/量比/换手率
cargo run --release --example batch_refresh

# 规则引擎走步回测 / 池化 ML 评测（对照，已证无超额）
cargo run --release --example tune_backtest
cargo run --release --example pooled_ml
```

### 本地打包
```bash
# 产物落在 src-tauri/target/release/bundle/
bun run tauri build --bundles deb,appimage                        # Linux
bun run tauri build --bundles nsis,msi                            # Windows
bun run tauri build --target aarch64-apple-darwin --bundles dmg   # macOS（M 芯片）
```

> 注意**没有** `--` 分隔符。bun 会把参数直接透传给脚本，多写一个 `--` 会让 tauri CLI
> 把后面的东西当成 cargo 参数，报 `unexpected argument '--bundles'`。

### 发布 Release

完整链条：**打标签 → CI 三平台并行出包 → 自动公开 Release →
README 顶部的下载入口生效**。

```
git tag v0.4.0                        # ① 标签必须与 tauri.conf.json 的 version 一致
git push origin v0.4.0                # ② 推送标签触发 .github/workflows/release.yml
                                      # ③ ubuntu-22.04 / windows-latest / macos-14 并行构建
                                      # ④ 产物自动挂到该标签的草稿 Release
                                      # ⑤ 三平台全部出包成功后，CI 自动公开 Release
```

| 步骤 | 谁做 | 说明 |
|------|------|------|
| 改版本号 | 人 | `src-tauri/tauri.conf.json` 的 `version`。workflow 的 `verify` job 会校验它与标签一致，对不上直接失败——避免「标签 v0.3.0 里躺着 `BigA_0.1.0_amd64.deb`」 |
| 构建三平台 | CI | Windows `nsis,msi` / Linux `deb,appimage` / macOS `dmg`（`aarch64-apple-darwin`） |
| 创建 Release | CI | `softprops/action-gh-release`，**建成草稿** |
| Publish | CI | 标签触发时，三平台全部出包成功后公开；手动触发保留草稿 |

> 标签发布会在三平台构建成功后公开，并更新 `/releases/latest` 下载入口。
> 手动触发创建的草稿不会被 `/releases/latest` 收录，可在安装验证后到 Releases 页面点 Publish。

也可在 Actions 页面手动触发（需填标签名），用于验证流程而不正式发版。
包未做代码签名，Windows 会弹 SmartScreen、macOS 需 `xattr -cr`，已写进 Release 正文。

## 快速开始

### 1. 基础预测
```
1. 输入股票代码（如：sh600519）
2. 选择现有模型或训练新模型
3. 设置预测天数
4. 点击"快速预测"查看结果
```

### 2. 金融级预测
```
1. 输入股票代码
2. 选择已有模型
3. 点击"💎 金融级预测"
4. 查看买卖点信号、支撑压力位等专业分析
```

### 3. 模型训练
```
1. 输入股票代码
2. 配置训练参数（epochs、batch_size、learning_rate）
3. 训练完成后即可用于预测
```

### 4. 交易纪律
```
1. 侧栏进入「交易纪律」，在账户区填写可用现金（总资产 = 现金 + 持仓市值，自动现算）
2.「买入检查」填代码 / 买入价 / 止损价 / 目标价
   → 实时给出最大可买股数、盈亏比，以及被拦下的每一条规则和理由
3. 合规后建仓，成交流水会自动增减现金
4. 每次打开应用自动扫描持仓；触发必卖时全局置顶红色横幅（切到任何页面都在）
5. 处理横幅：录入卖出成交（已执行），或填写 ≥10 字理由（违纪留痕）
6.「纪律复盘」查看守纪率，以及「严格守纪 vs 实际」的逐笔盈亏差额
```

## 数据流图

```mermaid
graph TB
    subgraph 数据层
        A[API 数据采集] --> B[数据库存储]
    end
    
    subgraph 分析层
        B --> C[技术指标计算]
        C --> D[趋势/量价分析]
        D --> E[形态识别]
    end
    
    subgraph 策略层
        E --> F[多因子评分]
        F --> G[多周期共振]
    end
    
    subgraph 预测层
        G --> H[深度学习模型]
        H --> I[价格预测]
        I --> J[买卖点识别]
    end
    
    subgraph 输出
        J --> K[预测结果]
        J --> L[操作建议]
        J --> M[风险评估]
    end

    subgraph 纪律层
        N[持仓 / 成交 / 账户资金] --> O[止损棘轮 + 头寸规模]
        B --> O
        O --> P[裁决 必须清仓 / 减仓 / 拒绝买入]
        P --> Q[违纪留痕]
        Q --> R[守纪 vs 实际 逐笔复盘]
    end

    M -.->|只用于否决买入| O
```

> 纪律层对预测层是**单向依赖**：它读风险等级用于否决买入，但裁决结果绝不回灌进预测。
> `prediction/` 里不出现 `use crate::discipline`，这条约束可以用 grep 直接验。

## 📚 文档导航

| 文档 | 说明 |
|------|------|
| 📘 **[完整文档](./DOCS.md)** | 系统概述、技术指标、模型训练、权重配置、常见问题等 |

## ⚠️ 免责声明

本系统仅供技术学习和研究使用，不构成任何投资建议。股市有风险，投资需谨慎。使用本系统进行投资决策所产生的任何损失，开发者不承担任何责任。

关于交易纪律引擎，还有两点需要说清楚：

- 它**不预测方向**，也不判断某只票值不值得买。买入检查显示「未发现纪律冲突」，
  只表示这笔交易没有违反你自己设定的资金管理规则，与后市涨跌无关。
- 复盘页的「严格守纪盈亏」是同一笔建仓下的**反事实估算**，不是回测收益，更不是
  对未来的承诺；它只回答「纪律会不会让你更早离场、离场价差多少」。

本项目自己的量化结论是：**单股次日方向不可预测**——规则引擎与单股 ML 的方向准确率
均低于「总猜多数方向」的朴素基准（见上文量化因子研究）。请据此理解本系统所有输出的性质：
预测部分是概率性的描述，纪律部分是确定性的约束，两者性质完全不同。

## 贡献指南

欢迎提交 Issues 和 Pull Requests！请确保代码符合项目的代码风格和测试要求。

## 许可证

MIT
