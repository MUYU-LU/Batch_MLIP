# 项目目录与 Git 工作规范

本文是目录和 Git 规则的版本控制来源。工作区根目录的 `README.md` 提供本机导航；
实验编号来源是 [experiment-index.md](experiment-index.md)。历史记录保持原有科学验收范围。

## 固定位置

远程根目录：`/public/home/lmy/Batch_imple_project/`。
本地根目录：`C:\Users\1\Projects\Batch_MLIP\`，WSL 路径为 `/mnt/c/Users/1/Projects/Batch_MLIP/`。

| 位置 | 内容 |
|---|---|
| 远程 `repo/` | 唯一日常源码、测试、配置与 Git 工作目录 |
| 远程 `runs/` | 实际实验配置、日志、指标和运行结果 |
| 远程 `data/` | 输入结构、模型与规划输入 |
| 两端 `exports/` | 带来源和校验信息的报告、图片、交付包 |
| 两端 `archive/legacy/` | 保留原名称的旧工作树、旧交付和独立历史路线 |
| 两端 `archive/checkpoints/` | 按日期、来源区分的恢复点和迁移证据 |

本地只保留交付和存档，不建立平行开发入口。Git 根目录固定为远程 `repo/`，
不在其父目录执行 `git init`。独立路线通过历史引用和存档保留，不为了目录统一强行合并。

## 实验与交付

- 研究问题：`runs/exp-007-refill-policy/`，编号至少三位，主题小写英文、连字符连接。
- 每次运行：`run-001/`、`run-002/`；重测、参数变化和失败重试递增，不覆盖旧结果。
- 每次必须有 `run.md`，记录真实代码提交、未提交差异、实际配置和日志入口、环境与结果。
- 日志、配置、指标保持原格式。缺少既有约定时使用 `config.yaml`、`stdout.log`、`stderr.log`、`metrics.json` 等；不创建空文件凑格式。
- 独立报告：`exports/exp-007-run-002-report.pdf`；图片同样带 EXP/run 编号。
- 交付包：`exports/atombit-huawei-2026-10-08.tar.gz`；同日后续独立包加 `-02` 等后缀。
- 存档：`archive/legacy/<原名称>/`；恢复点：`archive/checkpoints/<日期>/<来源名称>/`。

版本控制中的 `experiments/` 保存研究规格、精简验收摘要和历史依据。
新运行的原始产物放在工作区级 `runs/`，与 `repo/` 同级。
旧配置、日志中的绝对路径作为来源证据保留；重新执行时更新输入/输出，分配新 run。

## Git 主线与历史

当前日常分支为 `omc-csp-public-apis-v1`，整理前基线为
`cf1e85aa3815c3126033b3e34732882adbf83406`。
`origin` 为 `https://github.com/MUYU-LU/Batch_MLIP.git`。
GitHub 的默认 `main` 和当前日常分支分别保留，合并或调整默认分支需要单独审阅。

本地归档引用：

| 引用 | 内容 |
|---|---|
| `refs/archive/layout-2026-10-08/pre-layout` | 整理前主线 `cf1e85a` |
| `refs/archive/layout-2026-10-08/legacy-omc-csp-scheduler-v2` | 旧分叉提交 `8616af8`，未自动合并 |

这些引用位于同一个 Git 仓库，不创建额外 worktree。常规 push 只推当前主线；
归档引用通过 `git bundle create <新文件名> --all` 保存，不使用 `push --mirror`。
已有 bundle 不覆盖。完整源树归档还保留了 ignored/未跟踪文件和未提交改动，
Git bundle 只能恢复已提交对象与引用，二者需要配合使用。

## 提交和同步

在 `repo/` 内检查 `git status --short --branch` 和 `git diff`，按文件明确暂存。
配置路径修复与文档整理分别提交。提交前检查 `git diff --cached --check`、暂存文件大小、
敏感信息和相关测试；不使用无差别的 `git add .`。

本仓库设置 `push.default=simple`、`pull.ff=only`；仅使用既有项目提交者身份，
不修改用户全局 Git 配置。提交后应保持工作区干净。

同步前先核对 GitHub 实际引用。迁移自 bundle 的 `origin/*` 只反映备份时状态，
不足以证明已经同步。正常 fast-forward 推送后再次读取远端分支，核对提交哈希。
遇到分叉先比较，不 force push、不 rebase 已共享历史、不自动覆盖 `main`。
网络或认证不可用时完成本地提交、保存新增 bundle，并明确记录待推送状态。

## 文件管理边界

跟踪源码、测试、配置、签名规划参数、工作负载定义和必要的精简验收资料。
模型权重、完整输入数据库、实际运行日志、交付包和恢复备份留在对应工作区目录。
本轮未清除早期提交已跟踪的大型结果包，也未执行历史改写；忽略规则只约束后续未跟踪文件。

独立训练、NPU、OMC-bench 和归属未明确的其他项目保持原位。
共享 Conda 环境和受管理下载缓存保持原位；项目需要的指定模型可复制到 `data/` 并核对哈希。
本地旧源码含大小写同名文件，完整 tar 归档须在大小写敏感文件系统内恢复。

## 文档同步

修改布局规则时先更新本文，再同步工作区根目录的导航说明。
新增 run 时更新 [experiment-index.md](experiment-index.md)、工作区根目录的 `EXPERIMENTS.md`
及 `runs/registry.json`。索引正文一致，链接按文件所在层级转换。
两份索引中的运行链接指向当前工作区外部产物；独立 clone 或 GitHub 页面不包含这些大型产物。
迁移清单、Git 操作记录和恢复校验放在 `archive/checkpoints/`；旧记录保留原样，新状态另记。
