# PyHarness 启动指南

因为Codex Cli 与 DeepSeek Harness源码过于复杂，所以本项目参考 OpenAI Codex 与 DeepSeek Harness 的 源码构建了一个学习型的Harness Python版本，其中Harness机制基本都有，通过学习本项目可以快速的掌握Harness技能，如需深造可以在学习完本项目后继续学习DeepSeek Harness源码和OpenAI Codex源码。
建议借助AI来进行学习。

## 1. 环境要求

- Python 3.11 或更高版本；
- Docker 为可选依赖，仅在使用 Docker 级的沙箱隔离机制时才需要安装docker。

## 2. 修改配置
```powershell
cp .env.example .env
```
填写 `.env` 文件中的 `OPENAI_APIKEY` 和 `OPENAI_URL`，使用的openai的协议。

## 3. 启动项目

```powershell
cd Agent_Harness
pip install -r requirements.txt
python main.py
```

首次启动使用默认工作区，程序会自动创建
```text
Agent_Harness/.workspace/
```
首次启动会自动获取厂商模型列表，需要选择一个模型开始对话。

对话示例如下：
```text
你好。
```
```text
创建一个HTML，内容是SVG绘制一个鹈鹕骑自行车的2D动画，你不可以进行任何测试和截图观察，只靠你自己完成，不要使用任何skill，不要依赖我本地的AGENTS.md，打开给我展示。
```

## 4. 参数命令说明

运行参数命令
| 命令 | 作用 |
|---|---|
| `/model` | 切换当前模型 |
| `/compact` | 手动压缩当前会话上下文 |
| `/memories use on` | 允许当前 Session 使用长期记忆 |
| `/memories use off` | 禁止当前 Session 使用长期记忆 |
| `/memories generate on` | 允许当前 Session 贡献长期记忆 |
| `/memories generate off` | 禁止当前 Session 贡献长期记忆 |
| `/exit` | 保存并退出 |
| `/quit` | 保存并退出 |

启动参数命令
| 参数 | 可选值或示例 | 默认值 | 说明 |
|---|---|---|---|
| `--workspace` | `.workspace` | 指定 Agent 工作目录 |
| `--env-file` | `config/dev.env` | 自动查找 `.env` | 指定环境变量文件 |
| `--prompt-config` | `config/prompts.toml` | 项目默认配置 | 指定提示词配置 |
| `--mcp-config` | `config/mcp.json` | 项目默认配置 | 指定 MCP 配置 |
| `--memory-config` | `config/memory.toml` | 项目默认配置 | 指定长期记忆配置 |
| `--mcp-approval` | `on`、`off` | `off` | 是否让 MCP 工具进入统一审批流程 |
| `--mcp-retry-limit` | `3` | `3` | MCP 连续连接或协议失败上限 |
| `--max-steps` | `100` | `100` | 单个用户任务的最大模型步骤数 |
| `--max-agents` | `10` | `10` | Agent 数量上限 |
| `--context-window` | `1000000` | `1000000` | 模型上下文窗口大小 |
| `--max-parallel-tools` | `8` | `8` | 工具调用并发上限 |
| `--tool-timeout-seconds` | `120` | `120` | 工具默认超时时间，单位为秒 |
| `--repeat-tool-call-limit` | `3` | `3` | 重复工具调用提醒阈值 |
| `--sandbox` | `local`、`docker` | `local` | 选择命令执行环境 |
| `--docker-image` | `python:3.12-slim` | `python:3.12-slim` | Docker 执行镜像 |
| `--allow-network` | 无参数开关 | 关闭 | 允许 Docker 容器联网 |
| `--permissions` | `ask`、`auto`、`full` | `full` | 选择审批模式 |
| `--resume` | Session 文件路径 | 无 | 恢复已有 Session |
| `--memories` | `on`、`off` | `off` | 开启或关闭跨会话长期记忆 |

查看命令行帮助：

```powershell
python main.py --help
```

## 5. 配置文件位置

| 文件 | 作用 |
|---|---|
| `.env` | 模型接口与密钥 |
| `config/prompts.toml` | 提示词配置 |
| `config/mcp.json` | MCP 服务配置 |
| `config/memory.toml` | 长期记忆配置 |
需要了解项目内部设计时，请阅读 `docs/` 目录中的学习文档。

## 6. 文件夹结构

```text
Agent_Harness/
├─ config/                         # 项目配置文件
├─ docs/                           # 项目学习文档
├─ mcps/                           # MCP测试工具，可以把自己编写的mcp放置在此文件夹下，并在/config/mcp.json中配置
├─ skills/                         # 将skills放置在此处即可
├─ src/                            # 项目源码
├─ .env.example                    # 环境变量示例
├─ main.py                         # 项目启动入口
├─ pyproject.toml                  # 项目与打包配置
├─ README.md                       # 环境配置与启动说明
└─ requirements.txt                # Python 依赖列表
└─ 
```
