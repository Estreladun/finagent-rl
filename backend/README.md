# FIRE Agent 后端

本机项目：/Users/ytchen/projects/ai study/agent/最新金融智能体

- 主包：backend/src/fire_agent。
- HTTP bridge：backend/bridge/fire_agent_bridge.py，默认 127.0.0.1:4182。
- 本机环境：backend/.venv；原 backend/venv 保留但不作为首选。
- 配置优先级：显式参数 / FIRE_AGENT_ENV_FILE → 根目录 .env.local_mintcu → 根目录 .env.local → backend/.env。
- 评测配置：backend/configs/qa；数据集、模型权重需要另行提供。
- bridge 日志：backend/logs；评测/训练输出由 CLI 参数指定。
- 依赖清单：backend/requirements.txt；Tushare 功能另需 tushare，训练另需 transformers/peft/Slime 等对应依赖。

请阅读根目录《启动必看.md》和《本机配置与密钥位置.md》。

运行 CLI 时，可从 backend 目录用 .venv/bin/python -m fire_agent.cli；未安装本包时需要设置 PYTHONPATH=src。正式使用可通过 .venv/bin/python -m pip install -e . 安装包。
