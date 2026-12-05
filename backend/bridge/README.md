# FIRE Agent frontend bridge

aiohttp 服务将网页请求接到 backend/src/fire_agent 中的同一个 FIREAgent。

- deep：最多 40 个动作步骤；工具由 backend/configs/qa/fin_deepsearch_sft.yaml 决定。
- fast：无外部研究工具，单轮回答协议。
- NDJSON 事件：run_started、step、evidence、answer_delta、done、error。
- 独立工作子进程，可通过 DELETE /v1/research/{run_id} 取消。
- 默认地址：127.0.0.1:4182。

安装依赖并替换密钥后：

~~~bash
cd '/Users/ytchen/projects/ai study/agent/最新金融智能体'
backend/.venv/bin/python backend/bridge/fire_agent_bridge.py \
  --host 127.0.0.1 --port 4182 --env-file .env.local_mintcu
~~~

也可在根目录执行 ./start_latest_finagent.sh。加 --check 只做本机检查。

默认配置与前端共用根目录 .env.local_mintcu。FIRE_AGENT_BRIDGE_TOKEN 用于前后端 bridge 鉴权。密钥位置见根目录《本机配置与密钥位置.md》。

Mint-Ag 是产品名称，内部模型 ID 仍为 mint-sg。实际模型和端点由配置决定。
