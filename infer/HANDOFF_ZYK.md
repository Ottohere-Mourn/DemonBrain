# zyk：DemonBrain v1.8 主榜 GPT 推理

## 1. 环境与凭据

在仓库根目录用 Python 3.10+：`python -m pip install -r requirements.txt`。
设置环境变量 `OPENAI_API_KEY`；可选 `OPENAI_BASE_URL`（API 根地址，含 `/v1`）。
脚本不读取 `.env`、不需要 GPU 或真值；切勿回传密钥。
以下命令中的 `YOUR_EXACT_MODEL_SNAPSHOT` 换成实际服务可用的精确模型 ID。
默认 Chat Completions；若服务要求 Responses，两条命令均加 `--api-mode responses`。
可选 `--reasoning-effort high`（仅当快照支持；不填则用服务端默认）。
换快照、接口、端点、effort 或输出预算时必须换 `--run-alias`。

## 2. 先跑固定 5 题冒烟

```bash
python infer/run_gpt_v18.py --model YOUR_EXACT_MODEL_SNAPSHOT --run-alias astra_main_v18 --smoke 5 --concurrency 2
```

必查 `outputs/v1.8/astra_main_v18/predictions.jsonl` 中 5 条记录：
1. `visible_answer` 非空，且模型快照 `provider_model` 与预期一致。
2. `status=OK`、`finish_reason=stop`；若 `length` 或拒答/过滤，先反馈负责人。
3. `usage.completion_tokens` 与 `usage.completion_tokens_details.reasoning_tokens`
   均为服务端真实整数，`usage_missing_fields=[]`；缺失不得填 0。
冒烟 length 会原样保留，恢复不会为获取更好答案而重采样。
参数/配额 400 会打印脱敏后的服务端错误并停止后续排队，不会降额。
可先加 `--dry-run` 做零模型调用校验（不写输出、不需 key）。

## 3. 全量与中断恢复：同一条命令

```bash
python infer/run_gpt_v18.py --model YOUR_EXACT_MODEL_SNAPSHOT --run-alias astra_main_v18 --concurrency 3 --resume
```

只跑主榜 **1,078 题、k=1 单次纯文本推理**。冒烟已完成题会复用；
断连后原样执行上面命令，正常终态（包括 length）跳过，ERROR 重试。
禁止 tools/Code Interpreter/Web Search；脚本保留原始 system/user 文本。
唯一输入 `benchmark/v1.8/prompts.jsonl`，LF 规范化 SHA-256 必须为：
`8b0f0b76f80e4c281e8807fce9d9bffadeb57c2c41b9945f0db741afb9ec1af3`。
默认输出预算 65,536，不扣上下文余量、不静默降额、不发送 temperature。
确认服务真实上下文可同时容纳最长输入和输出预算；不能虚报容量。
非流式默认读取超时 3,600 秒，可用 `--read-timeout` 调整。
每题原子保存至 `records/`；JSONL 在本轮结束/正常中断时汇总。
Ctrl+C 会等待已发送请求落盘；强杀后先确认旧进程退出，才能清理残留锁。
完整成功应 `summary.ok=1078`；检查 errors、length、usage 缺失与空回答数。
无需 Pass@8、预算扫描、本地几何评分、四视图渲染或 GPT-4o Judge。

## 4. 打包回传

只需回传以下两文件（可压缩），保留全部字段与原始 envelope：
- `outputs/v1.8/astra_main_v18/predictions.jsonl`
- `outputs/v1.8/astra_main_v18/run_meta.json`

负责人统一进行确定性评分、G 渲染/Judge 与 65K 敏感性统计。
不要回传 `.env` / API key；`records/` 是本地恢复缓存，保留至验收完成。
