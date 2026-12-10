# DemonBrain v1.7.1 首轮推理交接

## 目标

对 `benchmark/v1.7.1/prompts.jsonl` 中的 1,265 道纯文本请求完成首轮模型推理，并回传每个模型的完整 JSONL 结果。主榜请求不包含输入图片。

首轮探底模型：

1. **GPT-6.2 Astra**（配置别名：`gpt-6.2-astra`）
2. **Claude 5.1 Fable**（配置别名：`claude-5.1-fable`）
3. **Kimi 3.1 Pro**（配置别名：`kimi-3.1-pro`）

配置别名用于选择 `configs/models.example.yaml` 中的条目。实际 `model_id` 和兼容 API 端点按服务商账户当前提供的名称填写；尤其 Claude 与 Kimi 的模型 ID 可能因服务商网关而异，运行前应核对服务商控制台，不要猜测或复用其他网关配置。

## 推理参数建议

- 上下文窗口：建议至少 **128K tokens**。清单记录的最大单题输入估算约 **52.8K tokens**。
- `temperature=0`，以获得可复现的确定性输出。
- 推理脚本默认 `max_tokens=32768`；对 U 类选择题会根据任务类型采用较低输出预算。E/T/G 需要输出较长三维结构，建议保留默认预算，并确认所用端点允许至少 32K 输出。
- 脚本根据输入 Token 估算、上下文上限和安全余量动态收缩 `max_tokens`，并针对上下文超限错误重试。若服务商最大输出限制低于请求预算，需在本地配置中按其限制调整；长坐标输出仍可能因服务商输出上限而截断。

配置模板只含中性占位端点。请在本机创建不入库的 `configs/models.local.yaml`，或通过环境变量提供连接信息：

| 模型别名 | 端点环境变量 | 密钥环境变量 | 模型 ID 环境变量 |
|---|---|---|---|
| `gpt-6.2-astra` | `GPT62_ASTRA_BASE_URL` | `GPT62_ASTRA_API_KEY` | 配置项 `model_id`；如需覆盖，请使用服务商实际 ID |
| `claude-5.1-fable` | `CLAUDE_FABLE_BASE_URL` | `CLAUDE_FABLE_API_KEY` | `CLAUDE_FABLE_MODEL_ID` |
| `kimi-3.1-pro` | `KIMI_PRO_BASE_URL` | `KIMI_PRO_API_KEY` | `KIMI_PRO_MODEL_ID` |

密钥只通过环境变量或本地忽略的配置文件提供，禁止写入公开仓库、预测 JSONL 或日志。

## 离线预检

先运行 dry-run。此步骤不发起 API 请求，并会报告条数、重复 ID、Token 估算和输出预算：

```bash
python infer/run_infer.py \
  --prompts benchmark/v1.7.1/prompts.jsonl \
  --model gpt-6.2-astra \
  --profiles configs/models.example.yaml \
  --dry-run
```

期望摘要为 1,265 个唯一请求、`api_calls: 0`、`network_used: false`。对其他模型只需替换 `--model` 配置别名。

## 启动与断点续跑

以 GPT-6.2 Astra 为例，先设置端点与密钥，再启动推理：

```bash
export GPT62_ASTRA_BASE_URL="https://<provider-endpoint>/v1"
export GPT62_ASTRA_API_KEY="<your-key>"
python infer/run_infer.py \
  --prompts benchmark/v1.7.1/prompts.jsonl \
  --model gpt-6.2-astra \
  --profiles configs/models.local.yaml \
  --run-root runs/gpt-6.2-astra \
  --concurrency 4 \
  --context-limit 131072 \
  --temperature 0
```

Claude 和 Kimi 分别设置其表格中的端点、密钥与模型 ID 环境变量，并将 `--model` 改为对应别名。断点续跑时使用完全相同的命令和 `--run-root`；已完成且缓存键相同的请求会复用，未完成或失败项目会继续处理。可先降低并发数以满足服务商速率限制。

## 结果格式与回传检查

结果 JSONL 每行对应一个 `item_id`，保留以下字段：

- `item_id`
- `raw_response`：服务商原始文本响应
- `visible_answer`：剥离思维链包装后的答案文本
- `reasoning_content` 与 `think_block`（服务商有返回时保留）
- `finish_reason`
- `usage`（服务商返回的 Token 用量字段）
- `provider_model`

回传前请检查：

1. 文件行数与清单题数一致，且 `item_id` 无重复、无缺失；
2. `finish_reason` 中不存在未处理的截断项，E/T/G 输出没有被截断在未闭合 JSON 中；
3. 保存原始预测文件及脚本生成的运行摘要，注明模型别名、服务商实际模型 ID、并发、起止时间及失败重试数；
4. 不要把 API 密钥、私有真值或 Judge Rubric 与预测文件一并回传。

发布包不含真值。需要本地评分时，评测方会在隔离环境中通过 `--truth-dir` 或 `--truth` 单独挂载私有侧车。
