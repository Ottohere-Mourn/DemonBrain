> **zyk 跑本次 v1.8 主榜请先读 [infer/HANDOFF_ZYK.md](infer/HANDOFF_ZYK.md)。**
> **唯一题单：[benchmark/v1.8/prompts.jsonl](benchmark/v1.8/prompts.jsonl)，1,078 题、k=1。**
> **以下为旧版 v1.7.1 交接存档，请勿用于本次主榜。**
# DemonBrain v1.7.1 首轮推理与评测交接

## 首轮目标

基于 `benchmark/v1.7.1/prompts.jsonl` 的 **1,265 道纯文本题**，完成三种模型的首轮独立推理并提交完整 JSONL 预测文件：

1. **GPT-6.2 Astra**（配置别名：`gpt-6.2-astra`）
2. **Claude 5.1 Fable**（配置别名：`claude-5.1-fable`）
3. **Kimi 3.1 Pro**（配置别名：`kimi-3.1-pro`）

配置别名用于选择 YAML 配置条目；实际 `model_id`、兼容 API 路由与账号权限由使用方根据服务商当前提供的信息填写和核验。仓库中的 `configs/models.example.yaml` 是脱敏示例，不包含真实密钥。

## 推荐推理设置

- 上下文窗口建议为 **128K**。当前题库单题输入峰值约 **52.8K tokens**。
- 建议 `temperature=0`，便于复现实验。
- 通用输出预算默认约 `32768` tokens；U 类选项题可采用更小预算。E/T/G 等需要输出较长三维坐标结构的题目，应确认服务端允许足够的输出长度。
- 推理器根据输入 Token 估算、模型上下文上限和安全余量动态收缩 `max_tokens`，以降低上下文超限风险。服务端实际输出上限仍由对应提供方决定；若服务端限制较低，长几何结果仍可能截断。
- 建议先执行离线预检，再开始真实推理。

## 配置密钥

推荐将路由和密钥放在未入库的 `configs/models.local.yaml` 或环境变量中。配置模板中给出三种模型别名及对应环境变量示例。不要将密钥写入题面、预测文件、日志或提交内容。

## 离线预检

以下命令只验证 1,265 条请求格式、Token 估算与本地配置，不发送 API 请求：

```bash
python infer/run_infer.py --prompts benchmark/v1.7.1/prompts.jsonl --model gpt-6.2-astra --profiles configs/models.example.yaml --dry-run
```

## 推理与断点续跑

以 GPT-6.2 Astra 为例：

```bash
python infer/run_infer.py --prompts benchmark/v1.7.1/prompts.jsonl --model gpt-6.2-astra --profiles configs/models.local.yaml --run-root runs/gpt-6.2-astra --concurrency 4 --context-limit 131072 --temperature 0
```

按相同命令、配置别名和 `--run-root` 重启即可从已有结果与缓存中续跑。其他模型使用对应别名，并由服务商配置填写可用的实际 `model_id` 和路由。

## 官方判分命令

1. 离线执行 U/E/T 真值判分与 G 几何预检（支持全量或抽样子集）：

   ```bash
   python eval/evaluate.py --predictions <path/to/predictions.jsonl>
   ```

2. 显式启用 G 支柱多模态 Judge，按仓内 216 条 Rubric 进行四视图盲评：

   ```bash
   python eval/evaluate.py --predictions <path/to/predictions.jsonl> --g-judge-model <judge_model_name> --profiles configs/models.local.yaml
   ```

3. 仅报告实际提交子集，不计算未提交题为零的全库折算分：

   ```bash
   python eval/evaluate.py --predictions <path/to/predictions.jsonl> --subset-only
   ```

默认情况下 G 支柱不请求 Judge API，而是报告 Stage-1 合法率并离线渲染四视图。只有明确传入 `--g-judge-model` 且提供相应兼容路由和密钥后，才会调用多模态 Judge。

`Valid Parse Rate` 是协议解析与几何合法率；`Task Score` 是对照官方答案或真值几何得到的任务得分。对不足 1,265 条的预测，默认同时列出按实际提交题计算的 `Evaluated Subset Score` 与将未提交题记零的 `Full-1265 Score`，并报告覆盖率。

## 结果文件与回传检查

每条预测 JSONL 建议保留以下字段：

- `item_id`：与正式清单一致的唯一题目 ID；
- `raw_response`：服务端原始文本响应；
- `visible_answer`：剥离思维链后的可评分回答；
- `reasoning_content` 与 `think_block`：服务端返回时保留；
- `finish_reason` 与 `usage`：用于核查截断和 Token 消耗；
- `provider_model`：实际提供方模型标识。

评测器也兼容常见路由字段，如 `content`、`response`、`prediction`、`output`、`answer` 和 OpenAI `choices[0].message.content`。回传前请核对题目 ID 唯一性、缺失/额外题目、截断记录、JSON 闭合率、使用的模型 ID 与配置，以及评测报告中的覆盖率、合法率和真实任务得分。
