# 运维文档：cron 回合的记忆三旋钮（turn_author / memory_query / memory_write）

> 2026-12-08 补（12-07 评审 M-25/D3）。cron 任务的记忆行为由**任务记录上的三个运维手写字段**控制，
> 模型写不进、分发重合并丢不掉（都不在 `JOB_DEFINITION_FIELDS` 里）。缺省 = 历史 fail-open 行为。

## 三个旋钮

| 字段 | 形状 | 作用 | 缺失/不可用时 |
|---|---|---|---|
| `turn_author` | `{"id", "name"?, "is_bot"?}` | 回合以谁的身份跑：记忆按它归属（等价平台回合的发送者） | 回合无身份——多用户记忆库读侧拿不到 persona（混合读），回合尾 sync 400 |
| `memory_query` | 字符串 | 替代整条 cron 消息作为记忆召回 query（任务书全文会饱和 FTS、召回自 echo） | 用整条消息召回（自 echo 回潮） |
| `memory_write` | `{"mode": "none"}` 或 `{"mode": "output_only", "label": "…"}` | 捕获策略：none=整回合不捕获；output_only=user 侧换 label 只留产出 | **全量捕获**（fail-open：任务书整条进库） |

- 三个都**只由运维手写**进 job 记录；`create_job` 与模型侧 cron 工具的固定字段列表都不含它们。
- 值不可解析（坏 shape）时：丢弃 + `WARNING` 点名 job 与字段，行为回落缺省（投递优先于记忆卫生）。
- **ABI 丢弃告警（2026-12-08 起）**：agent 的 `run_conversation` 签名不收某个旋钮时，调度器
  `WARNING` 一行点名 `DROPPED` 与回落行为。看到它 = 配置与代码断层（2026-12-06/07 的 facade
  回归就是这么静默丢了两个旋钮 ~18h），先查部署面再查配置。

## 新建 cron 任务建议三件套

`turn_author`（必带，否则身份缺位）+ `memory_query`（短检索词）+ `memory_write`（简报/巡检类
`none`、周报类 `output_only`）。三个字段经 `cron/scheduler.py` 的 ABI 探测传给
`agent.run_conversation`，转发链 = facade → conversation_loop → `build_turn_context`（暂存）
→ 回合尾 `sync_all(memory_write=, turn_author=)` / `prefetch_all(memory_query)`。
读侧（召回身份）是独立一跳：`turn_context` 把暂存的 `turn_author` 经
`on_turn_start(author_id=…)` 喂给记忆层（12-08 复审 Info 3：这一跳有单元钉
`tests/agent/test_turn_context.py`，端到端转发钉在 `test_memory_knob_end_to_end.py`）。

## 测试与变异账

- 端到端行为钉：`tests/agent/test_memory_knob_end_to_end.py`（真 facade / 真循环 /
  真 build_turn_context，桩只换记忆侧；含同人回合双暂存重置）+ 真 `MemoryManager`→记录
  provider 钉最后一跳。
- 调度器侧钉：`tests/cron/test_cron_turn_author.py`、`tests/cron/test_cron_memory_plumbing.py`
  （含丢弃告警两钉）；公开 ABI 探测钉在 `TestPublicRunConversationAbi`。
- **变异清单归档惯例（2026-12-08 起）**：凡「N/N 变异全杀」的验收声明，变异定义（文件/正则/
  替换/期望命中数）与跑账输出随提交或评审目录归档、可复跑——只报数字不出清单的账不可信
  （2026-12-07 评审 M-26 的教训：旧账无法复核）。
