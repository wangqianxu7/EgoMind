# EgoMind Implementation Optimization Pipeline

## 1. 目标与范围

EgoMind 的目标是在 Ego4D风格的第一人称流式视频上，构建分层意图推理 benchmark：

- **Descriptive**：当前看到了什么；
- **Explanatory**：当前动作反映了什么目标、信念或意图；
- **Predictive**：基于当前意图，下一步最可能执行什么动作；
- **Counterfactual**：条件发生改变后，意图与行动计划如何更新。

本实施方案基于仓库现有的 Route B 继续优化，不推翻已有代码。近期范围只覆盖：

1. 源视频与标注预处理；
2. LLM/VLM 场景发现与分维度路由；
3. QA 生成、流式时间标注与 benchmark 打包；
4. 可视化人工审核。

模型评测、训练集划分和 leaderboard 暂不在本阶段展开。

## 2. 当前实现基线

仓库已经具备以下链路：

```text
select_source_clips.py
  -> data/source_clips.jsonl
  -> synthesize_egotom_qa.py
  -> data/synth_trials.jsonl
  -> pack_streaming_benchmark.py
  -> data/streaming_benchmark.jsonl
  -> build_streams.py
  -> data/videos/*/stream_2fps.mp4
  -> FastAPI review UI
```

现有模块可继续复用：


| 模块                                      | 当前作用                                            | 后续定位          |
| --------------------------------------- | ----------------------------------------------- | ------------- |
| `egomind/source_clips.py`               | 选择 5–20 分钟完整 Ego4D 视频                           | 保留，补充可配置过滤和统计 |
| `egomind/egotom_prompts.py`             | 从 narration 合成 Goal / Belief / Action           | 保留为意图候选生成器之一  |
| `egomind/questions.py`                  | 用 narration 事件生成 D/P，用 EgoToM transition 生成 E/C | 重构为四个独立生成器    |
| `egomind/pack.py`                       | 打包 WAIT/COMMIT 流式会话                             | 保留，修正时间字段语义   |
| `app/server.py`、`app/static/index.html` | 视频、时间轴与 QA 审核                                   | 扩展为可编辑审核界面    |


当前主要缺口：

1. 尚无真正的 VLM 视频解析和 Scene Router，D/P 主要由 narration 间隔规则触发，E/C 主要绑定单个 EgoToM transition。
2. `relevant_intervals` 同时承担证据区间和合法回答区间，后续难以区分“看哪里”和“何时回答”。
3. 四类问题没有目标配比，也没有按场景适合度分配生成预算。
4. Counterfactual 的 belief/action 主要由 LLM 合成，缺少“干预是否有效、重规划是否合理”的独立验证。
5. UI 的 `revise` 只能记录备注，不能保存修改后的问题、答案、时间和标签。
6. 最终 pack 只检查 `auto_ok`，尚未把人工审核结果作为正式准入条件。
7. 论文仍描述旧的五分钟 summary-window 路线，与当前 5–20 分钟 full-video 实现存在漂移。



## 3. 目标数据流

```text
Ego4D full video + narration + GoalStep
  -> source stream selection
  -> VLM event timeline
  -> LLM intent timeline
  -> dimension-aware Scene Router
  -> D / E / P / C candidate generation
  -> automatic validation
  -> visual human review
  -> reviewed EgoMind benchmark package
```

建议中间产物如下：

```text
data/source_clips.jsonl          # 已有：源 stream
data/scene_candidates.jsonl      # 新增：事件、状态、意图和场景适合度
data/qa_candidates.jsonl         # 新增：尚未人工确认的四类 QA
data/human_review.jsonl          # 优化：逐题审核与修改记录
data/stream_manifest.jsonl       # 已有：编码后视频清单
data/streaming_benchmark.jsonl   # 优化：仅包含审核通过的题
data/run_manifest.json           # 新增：配置、模型、prompt 和代码版本
```



## 4. 阶段一：源视频与时间线预处理



### 4.1 保留现有 full-video 路线

继续以 5–20 分钟完整 Ego4D mp4 为一个 stream。一个 `vuid` 可以有两个 narration pass，但必须保留：

- `vuid`：原始视频身份；
- `cuid`：`vuid + narration_pass`；
- `clip_start_time`、`clip_end_time`；
- narration 的绝对时间与 stream 相对时间；
- 视频时长、narration 密度、camera-wearer 比例；
- 源数据及处理版本。



### 4.2 优先修正

1. 让 `configs/data.yaml` 中的 narration 密度参数真正传入 `passes_full_video_stream_filter()`，避免配置项只展示但不生效。
2. 不再因为整段视频出现一条 `#unknown/#unsure` 就淘汰整条长视频；改为给相关局部区间加 `uncertain=true`，Scene Router 跳过这些区间。
3. 在 `select_source_clips.py` 输出过滤前后统计，包括拒绝原因、视频时长分布和 narration 密度分布。
4. 为每次运行写入 `run_manifest.json`：随机种子、配置哈希、git commit、输入标注版本和模型版本。



### 4.3 验收标准

- 同一配置重复运行时 `source_clips.jsonl` 完全一致；
- 所有 narration 时间均位于 `[0, clip_duration]`；
- 所有本地视频均通过 ffprobe，且记录时长与输出误差小于 0.1 秒；
- 配置中每个过滤阈值均有测试覆盖。



## 5. 阶段二：LLM/VLM 场景发现与路由

这是当前项目最重要的新增阶段。不要先生成问题再寻找视频证据，而应先寻找适合出题的场景。

### 5.1 VLM 事件时间线

新增：

```text
egomind/scene_mining.py
egomind/scene_prompts.py
scripts/mine_scene_candidates.py
```

VLM 打标沿用 EyeWO ESTP-Gen：默认以 distinctive `#C` narration 为中心开短窗（宽度 `clamp(beta/alpha, 2s, 8s)`，`alpha=4.9`，`beta` 为该视频旁白间隔均值），窗内按 2 FPS 取帧，再 mid-bin 下采样到最多 8 张（vLLM `--limit-mm-per-prompt` 图像上限）。Prompt 要求第一人称、只写可见内容、按连续动作合并而不是逐帧描述，并展开旁白中的颜色/空间/手部/状态。`--window-mode sliding` 可退回 8s 滑窗做消融。输出结构化事件：

```json
{
  "event_id": "...",
  "start": 120.0,
  "end": 136.0,
  "actor": "C",
  "action": "opens the refrigerator",
  "objects": ["refrigerator"],
  "state_before": "closed",
  "state_after": "open",
  "visibility": 0.92,
  "uncertain": false
}
```

相邻窗口的重复事件需要按时间重叠、action/object 相似度合并，最终得到单一事件时间线。

### 5.2 LLM 意图时间线

LLM 读取事件时间线、Ego4D narration、GoalStep 和现有 EgoToM 输出，形成：

```text
Goal -> Sub-goal -> Immediate Intent -> Action -> Outcome
```

每个意图候选必须关联至少一个观察证据区间，并标记来源：

- `observed`：直接来自视频或 narration；
- `derived`：由状态变化和动作关系推导；
- `generated`：仅由 LLM 提议，必须人工验证。



### 5.3 Scene Router

为每个候选场景分别计算四类适合度，不要求同一场景同时覆盖四类题。


| 类型             | 适合生成的条件                | 推荐题量 |
| -------------- | ---------------------- | ---- |
| Descriptive    | 动作、对象和状态清晰可见           | 15%  |
| Explanatory    | 动作具有明确目标导向，并有上下文支持意图推断 | 35%  |
| Predictive     | 关键动作尚未发生，但前缀中已有可预测线索   | 35%  |
| Counterfactual | 原目标和前置条件明确，且存在合理替代计划   | 15%  |


Router 输出每类分数和原因：

```json
{
  "scene_id": "...",
  "scores": {
    "descriptive": 0.81,
    "explanatory": 0.94,
    "predictive": 0.76,
    "counterfactual": 0.22
  },
  "selected_types": ["explanatory", "predictive"],
  "reason": "goal-directed action with visible preparation cues"
}
```

初期用规则与 LLM judge 混合路由：规则保证时间和可见性约束，LLM judge 判断意图价值。不要只用单次 LLM 自评分。

### 5.4 验收标准

- 每个入选场景都有可回放的证据区间；
- 同一事件允许进入多个维度，但四类题拥有独立的提问时间；
- 随机抽取 100 个候选，人工判断“适合出题”的通过率达到 80% 后再扩大规模；
- Router 的拒绝原因可统计、可复现。



## 6. 阶段三：四类 QA 生成与流式打包



### 6.1 拆分四个生成器

将 `egomind/questions.py` 拆分为：

```text
egomind/questions/descriptive.py
egomind/questions/explanatory.py
egomind/questions/predictive.py
egomind/questions/counterfactual.py
egomind/questions/common.py
```

四类问题使用不同时间锚点：


| 类型  | 提问时刻                   | 答案依据                        |
| --- | ---------------------- | --------------------------- |
| D   | `t_D`：动作正在发生且视觉清晰      | 当前或局部视频窗口                   |
| E   | `t_E`：动作与上下文已经足以推断意图   | 一个或多个历史证据区间                 |
| P   | `t_P`：目标动作发生之前         | 只看前缀；答案来自未来 target interval |
| C   | `t_C`：原计划已经明确、关键动作尚未执行 | 视频前缀加文本干预条件                 |




### 6.2 明确区分时间字段

替换当前含义模糊的单一 `relevant_intervals`：

```json
{
  "query_time": 120.0,
  "earliest_answerable_time": 126.0,
  "evidence_intervals": [[80.0, 92.0], [118.0, 126.0]],
  "valid_response_intervals": [[126.0, 132.0]],
  "target_interval": [132.0, 140.0]
}
```

- `evidence_intervals`：人或模型需要观察的证据；
- `valid_response_intervals`：ESTP 风格的合法回答时间；
- `target_interval`：Predictive 的未来真值区间；
- `earliest_answerable_time`：最早允许 COMMIT 的时刻。

`pack.py` 应使用 `valid_response_intervals` 生成 WAIT/COMMIT，而不是把证据区间当作回答区间。

### 6.3 各维度生成原则

**Descriptive**

- 保留现有 narration-event 方法作为候选生成器；
- 用 VLM 确认动作确实可见，而不是仅相信 narration；
- 问题应明确“当前”所对应的时间，避免在动作发生前六秒问“at this moment”。

**Explanatory**

- 作为 EgoMind 的核心题型，优先生成 Goal、Sub-goal 和 Immediate Intent；
- 答案需要至少一个行为证据和一个上下文/状态证据；
- 增加 text-only blind check，过滤纯常识可答问题。

**Predictive**

- 问题必须在目标动作之前提出；
- 记录固定预测尺度，例如 `next_atomic_action`、`next_goal_step`；
- 对高 branchiness 场景允许多个可接受答案，或将其标记为 ambiguous，而不是强制唯一答案。

**Counterfactual**

- 只从清晰的状态前置条件生成干预；
- 优先使用工具不可用、对象缺失、前置动作失败、目标变化等可解释干预；
- 输出 `original_state`、`intervention`、`updated_intent`、`replanned_action`；
- LLM 生成的重规划必须由第二个 judge 和人工审核确认。



### 6.4 自动质量控制

每道候选题在进入 UI 前完成：

1. schema 与时间范围校验；
2. 正确答案唯一性或可接受答案集合校验；
3. 选项长度与语言风格检查；
4. text-only blind check；
5. single-frame check；
6. Predictive future-leakage check；
7. 近重复问题和近重复选项过滤；
8. D/E/P/C 配比采样。



### 6.5 BenchmarkItem schema

建议使用 Pydantic 统一 schema，并增加 `schema_version`：

```json
{
  "schema_version": "egomind-0.2",
  "item_id": "...",
  "cuid": "...",
  "vuid": "...",
  "task_type": "explanatory",
  "subtype": "immediate_intent",
  "question": "Why is C opening the refrigerator?",
  "choices": ["...", "...", "...", "..."],
  "answer_index": 1,
  "acceptable_answers": ["..."],
  "query_time": 120.0,
  "earliest_answerable_time": 126.0,
  "evidence_intervals": [[80.0, 92.0], [118.0, 126.0]],
  "valid_response_intervals": [[126.0, 132.0]],
  "target_interval": null,
  "intent": {
    "goal": "prepare food",
    "subgoal": "retrieve an ingredient",
    "immediate_intent": "get milk"
  },
  "provenance": {
    "scene_model": "...",
    "generator_model": "...",
    "prompt_version": "..."
  }
}
```



### 6.6 验收标准

- 所有题满足 `query_time <= earliest_answerable_time`；
- 所有时间区间位于视频范围且有明确语义；
- Predictive 的 `query_time < target_interval.start`；
- Counterfactual 必须包含完整干预和重规划字段；
- 最终候选集的题型分布接近 15/35/35/15；
- benchmark 打包只读取通过自动检查且人工审核通过的版本。



## 7. 阶段四：可视化人工审核

保留当前三栏 UI，重点增加“可编辑”能力：

- 视频播放器与逐帧跳转；
- 时间轴同时显示 query、evidence、valid response、future target；
- 显示事件时间线与 Goal/Intent/Action；
- 可编辑 question、choices、answer、intent 和时间区间；
- `keep / revise / drop / ambiguous`；
- 保存 reviewer、修改前后版本、时间戳和备注。

审核记录建议改为 append-only JSONL 或 SQLite，避免多人同时写 `human_review.json` 时互相覆盖。

正式打包规则：

```text
auto_ok == true
AND human_verdict == keep
AND edited_version schema valid
```

`revise` 题只有完成修改并重新校验后才能进入 benchmark；`drop` 和未审核题不得进入正式输出。

## 8. 推荐实施顺序



### P0：统一数据契约

- 新增 Pydantic schema 和 `schema_version`；
- 拆分 evidence / valid response / target interval；
- 配置 fps、路径、密度阈值，移除脚本中的硬编码；
- 修正文档中 summary-window 与 full-video 的不一致。



### P1：场景发现 MVP

- 实现 VLM event timeline；
- 实现 LLM intent timeline；
- 生成 `scene_candidates.jsonl`；
- 人工抽查 100 个候选，调整 Router。



### P2：重构 QA 生成

- 拆分 D/E/P/C 生成器；
- 按维度独立选择时间锚点；
- 加入 blind、single-frame、future-leakage 检查；
- 生成 `qa_candidates.jsonl`。



### P3：审核闭环

- UI 支持修改 QA 和时间区间；
- 审核记录改为 append-only；
- pack 脚本只导出审核通过的题；
- 生成 benchmark index 和 provenance manifest。



### P4：小规模端到端验证

先使用 20–50 条 full streams：

```bash
export PYTHONPATH=.
python scripts/select_source_clips.py
python scripts/mine_scene_candidates.py --limit 50
python scripts/generate_qa_candidates.py --limit 50
python scripts/build_streams.py --clips data/source_clips.jsonl --limit 50
python -m uvicorn app.server:app --host 0.0.0.0 --port 7860
# 人工审核完成后
python scripts/pack_streaming_benchmark.py --reviewed-only
python scripts/validate_benchmark.py
```

小规模数据通过以下检查后再扩大：

- Scene Router 人工有效率不低于 80%；
- 自动检查通过的题中，人工 keep/revise 后可用率不低于 70%；
- 每类至少有足够样本检查时间分布和问题多样性；
- 不存在同一问题绑定错误时间、未来泄漏或审核结果未生效的问题。



## 9. 测试补全

现有单元测试均可保留，并新增：

```text
tests/test_windows.py
tests/test_scene_router.py
tests/test_benchmark_schema.py
tests/test_time_intervals.py
tests/test_review_gate.py
tests/test_end_to_end_fixture.py
```

其中端到端 fixture 应使用一个短的合成视频和固定 LLM/VLM mock，验证：

```text
source -> scene -> QA -> review -> pack
```

现有 `test_streaming_protocol.py` 在 benchmark 文件不存在时会直接跳过，CI 中应增加一个固定 fixture，确保 pack 路径始终被实际执行。

## 10. 完成定义

本轮实现优化完成的标准是：

1. EgoMind 不再依赖单个 transition 为四类问题统一出题；
2. LLM/VLM 能先识别场景，并为不同维度独立选择提问时刻；
3. Explanatory 和 Predictive 成为主要题型，D/C 提供基础与高难度诊断；
4. 证据区间、合法回答区间和预测目标区间语义分离；
5. 人工可以在 UI 中直接修改 QA 和时间标签；
6. 只有通过自动检查和人工审核的题才能进入正式 benchmark；
7. 任意 benchmark item 都能追溯到源视频、场景候选、生成模型、prompt 和审核记录。

