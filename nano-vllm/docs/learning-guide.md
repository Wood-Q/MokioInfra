# Nano-vLLM 学习导读

这份导读用于从 infra/LLM serving 视角阅读 `nano-vllm`。本次注释只覆盖核心离线推理链路，目标是解释调用关系和关键概念，不改变运行逻辑。

## 阅读顺序

1. `nanovllm/llm.py`
   - `LLM` 只是 `LLMEngine` 的外部 API 包装。
   - 用户代码通常只需要创建 `LLM(...)` 并调用 `generate(...)`。

2. `nanovllm/engine/llm_engine.py`
   - 把 prompt 编码成 token。
   - 创建 `Sequence`，放进 `Scheduler`。
   - 循环执行 `schedule -> ModelRunner.run -> postprocess`。
   - 管理 tensor parallel 子进程。

3. `nanovllm/engine/sequence.py`
   - 表示一条请求。
   - `token_ids` 包含 prompt 和 completion。
   - `block_table` 是请求到 KV cache block 的映射。
   - `num_cached_tokens` 表示已有 KV cache 覆盖了多少 token。

4. `nanovllm/engine/scheduler.py`
   - `waiting` 队列存放还没完成 prefill 的请求。
   - `running` 队列存放进入 decode 阶段的请求。
   - 优先调度 prefill；如果没有 prefill，才做 decode。
   - KV cache 不够时会 preempt 请求，把它放回 waiting。

5. `nanovllm/engine/block_manager.py`
   - 管理固定大小的 KV cache block。
   - 通过 `hash_to_block_id` 支持 prefix cache。
   - 通过 `ref_count` 支持多个请求共享相同前缀 block。

6. `nanovllm/engine/model_runner.py`
   - 加载模型。
   - 分配 GPU KV cache。
   - 准备 prefill/decode 的张量输入。
   - 执行模型前向和采样。
   - 可选使用 CUDA Graph 优化 decode。

## 一次请求的生命周期

1. 用户调用 `LLM.generate(prompts, sampling_params)`。
2. `LLMEngine.add_request` 把每个 prompt 转成 `Sequence`，进入 `Scheduler.waiting`。
3. `Scheduler.schedule` 先做 prefill：
   - 查找 prefix cache。
   - 分配或复用 KV cache blocks。
   - 控制本轮 batch token 数不超过 `max_num_batched_tokens`。
4. `ModelRunner.run` 执行模型前向，并采样出下一 token。
5. `Scheduler.postprocess` 更新 KV cache hash、请求状态和输出 token。
6. prompt 全部 prefill 完后，请求进入 `running`。
7. decode 阶段每轮每个请求生成一个 token，直到 EOS 或达到 `max_tokens`。

## 关键概念

- Prefill：处理 prompt 的阶段，通常一次处理多个 token，主要消耗 attention 计算。
- Decode：自回归生成阶段，每条请求每轮追加一个 token。
- KV cache：缓存每层 attention 的 key/value，避免生成新 token 时重复计算历史 token。
- Block table：逻辑请求到物理 KV cache block 的映射。
- Prefix cache：不同请求共享相同 prompt 前缀时，可以复用已算好的 KV block。
- Chunked prefill：长 prompt 分多轮 prefill，降低单轮显存和 batch token 压力。
- Preemption：KV cache 不够时，释放某些请求的 block，让请求稍后重新 prefill 或复用 prefix cache。
- Tensor parallel：把模型权重切到多个 GPU rank 上协同推理。
- CUDA Graph：提前捕获固定形状的 decode 计算图，减少 CPU launch overhead。

## CodeGraph 分析记录

本次改动前已在仓库根目录执行：

```bash
rtk codegraph init -i
rtk codegraph node nano-vllm/nanovllm/engine/llm_engine.py
rtk codegraph node nano-vllm/nanovllm/engine/scheduler.py
rtk codegraph node nano-vllm/nanovllm/engine/block_manager.py
rtk codegraph node nano-vllm/nanovllm/engine/sequence.py
rtk codegraph impact LLMEngine
rtk codegraph impact Scheduler
rtk codegraph impact BlockManager
rtk codegraph impact Sequence
```

影响面结论：

- `LLMEngine` 被 `LLM`、`example.py`、`bench.py` 使用。
- `Scheduler` 驱动 `BlockManager`，被 `LLMEngine.step` 调用。
- `BlockManager` 只服务 nano-vLLM 调度器的 KV cache 分配和 prefix cache。
- `Sequence` 是 `LLMEngine`、`Scheduler`、`BlockManager`、`ModelRunner` 的共享请求状态对象。

## 推荐练习

1. 跟踪一个短 prompt：观察它从 `waiting` 到 `running` 再到 `FINISHED` 的状态变化。
2. 构造两个相同前缀 prompt：理解 `BlockManager.can_allocate` 如何返回 cached blocks。
3. 降低 `num_kvcache_blocks`：观察 `Scheduler.preempt` 什么时候触发。
4. 设置 `enforce_eager=True/False`：比较 eager decode 和 CUDA Graph decode 的路径。
