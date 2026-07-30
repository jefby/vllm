# vLLM 软件架构分析

> 分析日期：2025 年 7 月  
> 目标库：vllm-project/vllm（V1 架构主线）

---

## 目录

1. [整体架构概述](#1-整体架构概述)
2. [分层架构图](#2-分层架构图)
3. [核心数据流](#3-核心数据流)
4. [模块详解](#4-模块详解)
    - [4.1 配置系统](#41-配置系统)
    - [4.2 入口层](#42-入口层)
    - [4.3 引擎层](#43-引擎层)
    - [4.4 调度器](#44-调度器)
    - [4.5 执行器](#45-执行器)
    - [4.6 Worker / 模型运行器](#46-worker--模型运行器)
    - [4.7 模型注册与加载](#47-模型注册与加载)
    - [4.8 KV Cache 管理](#48-kv-cache-管理)
    - [4.9 多模态系统](#49-多模态系统)
    - [4.10 分布式系统](#410-分布式系统)
    - [4.11 推测解码](#411-推测解码)
    - [4.12 结构化输出](#412-结构化输出)
    - [4.13 采样系统](#413-采样系统)
    - [4.14 指标与追踪](#414-指标与追踪)
    - [4.15 插件系统](#415-插件系统)
    - [4.16 输入/输出处理](#416-输入输出处理)
5. [设备抽象层](#5-设备抽象层)
6. [并行策略](#6-并行策略)
7. [关键设计模式](#7-关键设计模式)

---

## 1. 整体架构概述

vLLM 是一个高性能、内存高效的大型语言模型（LLM）推理引擎。其 V1 架构采用 **解耦的前后端架构**，核心组件包括：

| 组件 | 职责 |
|------|------|
| **Frontend (LLMEngine/AsyncLLM)** | 接收用户请求，进行预处理（tokenize/多模态处理），管理生命周期 |
| **EngineCore** | 调度循环核心，管理请求队列、KV Cache、执行批次编排 |
| **Executor** | 抽象硬件执行层，支持单进程、多进程、Ray 分布式 |
| **Worker / Model Runner** | 实际加载模型、执行前向传播、KV Cache 管理 |
| **Scheduler** | 智能调度请求，管理 Prefill/Decode 阶段切换 |

### 核心设计哲学

1. **连续批处理**（Continuous Batching）：在迭代级别动态调度请求
2. **PagedAttention**：分页式 KV Cache 管理，消除内部碎片
3. **解耦架构**：Frontend 与 EngineCore 分离，通过 ZMQ 通信
4. **插件化**：Endpoint 插件、统计日志插件等扩展机制

---

## 2. 分层架构图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          用户接口层 (Entrypoints)                             │
│  ┌──────────┐  ┌──────────┐  ┌───────────┐  ┌─────────┐  ┌──────────────┐  │
│  │ OpenAI   │  │ Anthropic│  │ MCP/Tool  │  │  gRPC   │  │   CLI/LLM    │  │
│  │ API      │  │  API     │  │  Server   │  │  Server │  │   (离线)     │  │
│  └────┬─────┘  └────┬─────┘  └─────┬─────┘  └────┬────┘  └──────┬───────┘  │
└───────┼──────────────┼──────────────┼──────────────┼──────────────┼─────────┘
        │              │              │              │              │
┌───────┼──────────────┼──────────────┼──────────────┼──────────────┼─────────┐
│       ▼              ▼              ▼              ▼              ▼         │
│                          前端引擎层 (Engine Frontend)                        │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │         AsyncLLM (Online) / LLM (Offline)                            │   │
│  │  ┌─────────────┐  ┌──────────────┐  ┌─────────────┐                 │   │
│  │  │InputProcessor│  │OutputProcessor│  │Detokenizer  │                 │   │
│  │  └─────────────┘  └──────────────┘  └─────────────┘                 │   │
│  └────────────────────────────┬─────────────────────────────────────────┘   │
└───────────────────────────────┼─────────────────────────────────────────────┘
                                │ ZMQ / IPC
┌───────────────────────────────┼─────────────────────────────────────────────┐
│                               ▼                                             │
│                    引擎核心层 (EngineCore)                                    │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │   EngineCore                                                         │   │
│  │  ┌──────────────────┐  ┌──────────────────┐                        │   │
│  │  │    Scheduler      │  │   KV Cache       │                        │   │
│  │  │  ┌──────────────┐ │  │   Manager        │                        │   │
│  │  │  │ RequestQueue │ │  │  ┌────────────┐  │                        │   │
│  │  │  │ Schedule()   │ │  │  │ BlockTable │  │                        │   │
│  │  │  │ Preempt()    │ │  │  │ Alloc/Free │  │                        │   │
│  │  │  └──────────────┘ │  │  └────────────┘  │                        │   │
│  │  └──────────────────┘  └──────────────────┘                        │   │
│  └────────────────────────────┬─────────────────────────────────────────┘   │
└───────────────────────────────┼─────────────────────────────────────────────┘
                                │
┌───────────────────────────────┼─────────────────────────────────────────────┐
│                               ▼                                             │
│                      执行器层 (Executor)                                      │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│  │UniProcExecutor│  │MultiprocExec │  │RayExecutor   │  │RayExecutorV2 │    │
│  │ (单进程调试)  │  │ (多进程)     │  │ (Ray分布式)  │  │ (Ray V2)    │    │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘    │
└─────────┼──────────────────┼──────────────────┼──────────────────┼──────────┘
          │                  │                  │                  │
┌─────────┼──────────────────┼──────────────────┼──────────────────┼──────────┐
│         ▼                  ▼                  ▼                  ▼          │
│                         Worker 层 (Worker / Model Runner)                    │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │  WorkerBase                                                          │   │
│  │  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐   │   │
│  │  │ GPUWorker /      │  │ GPUModelRunner / │  │ CPUModelRunner   │   │   │
│  │  │ XPUWorker        │  │ V2ModelRunner    │  │ (CPU推理)        │   │   │
│  │  └──────────────────┘  └──────────────────┘  └──────────────────┘   │   │
│  └────────────────────────────┬─────────────────────────────────────────┘   │
└───────────────────────────────┼─────────────────────────────────────────────┘
                                │
┌───────────────────────────────┼─────────────────────────────────────────────┐
│                               ▼                                             │
│                    模型层 (Model Executor)                                     │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │  Model Registry ──► Model Loader ──► Model (Llama/Qwen/Gemma/...)   │   │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────────┐   │   │
│  │  │ 200+ 架构     │  │ WeightLoader │  │ Attention / MLP / MoE   │   │   │
│  │  │ 注册表        │  │ Quantization │  │ MLA / Mamba / SSM       │   │   │
│  │  └──────────────┘  └──────────────┘  └──────────────────────────┘   │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. 核心数据流

### 3.1 在线服务请求生命周期

```
Client Request
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ 1. Entrypoint (OpenAI API / Anthropic API / gRPC)          │
│    - FastAPI HTTP 路由                                      │
│    - 请求验证 (Pydantic)                                    │
│    - 端点插件路由附加                                       │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. AsyncLLM (EngineClient)                                  │
│    - generate() / encode()                                  │
│    - 创建 asyncio task                                      │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. InputProcessor                                           │
│    - Tokenize (prompt → token IDs)                          │
│    - 多模态输入预处理 (图像/音频/视频)                        │
│    - 应用 Chat Template                                     │
│    - 创建 EngineCoreRequest                                 │
└─────────────────────┬───────────────────────────────────────┘
                      │ ZMQ / IPC (EngineCoreClient)
                      ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. EngineCore                                               │
│    a. Scheduler.schedule()                                  │
│       - 从 RequestQueue 选择请求                             │
│       - 分配 KV Cache blocks                                │
│       - 决定 Prefill/Decode 混合                             │
│       - 处理抢占 (Preemption)                                │
│    b. 生成 SchedulerOutput                                  │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. Executor.execute_model()                                 │
│    - 分发到 Workers                                         │
│    - 收集模型输出                                           │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│ 6. GPUModelRunner.forward()                                 │
│    a. 准备输入批次 (GPUInputBatch)                           │
│    b. 模型前向传播：                                         │
│       - Embedding → Transformer Layers → LM Head            │
│    c. KV Cache 管理 (写入新 KV 块)                           │
│    d. 采样 (Sampler): logits → token IDs                    │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│ 7. EngineCore (调度器更新)                                   │
│    - scheduler.update_from_outputs()                        │
│    - 更新请求状态 (num_computed_tokens 等)                  │
│    - 检查 finish_reason                                     │
│    - 生成 EngineCoreOutputs                                 │
└─────────────────────┬───────────────────────────────────────┘
                      │ ZMQ / IPC
                      ▼
┌─────────────────────────────────────────────────────────────┐
│ 8. OutputProcessor                                          │
│    - EngineCoreOutput → RequestOutput                       │
│    - Detokenize (token IDs → text)                          │
│    - 流式处理 (Streaming)                                    │
│    - Logprobs 处理                                          │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│ 9. 返回给 Client                                            │
│    - HTTP Streaming Response (SSE)                          │
│    - 或聚合结果返回                                          │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 离线推理流程

```
LLM.generate()  /  LLM.encode()
    │
    ▼
InputProcessor.process_inputs() → tokenize + 预处理
    │
    ▼
LLMEngine.add_request() → EngineCoreRequest
    │
    ▼  (同步循环，不经过 ZMQ)
EngineCore (直接在同一进程)
    │
    ▼
Scheduler → Executor → Worker → Model Forward
    │
    ▼
OutputProcessor → 收集结果
    │
    ▼
返回 RequestOutput / PoolingRequestOutput
```

---

## 4. 模块详解

### 4.1 配置系统

**位置：** `vllm/config/`

配置系统是 vLLM 的核心基础设施，采用分层组合模式：

```
VllmConfig (顶级配置容器)
├── ModelConfig          — 模型架构、dtype、tokenizer
├── CacheConfig          — KV Cache 配置
├── ParallelConfig       — TP/PP/DP/CP 并行配置
├── SchedulerConfig      — 调度策略 (max_num_seqs, chunked_prefill)
├── LoRAConfig           — LoRA 适配
├── SpeculativeConfig    — 推测解码
├── QuantizationConfig   — 量化方案 (AWQ/GPTQ/FP8)
├── CompilationConfig    — 编译优化 (Dynamo/CUDAGraph)
├── DeviceConfig         — 设备类型 (CUDA/CPU/XPU)
├── LoadConfig           — 模型加载配置
├── MultiModalConfig     — 多模态配置
├── ObservabilityConfig  — 观测性 (tracing, metrics)
├── PoolerConfig         — Pooling 模型配置
├── KVTransferConfig     — KV Cache 跨节点传输
├── FaultToleranceConfig — 容错配置
├── StructuredOutputsConfig — 结构化输出 (JSON Schema)
├── AttentionConfig      — Attention 后端选择
├── KernelConfig         — Kernel 配置
├── DiffusionConfig      — 扩散模型配置
├── MambaConfig          — Mamba/SSM 配置
├── ReasoningConfig      — 推理 (reasoning) 配置
└── ...
```

关键设计：
- **`@config` 装饰器**：自动序列化/反序列化，支持嵌套配置
- **`set_current_vllm_config()`**：线程局部上下文管理器，全局访问当前配置
- **`replace()`**：不可变配置的局部更新模式

### 4.2 入口层

**位置：** `vllm/entrypoints/`

入口层提供多种服务端点：

| 入口 | 路径 | 说明 |
|------|------|------|
| **OpenAI API** | `openai/` | `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`, `/v1/responses` |
| **Anthropic API** | `anthropic/` | Anthropic 兼容 API |
| **MCP Server** | `mcp/` | Model Context Protocol 工具服务器 |
| **gRPC** | `grpc_server.py` | gRPC 服务 |
| **Scale Out** | `scale_out/` | Token-in-token-out 协议、渲染服务 |
| **Speech-to-Text** | `speech_to_text/` | 语音识别/翻译/实时 |
| **Pooling** | `pooling/` | Embedding/Classification/Scoring |
| **Serve** | `serve/` | 服务辅助 (tokenize, fault_tolerance, elastic_ep, lora) |
| **Generate** | `generate/` | Beam Search、Generative Scoring |
| **CLI** | `cli/` | 命令行工具 (serve, benchmark, run_batch) |
| **离线 LLM** | `llm.py` | `LLM` 类 - 离线推理接口 |

#### OpenAI API 架构示例 (`openai/api_server.py`)

```
FastAPI App (openai.apiserver)
├── Chat Completions Router  →  OpenAIServingChat
│   ├── /v1/chat/completions  →  流式 SSP/SSE
│   └── /v1/chat/completions  →  批量
├── Completions Router  →  OpenAIServingCompletion
├── Embeddings Router  →  OpenAIServingPooling (embed)
├── Models Router  →  OpenAIServingModels
├── Responses Router  →  OpenAIServingResponses
└── Tokenize Router  →  ServingTokenization
```

### 4.3 引擎层

引擎层分为 **前端引擎** 和 **引擎核心**，通过 ZMQ 通信。

#### 4.3.1 前端引擎

**位置：** `vllm/v1/engine/`

| 类 | 路径 | 说明 |
|------|------|------|
| `AsyncLLM` | `async_llm.py` | 异步在线引擎客户端 (EngineClient) |
| `LLMEngine` | `llm_engine.py` | 同步引擎 (兼容旧版接口) |
| `EngineCoreClient` | `core_client.py` | 与 EngineCore 通信的客户端抽象 |
| `InputProcessor` | `input_processor.py` | 输入预处理 (tokenize, 多模态) |
| `OutputProcessor` | `output_processor.py` | 输出后处理 (detokenize, 流式聚合) |
| `Detokenizer` | `detokenizer.py` | 增量式 detokenize |

**EngineCoreClient 子类：**
- `InProcessCoreClient` — 同进程直接调用
- `MultiprocCoreClient` — 多进程 ZMQ 通信
- `RayCoreClient` — Ray 分布式通信

#### 4.3.2 引擎核心

**位置：** `vllm/v1/engine/core.py`

`EngineCore` 是推理循环的核心，包含：

```
EngineCore
├── self.model_executor (Executor)    — 模型执行器
├── self.scheduler (Scheduler)        — 调度器
├── self.kv_cache_config              — KV Cache 配置
├── self.batch_queue                  — Pipeline Parallel 批处理队列
├── self.structured_output_manager    — 结构化输出管理
└── self.mm_receiver_cache            — 多模态接收缓存
```

**核心循环 (`EngineCore._run_loop`)：**

```python
while True:
    # 1. 从输入队列接收新请求
    requests = self._get_requests()
    
    # 2. 调度器决定本轮执行计划
    scheduler_output = self.scheduler.schedule()
    
    # 3. 执行模型
    model_output = self.model_executor.execute_model(scheduler_output)
    
    # 4. 调度器从输出更新状态
    engine_core_outputs = self.scheduler.update_from_outputs(model_output)
    
    # 5. 发送输出给前端
    self._send_outputs(engine_core_outputs)
```

### 4.4 调度器

**位置：** `vllm/v1/core/sched/`

调度器负责决定每个迭代周期执行哪些请求以及如何执行。

#### 核心组件

| 文件 | 关键类 | 职责 |
|------|--------|------|
| `scheduler.py` | `Scheduler` | 主调度器，实现 `SchedulerInterface` |
| `interface.py` | `SchedulerInterface` | 调度器接口抽象 |
| `request_queue.py` | `RequestQueue` | 请求队列管理，支持优先级 |
| `output.py` | `SchedulerOutput`, `NewRequestData`, `CachedRequestData` | 调度输出数据结构 |
| `async_scheduler.py` | `AsyncScheduler` | 异步调度器变体 |
| `utils.py` | `check_stop` | 停止条件检查工具 |

#### 调度策略

调度器支持以下策略（`RequestQueue` 管理）：

1. **FCFS** (First-Come-First-Serve) — 默认
2. **优先级调度** — 请求可设置 priority
3. **抢占** (Preemption) — 高优先级请求可抢占低优先级
4. **Chunked Prefill** — 预填充阶段分块执行

#### 调度流程

```
Scheduler.schedule()
├── 1. 从 RequestQueue 取出待处理请求
├── 2. 检查请求状态 (WAITING/RUNNING/FINISHED)
├── 3. 为新请求分配 KV Cache blocks
├── 4. 决定调度策略:
│   ├── 新请求 → Prefill 阶段
│   ├── 已有请求 → Decode 阶段
│   ├── 多模态 → Encoder 运行
│   └── 推测解码 → 草稿模型分发
├── 5. 生成 SchedulerOutput (包含所有请求的分组)
└── 6. 返回给 EngineCore

Scheduler.update_from_outputs()
├── 1. 接收 ModelRunnerOutput
├── 2. 更新每个请求的 num_computed_tokens
├── 3. 检查 finish_reason (stop/length/abort/error)
├── 4. 释放完成的请求的 KV Cache blocks
├── 5. 生成 EngineCoreOutputs
└── 6. 返回给 EngineCore
```

### 4.5 执行器

**位置：** `vllm/v1/executor/`

Executor 是硬件执行的统一抽象层。

```
Executor (ABC)
├── UniProcExecutor        — 单进程 (调试/CPU)
├── MultiprocExecutor      — 多进程 (NVIDIA GPU)
├── RayDistributedExecutor — Ray 分布式
├── RayExecutorV2          — Ray V2
└── ExecutorWithExternalLauncher — 外部启动器 (定制环境)
```

**核心方法：**
- `execute_model(scheduler_output)` → `ModelRunnerOutput`
- `initialize(kv_cache_config)` — 初始化 KV Cache
- `load_model()` — 加载模型权重
- `collective_rpc()` — 分布式 RPC 调用
- `check_health()` — 健康检查
- `get_kv_cache_spec()` — 获取 KV Cache 规格

#### MultiprocExecutor 架构

```
┌─────────────────────────────────────────────────────┐
│  EngineCore Process                                 │
│  ├── Scheduler                                      │
│  ├── MultiprocExecutor (主进程)                      │
│  │   ├── Worker Process 0 (GPU 0)                   │
│  │   ├── Worker Process 1 (GPU 1)                   │
│  │   ├── Worker Process 2 (GPU 2)                   │
│  │   └── Worker Process 3 (GPU 3)                   │
│  └── ZMQ 通信 (命令/数据通道)                        │
└─────────────────────────────────────────────────────┘
```

### 4.6 Worker / 模型运行器

**位置：** `vllm/v1/worker/`

Worker 是实际加载模型、执行前向传播的组件。

| 类 | 路径 | 说明 |
|------|------|------|
| `WorkerBase` | `worker_base.py` | Worker 基类，定义统一接口 |
| `GPUWorker` | `gpu_worker.py` | GPU Worker，管理 GPU 资源 |
| `XPUWorker` | `xpu_worker.py` | Intel XPU Worker |
| `CPUWorker` | `cpu_worker.py` | CPU Worker |
| `GPUModelRunner` | `gpu_model_runner.py` | GPU 模型运行器 (V1) |
| `XPUModelRunner` | `xpu_model_runner.py` | XPU 模型运行器 |
| `CPUModelRunner` | `cpu_model_runner.py` | CPU 模型运行器 |

#### GPUModelRunner 关键流程

```
GPUModelRunner.forward()
├── 1. prepare_input_tensors() — 准备输入张量
│   ├── 从 SchedulerOutput 提取请求数据
│   ├── 创建 GPUInputBatch
│   └── 填充 token IDs, positions, block tables
├── 2. execute_model()
│   ├── 多层 Transformer 前向
│   │   ├── Attention (PagedAttention/MLA/FlashAttn)
│   │   ├── MLP/MoE (fused_moe 内核)
│   │   └── LayerNorm/RoPE
│   ├── LM Head (vocab 投影)
│   └── Sampler (采样)
├── 3. ModelRunnerOutput 组装
└── 4. 返回给 Executor → EngineCore
```

### 4.7 模型注册与加载

**位置：** `vllm/model_executor/models/registry.py`, `vllm/model_executor/model_loader/`

#### 模型注册表

`ModelRegistry` 是一个字典，将 HuggingFace 架构名称映射到 vLLM 的实现：

```python
_TEXT_GENERATION_MODELS = {
    "LlamaForCausalLM": ("llama", "LlamaForCausalLM"),
    "Qwen2ForCausalLM": ("qwen2", "Qwen2ForCausalLM"),
    "DeepseekV2ForCausalLM": ("deepseek_v2", "DeepseekV2ForCausalLM"),
    # ... 200+ 架构
}
```

#### 模型加载器

```
ModelLoader (抽象)
├── DefaultLoader           — 标准 HuggingFace 权重加载
├── BitsAndBytesLoader      — 4-bit 量化加载
├── TensorizerLoader        — Tensorizer 序列化格式
├── RunaiStreamerLoader     — RunAI 流式加载
├── ShardedStateLoader      — 分片状态加载 (分布式)
├── DummyLoader             — 虚拟加载 (CI/测试)
└── ModelexpressLoader      — Modelexpress 格式
```

### 4.8 KV Cache 管理

**位置：** `vllm/v1/core/`

#### 组件结构

| 文件 | 类 | 说明 |
|------|------|------|
| `kv_cache_manager.py` | `KVCacheManager` | KV Cache 管理器 (通用) |
| `single_type_kv_cache_manager.py` | `SingleTypeKVCacheManager` | 单类型 KV Cache |
| `kv_cache_coordinator.py` | `KVCacheCoordinator` | 跨节点 KV Cache 协调 |
| `kv_cache_utils.py` | `KVCacheBlock`, `BlockHash` | KV Cache 工具类 |
| `kv_cache_metrics.py` | `KVCacheMetricsCollector` | KV Cache 指标收集 |
| `block_pool.py` | `BlockPool` | 物理块池 |

#### PagedAttention 原理

```
逻辑 KV Block (Request 视角)    物理 KV Block (GPU 内存)
┌──────────────┐               ┌──────────────┐
│ Block 0      │──────┐        │ Block 17     │
├──────────────┤      ├───────►├──────────────┤
│ Block 1      │──────┤        │ Block 42     │
├──────────────┤      │        ├──────────────┤
│ Block 2      │──────┘        │ Block 5      │
└──────────────┘               └──────────────┘

Block Table (逻辑→物理映射)
┌──────┬──────┬──────┐
│ Log0 │ Log1 │ Log2 │
├──────┼──────┼──────┤
│  17  │  42  │  5   │
└──────┴──────┴──────┘
```

#### Prefix Caching (前缀缓存)

使用 **基于哈希的块匹配** 自动检测和复用 KV Cache：

```
请求 A: "What is the capital of France?"
请求 B: "What is the capital of Germany?"
                      ↓
共享前缀: "What is the capital of " → 共用 KV Cache blocks
```

### 4.9 多模态系统

**位置：** `vllm/multimodal/`

#### 架构

```
MultiModalRegistry
├── 处理器注册 (每个模型架构注册自己的处理器)
├── 多模态输入处理流水线:
│   ├── 图像: image.py → CLIP/SigLIP/InternViT 编码
│   ├── 音频: audio.py → Whisper 编码
│   └── 视频: video.py → 帧提取 + 编码
├── 编码器缓存管理: cache.py, encoder_budget.py
├── GPU IPC 内存: gpu_ipc_memory.py (跨进程共享)
└── 输入规格: inputs.py (MultiModalFeatureSpec)
```

#### 处理流程

```
多模态输入 (图像/音频/视频)
    │
    ▼
MultiModalRegistry.process_input()
    ├── 检测输入类型 (image/audio/video)
    ├── 调用对应编码器处理
    ├── 编码器缓存 (避免重复编码)
    ├── 生成 MultiModalFeatureSpec
    └── 返回给 InputProcessor
    │
    ▼
嵌入向量拼接 → 模型前向 (Cross-Attention 或 Pre-fusion)
```

### 4.10 分布式系统

**位置：** `vllm/distributed/`

#### 并行策略

| 策略 | 说明 | 通信方式 |
|------|------|----------|
| **TP** (Tensor Parallel) | 张量切分到多个 GPU | All-Reduce |
| **PP** (Pipeline Parallel) | 层切分到多个 GPU | P2P Send/Recv |
| **DP** (Data Parallel) | 数据复制到多个 GPU | 独立执行 |
| **CP** (Context Parallel) | 上下文长度切分 | Ring Attention |
| **EP** (Expert Parallel) | MoE 专家切分 | All-to-All |
| **DCP** (Decode Context Parallel) | Decode 阶段的上下文并行 | 专用通信 |

#### 并行状态管理

```
ParallelState
├── get_tp_group()  — Tensor Parallel 通信组
├── get_pp_group()  — Pipeline Parallel 通信组
├── get_dp_group()  — Data Parallel 通信组
├── get_ep_group()  — Expert Parallel 通信组
├── get_pcp_group() — Pipeline Context Parallel 组
└── get_dcp_group() — Decode Context Parallel 组
```

#### KV Cache 传输

**位置：** `vllm/distributed/kv_transfer/`

支持 **跨节点 KV Cache 传输**，实现：
- 前缀缓存共享 (跨请求)
- 分布式推理 (KV Cache 跨节点传输)
- 弹性扩展 (Elastic EP, Fault Tolerance)

### 4.11 推测解码

**位置：** `vllm/v1/spec_decode/`

#### 支持的推测解码方法

| 方法 | 文件 | 说明 |
|------|------|------|
| **EAGLE** | `eagle.py` | EAGLE 草案模型 |
| **EAGLE3** | — | EAGLE v3 |
| **Medusa** | `medusa.py` | Medusa 多头推测 |
| **MLLP Speculator** | — | MLP 草案模型 |
| **Ngram Proposer** | `ngram_proposer.py` | 基于 n-gram 匹配 |
| **Draft Model** | `draft_model.py` | 独立草案模型 |
| **Step3P5** | `step3p5.py` | Step3P5 推测 |
| **Suffix Decoding** | `suffix_decoding.py` | 后缀解码 |

#### 流程

```
主模型 (Target Model) + 草稿模型 (Draft Model)
1. 草稿模型快速生成多个候选 token
2. 主模型并行验证所有候选 token
3. 接受匹配的 token，拒绝不匹配的
4. 回退到最后一个匹配位置
```

### 4.12 结构化输出

**位置：** `vllm/v1/structured_output/`

#### 后端支持

| 后端 | 文件 | 说明 |
|------|------|------|
| Outlines | `backend_outlines.py` | 基于正则/CFG 约束 |
| LM Format Enforcer | `backend_lm_format_enforcer.py` | 字符级约束 |
| Guidance | `backend_guidance.py` | Guidance 库 |
| XGrammar | `backend_xgrammar.py` | XGrammar 后端 |

#### 功能

- **JSON Schema 约束**：确保模型输出符合 JSON Schema
- **正则表达式约束**：自定义正则约束生成
- **CFG 约束**：上下文无关文法约束
- **Logits 处理器集成**：在采样阶段应用约束

### 4.13 采样系统

**位置：** `vllm/v1/sample/`

| 文件 | 类 | 说明 |
|------|------|------|
| `sampler.py` | `Sampler` | 采样器核心 |
| `rejection_sampler.py` | `RejectionSampler` | 推测解码拒绝采样 |
| `metadata.py` | `SamplingMetadata` | 采样元数据 |
| `thinking_budget_state.py` | `ThinkingBudgetState` | 推理预算状态 |

#### 采样策略

- **Top-K** / **Top-P** (nucleus) / **Min-P** 采样
- **Temperature** 控制
- **Repetition Penalty** (频率/存在惩罚)
- **Beam Search** 支持
- **Logprobs** 返回
- **Prompt Logprobs** 返回

### 4.14 指标与追踪

**位置：** `vllm/v1/metrics/`, `vllm/tracing/`

#### 指标系统

| 文件 | 类 | 说明 |
|------|------|------|
| `stats.py` | `SchedulerStats`, `IterationStats`, `RequestStateStats` | 调度和迭代统计 |
| `loggers.py` | `StatLoggerManager`, `StatLoggerFactory` | 统计日志管理 |
| `prometheus.py` | prometheus 指标导出 | Prometheus 集成 |
| `perf.py` | `PerfStats`, `ModelMetrics` | 性能指标 |
| `reader.py` | `Metric`, `get_metrics_snapshot` | 指标读取 |

#### 追踪系统

**位置：** `vllm/tracing/`

- 基于 OpenTelemetry 的分布式追踪
- Span 创建：`instrument` 装饰器
- 支持 OTLP 导出到 Jaeger/Zipkin

### 4.15 插件系统

**位置：** `vllm/plugins/`

| 插件类型 | 位置 | 说明 |
|----------|------|------|
| **Endpoint 插件** | `endpoint_plugins/` | 自定义 API 端点 |
| **IO 处理器** | `io_processors/` | 自定义输入输出处理 |
| **LoRA 解析器** | `lora_resolvers/` | 自定义 LoRA 权重解析 |
| **统计日志插件** | (动态加载) | 自定义统计日志 |

### 4.16 输入/输出处理

**位置：** `vllm/inputs/`, `vllm/outputs.py`

#### 输入系统

```
PromptType (Union)
├── TextPrompt         — 纯文本
├── TokensPrompt       — 预 tokenized
└── EngineInput        — 内部引擎输入

InputPreprocessor
├── tokenize()         — 文本 → token IDs
├── apply_chat_template() — Chat Template 应用
└── extract_prompt_components() — 多模态组件提取
```

#### 输出系统

```
EngineCoreOutput
├── request_id
├── new_token_ids
├── new_logprobs
├── finish_reason (stop/length/abort/error/repetition)
└── pooling_output

RequestOutput (转换后)
├── request_id
├── prompt / prompt_token_ids
├── outputs: list[CompletionOutput]
│   ├── index (beam index)
│   ├── text
│   ├── token_ids
│   ├── cumulative_logprob
│   └── finish_reason
└── metrics (TTFT, TPOT, etc.)
```

---

## 5. 设备抽象层

**位置：** `vllm/platforms/`

```
Platform (ABC)
├── CudaPlatform      — NVIDIA GPU
├── RocmPlatform      — AMD GPU
├── XpuPlatform       — Intel XPU
├── NeuronPlatform    — AWS Neuron
├── OpenVinoPlatform  — Intel OpenVINO
├── TpuPlatform       — Google TPU
├── CpuPlatform       — CPU
└── ZenPlatform       — 自定义加速器
```

每个平台提供：
- 设备检测 (`current_platform`)
- 内存管理
- 内核优化
- 通信后端

---

## 6. 并行策略

### 6.1 组合并行

```
深度求索 (DeepSeek) 风格组合：
TP=8 + PP=4 + DP=2 + EP=8 + CP=2

┌───────────────────────────────────────────────┐
│ DP Rank 0         DP Rank 1                   │
│ ┌───────────────┐ ┌───────────────┐           │
│ │ PP Stage 0    │ │ PP Stage 0    │           │
│ │ TP[0-7]       │ │ TP[0-7]       │           │
│ │ EP[0-7]       │ │ EP[0-7]       │           │
│ ├───────────────┤ ├───────────────┤           │
│ │ PP Stage 1    │ │ PP Stage 1    │           │
│ │ ...           │ │ ...           │           │
│ ├───────────────┤ ├───────────────┤           │
│ │ PP Stage 2    │ │ PP Stage 2    │           │
│ ├───────────────┤ ├───────────────┤           │
│ │ PP Stage 3    │ │ PP Stage 3    │           │
│ └───────────────┘ └───────────────┘           │
└───────────────────────────────────────────────┘
```

### 6.2 弹性专家并行 (Elastic EP)

**位置：** `vllm/distributed/elastic_ep/`

支持 MoE 模型的动态扩展/缩减：
- 运行时增减专家
- 跨节点专家迁移
- 零停机扩展

### 6.3 容错架构

**位置：** `vllm/v1/fault_tolerance/`

- EngineCore Sentinel — 故障检测和恢复
- Fault Tolerance Request — 容错请求管理
- 工作节点故障时自动恢复

---

## 7. 关键设计模式

| 模式 | 应用位置 | 说明 |
|------|----------|------|
| **抽象工厂** | Executor.get_class() | 根据配置创建不同的 Executor |
| **策略模式** | Scheduler, Sampler | 可替换的调度/采样策略 |
| **观察者模式** | OutputProcessor, StatLogger | 引擎输出通知到多个消费者 |
| **代理模式** | EngineCoreClient | 本地/远程 EngineCore 调用代理 |
| **命令模式** | EngineCoreRequest | 请求封装为命令对象 |
| **Mixin** | LLM(BeamSearchOfflineMixin, PoolingOfflineMixin) | 功能组合 |
| **上下文管理器** | set_current_vllm_config() | 配置的线程局部上下文 |
| **插件架构** | Endpoint Plugins, IO Processors | 动态扩展点 |
| **流水线** (Pipeline) | InputProcessor → EngineCore → OutputProcessor | 串行处理步骤 |
| **ZMQ IPC** | EngineCoreClient | 跨进程高效通信 |
| **内存池** | BlockPool, KVCacheManager | 高效内存分配 |
| **懒加载** | ModelLoader | 按需加载模型权重 |
| **消息队列** | EngineCoreClient 的请求/响应队列 | 异步解耦 |

---

## 附录：目录结构总览

```
vllm/
├── __init__.py               # 公共 API
├── config/                   # 配置系统
│   ├── vllm.py              # VllmConfig 顶级配置
│   ├── model.py             # ModelConfig
│   ├── parallel.py          # ParallelConfig
│   ├── scheduler.py         # SchedulerConfig
│   ├── cache.py             # CacheConfig
│   ├── compilation.py       # CompilationConfig
│   └── ... (20+ 配置文件)
├── entrypoints/              # 入口层 (API 服务)
│   ├── openai/              # OpenAI 兼容 API
│   ├── anthropic/           # Anthropic 兼容 API
│   ├── cli/                 # CLI 工具
│   └── llm.py               # 离线 LLM 接口
├── engine/                   # 旧版引擎兼容层
├── v1/                       # V1 架构主线
│   ├── engine/              # 引擎层
│   │   ├── async_llm.py    # 异步引擎
│   │   ├── core.py         # EngineCore
│   │   ├── core_client.py  # EngineCore 客户端
│   │   ├── input_processor.py
│   │   ├── output_processor.py
│   │   ├── detokenizer.py
│   │   └── coordinator.py  # DP 协调器
│   ├── core/                # 核心数据结构
│   │   ├── sched/           # 调度器
│   │   ├── kv_cache_manager.py
│   │   ├── kv_cache_coordinator.py
│   │   └── block_pool.py
│   ├── executor/            # 执行器
│   ├── worker/              # Worker / Model Runner
│   ├── sample/              # 采样系统
│   ├── spec_decode/         # 推测解码
│   ├── structured_output/   # 结构化输出
│   └── metrics/             # 指标
├── model_executor/           # 模型执行
│   ├── models/              # 200+ 模型架构实现
│   ├── layers/              # 层实现 (Attention/MLA/MoE)
│   ├── model_loader/        # 模型加载器
│   └── warmup/              # 预热
├── distributed/              # 分布式系统
│   ├── parallel_state.py   # 并行状态管理
│   ├── kv_transfer/        # KV Cache 传输
│   ├── elastic_ep/         # 弹性专家并行
│   └── weight_transfer/    # 权重传输
├── multimodal/               # 多模态系统
├── inputs/                   # 输入处理
├── plugins/                  # 插件系统
├── platforms/                # 设备抽象
├── sampling_params.py        # 采样参数
├── pooling_params.py         # Pooling 参数
├── outputs.py                # 输出定义
├── sequence.py               # 序列 (Sequence) 定义
└── ... (其他工具模块)
```

---

> **备注：** 本文档分析的是 vLLM 的 V1 架构主线。vLLM 已从旧的 v0 架构（`vllm/engine/llm_engine.py`、`vllm/engine/async_llm_engine.py`）迁移到 V1 架构，旧引擎仍然作为兼容层存在，但新功能全部基于 V1 架构开发。
