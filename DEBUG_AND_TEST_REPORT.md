# Distributed Infra Lab — Debug & Test Report

> 生成日期：2026-06-29
> 测试范围：all demos + pytest suite + benchmark

---

## 一、运行环境

| 项目 | 版本 |
|------|------|
| Python | 3.10.12 |
| numpy | 2.2.6 |
| torch | 2.10.0 (cu128) — **已安装但未使用** |
| pytest | 9.1.1 |

**torch 使用说明**: torch 虽然在环境中存在，但本项目所有代码只依赖 numpy。`demo_ring_allreduce.py`、`demo_reduce_scatter.py`、`demo_allgather.py` 和所有 collectives 模块完全不引入 torch。MoE 模块同样仅依赖 numpy。

---

## 二、关键测试输出

### 2.1 Ring AllReduce

**初始每个 rank 的 tensor**（W=4, N=8）：

```
rank 0: [1. 1. 1. 1. 1. 1. 1. 1.]   ← 全 1
rank 1: [2. 2. 2. 2. 2. 2. 2. 2.]   ← 全 2
rank 2: [3. 3. 3. 3. 3. 3. 3. 3.]   ← 全 3
rank 3: [4. 4. 4. 4. 4. 4. 4. 4.]   ← 全 4
```

**Reduce-Scatter 阶段关键输出**（3 步，每步 W-1）：

| Step | 关键事件 | 值变化 |
|------|----------|--------|
| 1 | 每个 rank 接收左邻 chunk，累加 | rank0:chunk3=5, rank1:chunk0=3, rank2:chunk1=5, rank3:chunk2=7 |
| 2 | 继续转圈累加 | rank0:chunk2=8, rank1:chunk3=7, rank2:chunk0=6, rank3:chunk1=9 |
| 3 | 最后一步累加 | rank0:chunk1=10, rank1:chunk2=10, rank2:chunk3=10, rank3:chunk0=10 |

Scatter-reduce 完成后各 rank 持有的 fully-reduced chunk：

```
rank 0 holds reduced chunk[1] = [10, 10]
rank 1 holds reduced chunk[2] = [10, 10]
rank 2 holds reduced chunk[3] = [10, 10]
rank 3 holds reduced chunk[0] = [10, 10]
```

经 index reorder 后，allgather_chunks：

```
rank 0 contributes chunk[0]: [10, 10]  ← 原 rank 3 持有的归约结果
rank 1 contributes chunk[1]: [10, 10]  ← 原 rank 0 持有的归约结果
rank 2 contributes chunk[2]: [10, 10]  ← 原 rank 1 持有的归约结果
rank 3 contributes chunk[3]: [10, 10]  ← 原 rank 2 持有的归约结果
```

**All-Gather 阶段关键输出**（3 步）：

每步每个 rank 向右转发一个 chunk，收到左邻 chunk 填入对应 slot。3 步后所有 slot 均被填为 `[10, 10]`。

**最终每个 rank 的 tensor**：

```
rank 0: [10. 10. 10. 10. 10. 10. 10. 10.]
rank 1: [10. 10. 10. 10. 10. 10. 10. 10.]
rank 2: [10. 10. 10. 10. 10. 10. 10. 10.]
rank 3: [10. 10. 10. 10. 10. 10. 10. 10.]
```

**Correctness check**: ✓ PASSED — 所有 rank 结果一致，等于全局和 1+2+3+4=10。

---

### 2.2 ReduceScatter

**初始每个 rank 的 tensor**（W=4, N=8）：

```
rank 0: [1. 1. 1. 1. 1. 1. 1. 1.]
rank 1: [2. 2. 2. 2. 2. 2. 2. 2.]
rank 2: [3. 3. 3. 3. 3. 3. 3. 3.]
rank 3: [4. 4. 4. 4. 4. 4. 4. 4.]
```

**Full reduce 结果**: `[10. 10. 10. 10. 10. 10. 10. 10.]`

**每个 rank 最终拿到的 chunk**：

```
rank 0 owns chunk[0]: [10. 10.]
rank 1 owns chunk[1]: [10. 10.]
rank 2 owns chunk[2]: [10. 10.]
rank 3 owns chunk[3]: [10. 10.]
```

**拼接验证**: 将四个 chunk 拼接 `merge_chunks([10,10], [10,10], [10,10], [10,10])` = `[10,10,10,10,10,10,10,10]`，与 full reduce 结果一致 ✓。

---

### 2.3 AllGather

**每个 rank 初始 chunk**：

```
rank 0 chunk[0]: [1. 1.]
rank 1 chunk[1]: [2. 2.]
rank 2 chunk[2]: [3. 3.]
rank 3 chunk[3]: [4. 4.]
```

**每轮 chunk 交换**（3 步，每步每 rank 多获得一个 chunk）：

| Step | rank 0 收到 | rank 1 收到 | rank 2 收到 | rank 3 收到 |
|------|-------------|-------------|-------------|-------------|
| 1 | chunk 3 [4,4] | chunk 0 [1,1] | chunk 1 [2,2] | chunk 2 [3,3] |
| 2 | chunk 2 [3,3] | chunk 3 [4,4] | chunk 0 [1,1] | chunk 1 [2,2] |
| 3 | chunk 1 [2,2] | chunk 2 [3,3] | chunk 3 [4,4] | chunk 0 [1,1] |

**每个 rank 最终完整 tensor**：

```
rank 0: [1. 1. 2. 2. 3. 3. 4. 4.]
rank 1: [1. 1. 2. 2. 3. 3. 4. 4.]
rank 2: [1. 1. 2. 2. 3. 3. 4. 4.]
rank 3: [1. 1. 2. 2. 3. 3. 4. 4.]
```

**Correctness check**: ✓ PASSED — 所有 rank 结果一致，等于各 chunk 按序拼接。

---

### 2.4 MoE Dispatch

**Tokens shape**: (6, 4) — 6 个 token，每个 hidden_dim=4

**num_experts**: 4, **top_k**: 2

**每个 token 被路由到的 expert**：

```
token 0 → expert 3 (w=0.702), expert 2 (w=0.298)
token 1 → expert 3 (w=0.555), expert 2 (w=0.445)
token 2 → expert 3 (w=0.638), expert 2 (w=0.362)
token 3 → expert 2 (w=0.502), expert 1 (w=0.498)
token 4 → expert 2 (w=0.565), expert 3 (w=0.435)
token 5 → expert 2 (w=0.670), expert 3 (w=0.330)
```

注意：expert 2 和 3 是最受欢迎的（score bias 最高），expert 0 未收到任何 token。

**每个 expert 收到的 token**：

```
expert 0: 0 tokens
expert 1: 1 token(s), batch indices [3]
expert 2: 6 token(s), batch indices [0, 1, 2, 3, 4, 5]
expert 3: 5 token(s), batch indices [0, 1, 2, 4, 5]
```

**order_map**：

```python
{
  0: [],                    # expert 0 没有 token
  1: [3],                   # expert 1 的 input[0] 来自原始 token 3
  2: [0, 1, 2, 3, 4, 5],   # expert 2 的 input[0..5] ∈ 原始 token 0..5
  3: [0, 1, 2, 4, 5],      # expert 3 的 input[0..4] ∈ 原始 token {0,1,2,4,5}
}
```

---

### 2.5 MoE Combine

**每个 token 从哪些 expert 输出合并（含权重）**：

```
token 0 → expert 3 (w=0.702) + expert 2 (w=0.298)
token 1 → expert 3 (w=0.555) + expert 2 (w=0.445)
token 2 → expert 3 (w=0.638) + expert 2 (w=0.362)
token 3 → expert 2 (w=0.502) + expert 1 (w=0.498)
token 4 → expert 2 (w=0.565) + expert 3 (w=0.435)
token 5 → expert 2 (w=0.670) + expert 3 (w=0.330)
```

**router weight 如何参与加权**：每个 token 的最终输出等于 top-k 个 expert 输出的加权和：

```
combined[t] = Σ_{k=0}^{top_k-1} weights[t][k] * expert_outputs[expert_indices[t][k]][local_pos]
```

其中 `local_pos` 由 order_map 给出，即：expert 输出列表中第几个位置对应这个 token。

**Combined output shape**: (6, 4) ✓ — 与输入 tokens shape 一致。

**是否恢复原 token 顺序**: ✓ 是的 — 输出顺序等于原始 tokens 顺序（token 0...5），而不是 expert 内部的乱序或按 expert 分组。

**Correctness check**: ✓ PASSED — output shape 正确，无异常值。

---

### 2.6 Pytest 结果

```
23 passed in 0.30s
```

| 测试文件 | 用例数 | 覆盖内容 |
|----------|--------|----------|
| test_ring_allreduce.py | 6 | 2/4/8 个 rank、随机值、结果一致性、单 rank 异常 |
| test_reduce_scatter.py | 5 | 2/4/8 个 rank、拼接验证、chunk size、随机值 |
| test_allgather.py | 5 | 2/4/8 个 rank、结果一致性、可变值、输出 shape |
| test_moe_dispatch_combine.py | 7 | output shape、topk=1/2、零 token expert、order_map、identity expert |

---

## 三、架构 & 数据流图

### 3.1 项目总架构图

```mermaid
flowchart TD
    subgraph common["common/ — 基础层"]
        rank[SimRank\n模拟 GPU rank]
        tensor[tensor.py\nsplit / merge]
        utils[utils.py\n数据生成 / 计时器]
    end

    subgraph collectives["collectives/ — 通信原语"]
        ring[ring_allreduce.py\nRing AllReduce]
        rs[reduce_scatter.py\nReduceScatter]
        ag[allgather.py\nAllGather]
    end

    subgraph moe["moe/ — 混合专家"]
        router[router.py\nTop-k 路由]
        dispatch[dispatch.py\nToken→Expert 分发]
        combine[combine.py\nExpert→Token 合并]
    end

    subgraph examples["examples/ — 可运行 Demo"]
        demo_ring[demo_ring_allreduce]
        demo_rs[demo_reduce_scatter]
        demo_ag[demo_allgather]
        demo_moe[demo_moe_dispatch_combine]
    end

    subgraph tests["tests/ — 测试"]
        t_ring[test_ring_allreduce.py]
        t_rs[test_reduce_scatter.py]
        t_ag[test_allgather.py]
        t_moe[test_moe_dispatch_combine.py]
    end

    rank --> ring & rs & ag
    tensor --> ring & rs & ag
    router --> dispatch
    dispatch --> combine
    ring --> demo_ring
    rs --> demo_rs
    ag --> demo_ag
    dispatch & combine --> demo_moe
    ring --> t_ring
    rs --> t_rs
    ag --> t_ag
    dispatch & combine --> t_moe

    style common fill:#e1f5fe
    style collectives fill:#fff3e0
    style moe fill:#e8f5e9
```

### 3.2 Ring AllReduce 数据流图

```mermaid
sequenceDiagram
    participant R0 as rank 0 [1,1,1,1,1,1,1,1]
    participant R1 as rank 1 [2,2,2,2,2,2,2,2]
    participant R2 as rank 2 [3,3,3,3,3,3,3,3]
    participant R3 as rank 3 [4,4,4,4,4,4,4,4]
    
    Note over R0,R3: 每 rank 将 tensor 拆为 4 chunks（每 chunk 2 元素）
    Note over R0: chunks = [[1,1],[1,1],[1,1],[1,1]]
    Note over R1: chunks = [[2,2],[2,2],[2,2],[2,2]]
    Note over R2: chunks = [[3,3],[3,3],[3,3],[3,3]]
    Note over R3: chunks = [[4,4],[4,4],[4,4],[4,4]]

    rect rgb(255, 243, 224)
        Note over R0,R3: ═══ Phase 1: Scatter-Reduce (3 steps) ═══
        R0->>R1: chunk[0]=[1,1]
        R3->>R0: chunk[3]=[4,4]
        Note over R0: chunk[3] += [4,4] = [5,5]
        R1->>R2: chunk[1]=[2,2]
        R0->>R1: chunk[0]=[1,1]
        Note over R1: chunk[0] += [1,1] = [3,3]
        R2->>R3: chunk[2]=[3,3]
        R1->>R2: chunk[1]=[2,2]
        Note over R2: chunk[1] += [2,2] = [5,5]
        R3->>R0: chunk[3]=[4,4]
        R2->>R3: chunk[2]=[3,3]
        Note over R3: chunk[2] += [3,3] = [7,7]
    end

    rect rgb(200, 230, 255)
        Note over R0,R3: Step 2: 继续累加
        R0->>R1: chunk[3]=[5,5]
        R3->>R0: chunk[2]=[3,3]
        Note over R0: chunk[2]=[5,5]+[3,3]=[8,8]
        R1->>R2: chunk[0]=[3,3]
        R0->>R1: chunk[3]=[4,4]
        Note over R1: chunk[3]=[3,3]+[4,4]=[7,7]
        R2->>R3: chunk[1]=[5,5]
        R1->>R2: chunk[0]=[2,2]
        Note over R2: chunk[0]=[3,3]+[2,2]=[6,6]
        R3->>R0: chunk[1]=[5,5]
        R2->>R3: chunk[1]=[2,2]
        Note over R3: chunk[1]=[7,7]+[2,2]=[9,9]
    end

    rect rgb(200, 255, 230)
        Note over R0,R3: Step 3: 最后一步
        R0->>R1: chunk[2]=[8,8]
        R3->>R0: chunk[1]=[5,5]
        Note over R0: chunk[1]=[5,5]+[5,5]=[10,10] ✓
        R1->>R2: chunk[3]=[7,7]
        R0->>R1: chunk[2]=[3,3]
        Note over R1: chunk[2]=[7,7]+[3,3]=[10,10] ✓
        R2->>R3: chunk[0]=[6,6]
        R1->>R2: chunk[3]=[4,4]
        Note over R2: chunk[3]=[6,6]+[4,4]=[10,10] ✓
        R3->>R0: chunk[0]=[6,6]
        R2->>R3: chunk[0]=[4,4]
        Note over R3: chunk[0]=[6,6]+[4,4]=[10,10] ✓
    end

    Note over R0,R3: Reorder: rank r 的 chunk[r] = fully-reduced<br/>rank0→chunk0, rank1→chunk1, rank2→chunk2, rank3→chunk3

    rect rgb(240, 240, 255)
        Note over R0,R3: ═══ Phase 2: All-Gather (3 steps) ═══
        R0->>R1: chunk[0]=[10,10]
        R3->>R0: chunk[3]=[10,10]
        R1->>R2: chunk[1]=[10,10]
        R2->>R3: chunk[2]=[10,10]
        Note over R0: slot[3] ← [10,10]
        Note over R1: slot[0] ← [10,10]
        Note over R2: slot[1] ← [10,10]
        Note over R3: slot[2] ← [10,10]
    end

    Note over R0,R3: 3 步后所有 slot 均为 [10,10]<br/>最终每个 rank 都有 [10,10,10,10,10,10,10,10]
```

### 3.3 ReduceScatter + AllGather 数据流图

```mermaid
flowchart TD
    subgraph RS["ReduceScatter"]
        RS_in["每个 rank 有 N 元素 tensor\nrank 0: [1..1], ..., rank 3: [4..4]"]
        RS_split["拆分为 W chunks"]
        RS_step1["Step 1: 每 rank 发 chunk[i] 给右邻\n收左邻 chunk 并累加"]
        RS_step2["Step 2-3: 继续流转累加"]
        RS_out["rank r 持有 fully-reduced chunk[r]\n[10,10] / [10,10] / [10,10] / [10,10]"]
        
        RS_in --> RS_split --> RS_step1 --> RS_step2 --> RS_out
    end

    subgraph AG["AllGather"]
        AG_in["rank r 持有 chunk[r]\n[1,1] / [2,2] / [3,3] / [4,4]"]
        AG_step1["Step 1: 每 rank 发 chunk 给右邻\n收左邻 chunk 按 slot 存储"]
        AG_step2["Step 2-3: 继续流转"]
        AG_out["每 rank 均有完整 tensor\n[1,1,2,2,3,3,4,4]"]
        
        AG_in --> AG_step1 --> AG_step2 --> AG_out
    end

    RS_out -. "AllReduce = RS + AG" .-> AG_in
```

### 3.4 MoE Dispatch + Combine 数据流图

```mermaid
flowchart LR
    subgraph Input["输入 (batch)"]
        T0[Token 0<br/>hidden state]
        T1[Token 1]
        T2[Token 2]
        T3[Token 3]
        T4[Token 4]
        T5[Token 5]
    end

    subgraph Router["Router"]
        G[Gate scores\nsimulate_gate_scores]
        TK[Top-k 选择\nargpartition + softmax]
    end

    subgraph Dispatch["Dispatch"]
        OM[order_map 构建]
        E0_D[Expert 0 输入:\n（空）]
        E1_D[Expert 1 输入:\nToken 3]
        E2_D[Expert 2 输入:\nToken 0,1,2,3,4,5]
        E3_D[Expert 3 输入:\nToken 0,1,2,4,5]
    end

    subgraph Experts["Expert 计算"]
        direction TB
        E2_FFN["Expert 2 的 FFN\n（模拟线性变换）"]
        E3_FFN["Expert 3 的 FFN"]
        E1_FFN["Expert 1 的 FFN"]
        E2_OUT[Expert 2 output]
        E3_OUT[Expert 3 output]
        E1_OUT[Expert 1 output]
    end

    subgraph Combine["Combine"]
        direction TB
        LOOKUP[order_map 反向查找\ntoken→expert_local_pos]
        WEIGHTED["加权求和\ncombined[t] = Σ w_k * expert_k[pos]"]
        ORDER[恢复原始 token 顺序]
    end

    subgraph Output["输出 (batch)"]
        OT0[Token 0 combined]
        OT1[Token 1 combined]
        OT2[Token 2 combined]
        OT3[Token 3 combined]
        OT4[Token 4 combined]
        OT5[Token 5 combined]
    end

    T0 & T1 & T2 & T3 & T4 & T5 --> G --> TK
    
    TK -- "top-2 indices + weights" --> Dispatch
    
    Dispatch --> E0_D & E1_D & E2_D & E3_D
    
    E1_D --> E1_FFN --> E1_OUT
    E2_D --> E2_FFN --> E2_OUT
    E3_D --> E3_FFN --> E3_OUT
    
    E1_OUT & E2_OUT & E3_OUT --> LOOKUP
    OM -.-> LOOKUP
    TK -- weights --> WEIGHTED
    
    LOOKUP --> WEIGHTED --> ORDER
    ORDER --> OT0 & OT1 & OT2 & OT3 & OT4 & OT5
```

---

## 四、主模块流程图

### 4.1 ring_allreduce.py

```mermaid
flowchart TD
    START([输入 ranks]) --> CHECK{"W ≥ 2 &\ntensor % W == 0?"}
    CHECK -->|No| ERROR[抛出 AssertionError]
    CHECK -->|Yes| SPLIT[split_tensor: 每 rank → W chunks\n每个 chunk = N/W 元素]
    SPLIT --> SR_LOOP{"for step in range(W-1):\nscatter-reduce 循环"}
    SR_LOOP -->|每步| SR_SEND_RECV["每 rank:\n• send_idx = (r-step) % W\n• recv_idx = (r-step-1) % W\n• 发 send_idx → dst\n• 从左邻收数据"]
    SR_SEND_RECV --> SR_REDUCE["每 rank:\nchunks[r][recv_idx] += incoming\n（累加归约）"]
    SR_REDUCE --> SR_LOOP
    
    SR_LOOP -->|W-1 步完成| EXTRACT["提取 fully-reduced chunk\nrank r 的 chunk[(r+1)%W]"]
    EXTRACT --> REORDER["reorder:\nrank 0→chunk[1], rank 3→chunk[0]\n→ 旋转使得 chunk[r] = fully-reduced"]
    REORDER --> ALLGATHER["调用 allgather(owned_chunks)"]
    ALLGATHER --> DONE([返回 gathered tensors])
```

### 4.2 reduce_scatter.py

```mermaid
flowchart TD
    START([输入 ranks]) --> SPLIT[split_tensor: 每 rank → W chunks]
    SPLIT --> LOOP{"for step in range(W-1):"}
    LOOP -->|每步| SR["发送 chunk[(r-step)%W] → 右邻\n接收来自左邻 → chunk[(r-step-1)%W]\n累加归约"]
    SR --> LOOP
    LOOP -->|W-1 步| EXTRACT["rank r 的 fully-reduced chunk\n位于 (r+1) % W"]
    EXTRACT --> REORDER["重新排列:\nresult[fully_reduced_idx] = chunks[r][fully_reduced_idx]"]
    REORDER --> VERIFY["merge_chunks(result) == full reduce? ✓"]
    VERIFY --> DONE([返回每 rank 的归约 chunk])
```

### 4.3 allgather.py

```mermaid
flowchart TD
    START([输入 per-rank chunks]) --> INIT["初始化 bufs[r][r] = chunks[r]\n其他 slot = None"]
    INIT --> LOOP{"for step in range(W-1):"}
    LOOP -->|每步| SEND["每 rank:\nsend_idx = (r-step) % W\n发 bufs[r][send_idx] → 右邻"]
    SEND --> RECV["每 rank:\nrt = (r-step-1) % W\n接收左邻 → bufs[r][rt]"]
    RECV --> LOOP
    LOOP -->|W-1 步| MERGE["所有 slot 已填充\nmerge_chunks → 完整 tensor"]
    MERGE --> DONE([返回全量 tensor 列表])
```

### 4.4 moe/dispatch.py

```mermaid
flowchart TD
    START([输入 tokens, routing]) --> INIT["expert_inputs = {e: []}\norder_map = {e: []}"]
    INIT --> LOOP{"for t in range(num_tokens):\nfor k in range(top_k):"}
    LOOP -->|每 token 每 expert| ASSIGN["e = expert_indices[t][k]\nexpert_inputs[e].append(tokens[t])\norder_map[e].append(t)"]
    ASSIGN --> LOOP
    LOOP -->|全部 token 处理完成| STACK["将 expert_inputs[e] 转换为\nnp.ndarray (stack)"]
    STACK --> DONE([返回 DispatchResult\n含 expert_inputs + order_map])
```

### 4.5 moe/combine.py

```mermaid
flowchart TD
    START([输入 dispatch_result, expert_outputs]) --> LOOKUP["构建反向查找表:\nexpert → {original_token: local_position}\n基于 order_map"]
    LOOKUP --> INIT_COMB["combined = zeros(num_tokens, hidden_dim)"]
    INIT_COMB --> LOOP{"for t in range(num_tokens):"}
    LOOP -->|每个 token| K_LOOP{"for k in range(top_k):"}
    K_LOOP -->|每个 expert| FIND["e = expert_indices[t][k]\nw = weights[t][k]\nlocal_pos = lookup[e][t]"]
    FIND --> ADD["combined[t] += w * expert_outputs[e][local_pos]"]
    ADD --> K_LOOP
    K_LOOP -->|top-k 累加| LOOP
    LOOP -->|全部 tokens| DONE([返回 combined output\nshape (num_tokens, hidden_dim)])
```

---

## 五、面试关键点

### Ring AllReduce 面试关键点

1. **通信量为什么是 O(2N)？** 两阶段各需 W-1 步，每步发送 N/W 元素，总计 2N(W-1)/W，当 W 大时趋近 2N。代码中 `range(W-1)` 循环体现步数，`chunk_len = N // W` 体现数据分片。
2. **Scatter-reduce 结束时 fully-reduced chunk 在哪个位置？** 在 rank r 的 `(r+1) % W` 位置（不是 r），需要一次 reorder 再进入 all-gather。`reduced_idx = (r + 1) % W` 在代码行 109 明确展示。
3. **所有 rank 最终结果一致如何保证？** All-gather 每步每个 rank 只修改一个 slot（`recv_target`），3 步后所有 slot 被填满。测试 `test_all_ranks_identical` 验证。
4. **tensor 不能被 W 整除怎么办？** 代码通过 `assert len(ranks[0].tensor) % W == 0` 直接断言。生产系统需 padding。
5. **和 Tree AllReduce 的优劣？** Ring 带宽最优（O(N)），但延迟与 W 成正比；Tree 延迟 O(log W)，适合小消息。NCCL 根据消息大小自动选择算法。

### ReduceScatter / AllGather 面试关键点

1. **ReduceScatter 和 Ring AllReduce 的关系？** ReduceScatter 是 Ring AllReduce 的第一阶段。代码实现中直接复用一模一样的 scatter-reduce 循环。
2. **AllGather = 逆 ReduceScatter？** 不完全是——AllGather 没有 reduce，只有纯数据拷贝。但 AllReduce = ReduceScatter + AllGather 这个关系成立。
3. **AllGather 中每步发送哪个 chunk？** `send_idx = (r - step) % W`——每个 rank 每步发送的 chunk 在变化，先把最远（最早接收到的）chunk 先转发出去。
4. **ReduceScatter 的输出拼接验证逻辑？** 将各 rank 的归约 chunk 按 index 拼接，应该等于完整的 AllReduce 结果。测试 `test_concatenated_equals_full_reduce` 验证此属性。
5. **独立使用场景？** ReduceScatter 可用于 ZeRO optimizer 的梯度分片（每个 rank 只保留自己的梯度片）；AllGather 可用于 Tensor Parallelism 的激活收集。

### MoE Dispatch / Combine 面试关键点

1. **Dispatch 为什么不是 broadcast？** 因为不同 expert 需要不同 token 子集，是 All-to-All 模式。代码中 `for t in range(num_tokens): for k in range(top_k):` 清楚地展示了每个 token 被打包到对应 expert 的 list。
2. **order_map 为什么必不可少？** Expert 接收的 token 顺序由 dispatch 决定，与原始 batch 顺序无关。combine 时需要 order_map 反向映射 token→expert_local_position。
3. **Top-k 权重如何参与 combine？** `combined[t] = Σ w_k * expert_k[local_pos]`。代码中 `for k in range(top_k)` 循环展示了这个加权求和。
4. **token 重复发送给多个 expert 的含义？** Top-k > 1 时，token 被复制到多个 expert 的输入中。这是 MoE 的核心设计：每个 token 由多个 expert 处理并加权合并、互补。测试 `test_topk_2_duplication` 验证重复计数。
5. **负载均衡问题？** Router 输出显示 expert 0 收到 0 个 token，expert 2 收到 6 个。实际系统中需辅助损失函数（auxiliary loss）和容量限制（capacity）来均衡各 expert 负载。

---

## 六、项目限制

### 明确没有实现的内容

1. **没有真实 NCCL** — 所有 send/recv/reduce 操作都是 numpy 数组的本地拷贝。代码中的 `SimRank.send()` 返回 `.copy()`，`SimRank.reduce()` 执行 numpy `a + b`。没有 NCCL 初始化、通信组管理、异步操作。

2. **没有真实 GPU kernel** — 没有 CUDA kernel launch，没有 GPU 显存分配。`SimRank.tensor` 是 `np.ndarray`，不是 `torch.Tensor` 或 GPU tensor。

3. **没有真实 RDMA** — 没有 RDMA verbs API，没有 memory registration，没有 zero-copy。通信延迟和吞吐是 Python 级别的，无实际意义。

4. **没有 torch.distributed** — 没有 `torch.distributed.init_process_group`，没有 `send`/`recv`/`all_reduce` 等真正的分布式操作。torch 在环境中存在但从未被代码引入。

5. **没有多机通信** — 所有 rank 在同一进程中模拟，没有 socket/网络层面的通信。ring 拓扑是 Python list 中的索引运算，不是真正的网络拓扑。

6. **没有训练框架** — 没有 forward pass、backward pass、optimizer、loss 计算、数据加载。项目止步于通信原语本身。

7. **没有性能优化** — 基准测试显示 ring 比 naive 还慢（ratio=0.2x）。这是因为 Python 中模拟通信没有真实开销，纯 numpy 操作的次数更多。这不是 bug，而是模拟的特征。

### 为什么不做？

| 未实现 | 原因 |
|--------|------|
| 真实 NCCL/GPU | 增加依赖和复杂度，分散对数据流核心的教学目标 |
| 多机通信 | 需要在多台机器部署，带来网络配置负担 |
| 训练框架 | 训练细节（loss、optimizer、data loader）与通信原语正交 |
| 极致性能 | 教学代码追求清晰，不追求执行效率 |
| 更复杂的拓扑 | Ring 是分布式通信的基础，理解 ring 后可以扩展到 tree、double tree |

### 项目定位

这是一个 **educational / interview-oriented lab**，不是生产系统。它适合：

- 面试前快速复习分布式通信原语的核心数据流
- 教学环境中展示 AllReduce 的工作原理
- 作为深入研究 NCCL/DeepSpeed/Megatron 前的第一步

所有结论均可由代码和测试输出验证。
