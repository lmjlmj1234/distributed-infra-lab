# MoE Dispatch & Combine 详解

## 问题背景

Mixture-of-Experts (MoE) 是**条件计算**的一种形式。在 Transformer 中，MoE 层替代了部分 FFN 层：每个 token 只激活少数几个"专家"（expert），而非全部参数。

这引出了分布式问题：
- 不同 expert 可能存放在不同 GPU 上
- token 需要被路由到 expert 所在的 GPU（**Dispatch**）
- expert 计算结果需要被送回并合并到原始 token 顺序（**Combine**）

## MoE 架构概览

```mermaid
flowchart TD
    subgraph Input["输入 Token"]
        T0[Token 0]
        T1[Token 1]
        T2[Token 2]
    end
    
    Router[Router / Gate\n小网络 → softmax top-k]
    
    subgraph Experts["4 个 Expert (可能分布在 4 个 GPU)"]
        E0[Expert 0]
        E1[Expert 1]
        E2[Expert 2]
        E3[Expert 3]
    end
    
    Combine[Combine\n加权求和 + 还原顺序]
    
    T0 & T1 & T2 --> Router
    Router -- "Token 0,2 → Expert 2" --> E2
    Router -- "Token 0,1 → Expert 3" --> E3
    Router -- "Token 1 → Expert 1" --> E1
    
    E2 & E3 & E1 --> Combine
    Combine --> Out[Output Tokens]
```

## Dispatch

### 什么是 Dispatch？

根据 router 的决策，把 token 发往对应的 expert。

```mermaid
sequenceDiagram
    participant Router as Router
    participant Expert1 as Expert 1 (GPU 1)
    participant Expert2 as Expert 2 (GPU 2)
    
    Router->>Router: Token 0 → Expert 2 (w=0.7), Expert 3 (w=0.3)
    Router->>Router: Token 1 → Expert 3 (w=0.6), Expert 1 (w=0.4)
    
    Note over Router,Expert2: Dispatch: all-to-all 通信
    Router->>Expert1: Token 1 (hidden_state)
    Router->>Expert2: Token 0, Token 2 (hidden_states)
    
    Note over Router: order_map 记录映射：
    Note over Router: expert 1: [1]
    Note over Router: expert 2: [0, 2]
```

### 为什么 Dispatch 不是 broadcast？

因为**每个 expert 需要不同的 token 子集**。Broadcast 是把相同数据发给所有节点，而 Dispatch 是每个节点获得不同的数据子集——这是 all-to-all 通信模式。

### order_map 的作用

每个 expert 收到 token 后，它们的输入顺序和原始批次中的顺序不同。`order_map` 记录了这种映射：

```
order_map[expert_2] = [0, 2]  # expert 2 的 token 0 来自原始 token 0, token 1 来自原始 token 2
```

## Combine

### 什么是 Combine？

把每个 expert 的输出按照 router 权重加权求和，恢复到原始 token 顺序。

```mermaid
sequenceDiagram
    participant Expert1 as Expert 1
    participant Expert2 as Expert 2
    participant Combine as Combine
    
    Note over Expert1,Expert2: Expert 输出各自的结果
    Expert1->>Combine: output[0] (for orig token 1)
    Expert2->>Combine: output[0] (for orig token 0)
    Expert2->>Combine: output[1] (for orig token 2)
    
    Note over Combine: 根据 order_map 恢复顺序
    Note over Combine: weight 加权求和
    Combine->>Combine: output[0] = w00 * Expert2_out[0] + w01 * Expert3_out[0]
    Combine->>Combine: output[1] = w10 * Expert1_out[0] + w11 * Expert3_out[1]
```

### 加权合并公式

对于原始 token `t`，其最终输出为：

```
output[t] = Σ_k weight[t][k] × expert_outputs[expert_indices[t][k]][local_pos]
```

其中 `local_pos` 由 order_map 给出。

## 简化示例

- 4 个 token，hidden_dim=2，top_k=2，4 个 expert
- Token 0 → Expert 2 (w=0.6), Expert 3 (w=0.4)
- Token 1 → Expert 3 (w=0.5), Expert 1 (w=0.5)

```
Expert 1 收到：[Token 1]              → order_map[1] = [1]
Expert 2 收到：[Token 0]              → order_map[2] = [0]
Expert 3 收到：[Token 0, Token 1]     → order_map[3] = [0, 1]

Expert 1 输出：[A]
Expert 2 输出：[B]
Expert 3 输出：[C, D]

Combine 后：
  output[0] = 0.6 * B + 0.4 * C
  output[1] = 0.5 * D + 0.5 * A
```

## 面试官可能追问的问题

### 1. 为什么需要 order_map？不能只用 token index 吗？

- Expert 收到的 token 是**无序排列**的（哪个 token 先到达不确定）
- 多个 expert 的输出需要被**映射回原始顺序**
- order_map 记录了每个 expert 输入 token 的原始位置，这是 combine 的唯一正确依据

### 2. Dispatch 和 All-to-All 通信是什么关系？

Dispatch 就是 **All-to-All** 的一种特例。在分布式 MoE 中：
- 每个 GPU 把 token 发往其他 GPU（Expert 所在位置）
- 每个 GPU 从其他 GPU 接收 token
- 这正是 All-to-All 通信模式

### 3. MoE 的负载均衡问题如何处理？

如果不加控制，某些 expert 可能收到远超其他 expert 的 token。常用方法：
- **Auxiliary Loss（辅助损失）**：对 router 添加负载均衡损失
- **Expert Capacity**：每个 expert 有容量上限，超出部分丢弃或转发（Drop/Top-K Routing）
- **GShard/Balancing Gate**：DeepMind 的 GShard 中使用了 capacity factor

### 4. Drop tokens（Token Dropping）是什么意思？

当某个 expert 收到的 token 超过 capacity 时，超出的 token 被**丢弃**（其信息直接从残差连接通过，不经过 expert）。虽然损失信息，但保证了计算量的均衡。

### 5. 本项目的 Dispatch 和真实系统的差异？

- 本项目：单机模拟，无真实网络通信
- 真实系统：使用 NCCL All-to-All + RDMA，token 通过 GPU 间通信迁移
- 真实系统：需要考虑 capacity、padding、tensor parallel 的叠加
