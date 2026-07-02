# Reduce-Scatter & All-Gather 详解

## 问题背景

**AllReduce = ReduceScatter + AllGather**

Ring AllReduce 的两步可以独立使用：

- **Reduce-Scatter**：把分布式归约的结果分散到各节点，每个节点只保留结果的一部分。常用于模型并行中作为梯度同步的前置步骤。
- **All-Gather**：各节点把自己持有的数据广播给所有节点。常用于模型并行的前向/后向计算中的 tensor 收集。

## ReduceScatter

### 数据流

```mermaid
sequenceDiagram
    participant R0 as rank 0 [1,1,1,1,1,1,1,1]
    participant R1 as rank 1 [2,2,2,2,2,2,2,2]
    participant R2 as rank 2 [3,3,3,3,3,3,3,3]
    participant R3 as rank 3 [4,4,4,4,4,4,4,4]
    
    Note over R0,R3: Step 1: 各发送 chunk[i]，接收 chunk[i-1] 并累加
    R0->>R1: chunk 0 [1,1]
    R3->>R0: chunk 3 [4,4]
    Note over R0: chunk[3] = [5,5]
    
    R1->>R2: chunk 1 [2,2]
    R0->>R1: chunk 0 [1,1]
    Note over R1: chunk[0] = [3,3]
    
    Note over R2,R3: (类似)
    
    Note over R0,R3: Step 2-3: 继续转圈累加
    
    Note over R0: chunk[1] = [10,10] ← 负责 chunk 1
    Note over R1: chunk[2] = [10,10] ← 负责 chunk 2
    Note over R2: chunk[3] = [10,10] ← 负责 chunk 3
    Note over R3: chunk[0] = [10,10] ← 负责 chunk 0
```

### 简化的例子 (W=2)

rank 0: `[1, 2]`, rank 1: `[3, 4]`

**Step 1 (scatter-reduce)：**
- rank 0 发 chunk 0 `[1]` → rank 1，接收 chunk 1 `[4]` → 累加到 chunk 1: `[2+4]=[6]`
- rank 1 发 chunk 1 `[4]` → rank 0，接收 chunk 0 `[1]` → 累加到 chunk 0: `[3+1]=[4]`

**结果：**
- rank 0: chunk 1 = `[6]`
- rank 1: chunk 0 = `[4]`

拼接：`[4, 6]` = 完整 AllReduce 结果 ✓

## AllGather

### 数据流

```mermaid
sequenceDiagram
    participant R0 as rank 0 (owns chunk 0)
    participant R1 as rank 1 (owns chunk 1)
    participant R2 as rank 2 (owns chunk 2)
    participant R3 as rank 3 (owns chunk 3)
    
    Note over R0,R3: Step 1: 每个 rank 发送自己的 chunk 到下一个
    R0->>R1: chunk 0
    R3->>R0: chunk 3
    Note over R0: 得到 chunk 3
    Note over R1: 得到 chunk 0
    
    Note over R0,R3: Step 2-3: 继续转发
    Note over R0: 得到 chunk 3,2,1
    Note over R1: 得到 chunk 0,3,2
    Note over R2: 得到 chunk 1,0,3
    Note over R3: 得到 chunk 2,1,0
    
    Note over R0,R3: 最终每个 rank 都有 [chunk0, chunk1, chunk2, chunk3]
```

### 简化的例子 (W=2)

rank 0: `[1]`, rank 1: `[2]`

**Step 1：**
- rank 0 发 `[1]` → rank 1，rank 1 发 `[2]` → rank 0
- rank 0: `[1, 2]`, rank 1: `[1, 2]` ✓

## 与 AllReduce 的关系

```
AllReduce = ReduceScatter + AllGather
```

如果只有 ReduceScatter + AllGather 还不够吗？

**关键点**：Ring AllReduce 的巧妙之处在于**两个阶段使用同一条环**，数据不断流动，不需要额外的协调。先做分段归约，再做全收集——整个过程可以在环上无缝流水。

## 面试官可能追问的问题

### 1. AllGather 的通信量是多少？

每个 rank 发送 `(W-1) * chunk_size` 个元素，总通信量 = `O(N * (W-1)/W)` ≈ `O(N)`。

### 2. ReduceScatter 是否一定是 AllReduce 的前半部分？

不一定。ReduceScatter 可以独立用于：
- 分布式 BatchNorm 的统计量同步
- Distributed Optimizer（ZeRO）中梯度归约后各 rank 只保留一份分片
- 混合并行中的梯度同步

### 3. 如果某个 rank 故障，ReduceScatter 会怎样？

如果 rank 故障，环断裂，需要重新构建拓扑（例如跳过故障节点）。NCCL 2.8+ 支持 NVLink 域内自动恢复，跨节点依赖网络层容错。

### 4. AllGather 有没有更优的实现？

对于小数据，可以用 broadcast 链（binomial gather + broadcast），延迟从 `O(W)` 降到 `O(log W)`。对于大数据，Ring 仍然是带宽最优的。
