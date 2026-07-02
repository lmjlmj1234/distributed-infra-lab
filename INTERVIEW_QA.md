# Distributed Infra Lab — Interview Q&A

面向 AI Infra 岗位面试的答辩材料。基于 distributed-infra-lab 项目的实际代码和测试输出（23 tests passed, 4 demos verified）。

---

## 一、项目介绍

### 1 分钟版本

> 这是一个**分布式通信原语的教学项目**，用约 1500 行 Python + numpy 模拟实现。
>
> 它演示了 5 个核心原语：Ring AllReduce、ReduceScatter、AllGather、MoE Dispatch 和 MoE Combine。
> 每个原语都有带详细日志的 demo 和完整的 pytest 测试（23 passed）。
>
> **证明了面试者能分清 AllReduce 的两阶段、理解 MoE 的 All-to-All 通信模式、能解释 order_map 为什么是必须的**。
>
> 它**没有实现**真实 NCCL、RDMA、GPU kernel 或训练框架——它是一个 educational lab，不是生产系统。

### 3 分钟版本

> **为什么做这个项目**：AI Infra 面试中 Ring AllReduce 和 MoE 路由几乎必考，但网上资料要么只有公式看不到数据流，要么被封装在 NCCL/DeepSpeed/Megatron 里。这个项目让每个字节的流动都清晰可见。
>
> **实现了什么**：5 个独立模块，4 个可运行 demo，23 个 pytest 用例。
> Ring AllReduce 分两阶段——scatter-reduce（W-1 步累加）+ all-gather（W-1 步收集）。
> MoE 路由完整走通 router → dispatch（order_map 记录）→ combine（加权求和）。
>
> **证明了什么能力**：
> - 理解分布式通信的拓扑和通信量分析
> - 能独立实现和验证 AllReduce 算法
> - 理解 MoE 的 all-to-all 通信模式和 token 路由机制
> - 能写教学级文档（含 Mermaid 图和面试 Q&A）
>
> **没有实现什么**：真实 NCCL/GPU/RDMA 调用、多机通信、训练框架、性能优化。

### 5 分钟版本

> *（在前面的基础上增加以下内容）*
>
> **项目结构**：代码分 4 层。common（SimRank 模拟 GPU rank、tensor 分片合并），collectives（ring_allreduce 以 allgather 为子模块复用，reduce_scatter 独立），moe（router → dispatch → combine 三组件），以及 benchmarks 和 docs。
>
> **一个关键细节**：Ring AllReduce scatter-reduce 结束后，fully-reduced chunk 不在 rank r 的 slot r，而在 slot (r+1)%W。代码中 `allgather_chunks = [owned_chunks[(r - 1) % W] for r in range(W)]` 进行一次循环右移。这个细节在 NCCL 中以不同方式处理，但能准确说出它说明对算法实现的真正理解。
>
> **项目限制**：benchmark 显示 ring "比 naive 慢"——因为 Python 模拟没有真实通信延迟，纯 numpy 次数越多越慢。真实系统中 ring 对带宽的节省来源于 RDMA 下通信与计算可以流水线重叠。

---

## 二、核心问题答辩

### Q1: 为什么需要 Ring AllReduce？

**问题本质**：分布式训练中每个 GPU 独立计算梯度，AllReduce 用于在所有 GPU 间同步这些梯度。

**朴素方案**：All-to-All Broadcast。每个 GPU 把梯度发给所有其他 GPU。通信量 = O(N * (W-1))。8 GPU 时每 GPU 发 7 次，每增加一个 GPU 带宽需求就增加一份。

**Ring 方案**：把 GPU 组织成逻辑环。每个 GPU 只和左右邻居通信。数据分片后沿环流转。

```
Naive:   每 rank 发 W-1 次广播    → 总通信量 O(N*W)
Ring:    每 rank 发 2(W-1) 次切片  → 总通信量 O(2N)（与 W 无关）
```

**Ring 的核心优势**是通信量与 GPU 数量解耦：100 块 GPU 和 4 块 GPU 每卡发送的总数据量几乎相同。代码中每个 rank 每步只发送一个 chunk（N/W 元素），共 2(W-1) 步。`chunk_len = len(ranks[0].tensor) // W` 体现了每个 chunk 大小随 W 增加而减小，总发送量固定。

**代价**：步数增加（2W-2），延迟随 W 线性增长。小模型下 Tree AllReduce 通过 O(log W) 步数换更优延迟。

**本项目实现**：`ring_allreduce.py` 中 `range(W-1)` 的 scatter-reduce 循环 + `allgather()` 调用，每步打印发送/接收/归约的 chunk 详情。

### Q2: Ring AllReduce 为什么比 Parameter Server 更均衡？

**Parameter Server 模型**：一个或多个中心 server 节点保存完整参数，所有 worker 在反向传播后把梯度 push 到 server，server 聚合后再 broadcast 回去。

**PS 的瓶颈**：
- **网络带宽不对称**：Server 节点的上行/下行带宽需要 = W * 单卡带宽。4 卡时 server 需要 4 倍带宽，100 卡时需要 100 倍——这不可能。
- **同步瓶颈**：所有 worker 同时 push，server 成为串行点。
- **SPOF**：Server 故障导致训练中断。多 PS 分片缓解但不能完全解决。

**Ring 的均衡性**：
- 每个 rank 的发送和接收带宽需求完全相等（都是 2N）
- 没有中心节点，每个 rank 只和邻居通信
- 带宽压力均匀分散在所有 rank 上——"分布式"的本质

**量化的差异**：
```
PS:    server 通信量 = W * N（随 W 线性增长）
Ring:  每 rank 通信量 = 2N（与 W 无关）
```

### Q3: Ring AllReduce 的 reduce-scatter phase 在做什么？

Reduce-scatter 的目标是：把分布在 W 个 rank 上的 tensor 进行分布式归约，但结果**分散**在各个 rank 上——每个 rank 只持有归约结果的一个分片。

**具体做法**（代码中 `ring_allreduce.py` 的 Phase 1）：

1. **拆 tensor**：每 rank 把本地 tensor 均匀拆成 W 个 chunk。
2. **建立环**：每个 rank 只与左右邻居通信。rank r 向左邻 (r-1)%W 收数据，向右邻 (r+1)%W 发数据。
3. **W-1 步轮转累加**：第 s 步（从 0 开始），rank r 发送 chunk[(r-s)%W]，接收并累加 chunk[(r-s-1)%W]。

**示例**（4 rank, 每 rank 8 元素）：

```
Step 1:  rank 0 发 chunk[0][1,1]  → rank 1 → rank 1 的 chunk[0] += [1,1]
         rank 3 发 chunk[3][4,4]  → rank 0 → rank 0 的 chunk[3] += [4,4]
         （依此类推）
Step 3:  rank 0 的 chunk[1] = [10,10] ✓（收集了所有 4 个 rank 在 chunk[1] 的贡献）
```

**关键结论**：step s 完成后，每个 rank 的 chunk[(r-s-1)%W] 已经累计了 s+1 个 rank 的贡献。W-1 步后，rank r 的 chunk[(r+1)%W] 积累了全部 W 个 rank 的贡献。

### Q4: Ring AllReduce 的 all-gather phase 在做什么？

All-gather 的目标是：把 reduce-scatter 后分散在各 rank 的归约分片**复制**到每个 rank，使所有 rank 最终持有一致的完整结果。

**具体做法**（代码中封装在独立的 `allgather.py` 中，`ring_allreduce.py` 直接调用）：

1. **输入**：经 reorder 后的 owned_chunks——rank r 持有完整归约结果的 chunk r。
2. **W-1 步转发**：第 s 步，rank r 发送 chunk[(r-s)%W] 到右邻，接收左邻的 chunk 填入 slot[(r-s-1)%W]。
3. **所有 slot 填满后**：每个 rank 拼接所有 chunk 得到完整 tensor。

**和 reduce-scatter 的区别**：

| | Reduce-Scatter | All-Gather |
|--|---------------|------------|
| 操作 | 加法归约（数据合并） | 纯拷贝（数据扩散） |
| 结果 | 每个 chunk 不同（归约 chunk） | 所有 rank 相同（完整结果） |
| 依赖 | 需要累加 | 只需要赋值 |

**本项目实现的关系链**：

```
ring_allreduce():
    Phase 1: scatter-reduce (内联实现)
    Phase 2: call allgather(owned_chunks)  ← 复用了独立 allgather 模块
```

### Q5: 为什么 AllReduce 可以拆成 ReduceScatter + AllGather？

这是一个**算法分解**的问题。

**直观解释**：假设你有一个方程组要解，每个同事都算了一部分——你要先分别收集每个人的结果片段（ReduceScatter：每人都有一份总结果的不同部分），再把总结果的完整拷贝发给每个人（AllGather：人人都看到全貌）。

**数学解释**：

```
AllReduce(tensor) 的目标：∀r: result[r] = Σᵢ tensor[i]

等价于两步：
1. ReduceScatter：∀r: chunk[r] = Σᵢ tensor[i]_chunk_r
2. AllGather：    ∀r: result[r] = concat(chunk[0], ..., chunk[W-1])
                  = concat(Σᵢ tensor[i]_chunk_0, ..., Σᵢ tensor[i]_chunk_W-1)
                  = Σᵢ (concat(tensor[i]_chunk_0, ..., tensor[i]_chunk_W-1))
                  = Σᵢ tensor[i] = AllReduce 结果 ✓
```

**项目代码中的体现**：`ring_allreduce.py` 中 Phase 1 计算分散的归约 chunk，Phase 2 调用 `allgather.py`。`reduce_scatter.py` 独立实现了 Phase 1 的逻辑。

### Q6: ReduceScatter 和 AllGather 分别解决什么问题？

**ReduceScatter** 解决：需要**分布式归约**但不需要每个节点都持有完整结果的问题。

典型场景：
- **ZeRO Distributed Optimizer**：梯度归约后每个 rank 只保留自己负责的参数 partition 的梯度，不保留全部。这直接把 optimizer state 的内存开销降低了 W 倍。
- **BatchNorm 统计量同步**：各 rank 的 BN 统计量只需归约到各节点持有分片。
- **作为 AllReduce 的组件**。

**AllGather** 解决：需要**分布式收集**的问题。

典型场景：
- **Tensor Parallelism 前向**：Megatron 的 column-parallel linear 输出被拆在两块 GPU 上，需要 all-gather 恢复完整输出。
- **数据加载**：各 rank 处理不同数据，需要交换 embedding 或 index 时的收集操作。
- **作为 AllReduce 的组件**。

**互为逆操作**：ReduceScatter 把一个完整 tensor 归约分散为 W 个 chunk；AllGather 把 W 个 chunk 合并回一个完整 tensor。它们之间没有信息损失，组合起来等于 AllReduce。

**测试验证**（`test_reduce_scatter.py`）：
```python
full = merge_chunks(chunks)  # 各 rank 的 chunk 按序拼接
expected = sum(tensors[r] for r in range(W))  # 等于全量归约
assert np.allclose(full, expected)  # ✓
```


### Q7: MoE Dispatch 为什么不是简单 broadcast？

**Broadcast 的定义**：相同数据发给所有接收方（一对多）。

**Dispatch 的模式**：不同数据发给不同接收方（多对多）。

MoE 中，router 为每个 token 选择 top-k 个 expert。假设 6 个 token 和 4 个 expert：

```
token 0 -> expert 2, 3
token 1 -> expert 2, 3
...
expert 2 收到 6 个 token，expert 0 收到 0 个
```

**每个 expert 收到的 token 集合完全不同**——这是 All-to-All 通信模式，不是 broadcast。

如果 expert 分布在不同 GPU 上，dispatch 需要把 token 的 hidden states 物理迁移到目标 GPU。这对应 NCCL 的 `alltoall` 操作，而不是 `broadcast`。

### Q8: 为什么每个 token 只发给 top-k experts？

这是 MoE **条件计算**的核心设计：用多个 "expert" FFN 替代标准 FFN，每个 token 只激活其中 k 个。

- **计算效率**：Mixtral 8x7B 总参数量 ~47B，但每个 token 只激活 2 个 expert -> 推理计算量 ~12B
- **模型容量**：参数总量大（记忆容量大），但每次推理计算量固定
- **为什么不是 top-1**：容量不足 + expert collapse
- **为什么不是全部**：退化为密集模型

**top-2 是实践标准**：Mixtral、DeepSeek-V2、GShard 都使用 top-2。折中计算效率和模型质量。

### Q9: MoE Combine 为什么需要 order_map？

因为 expert 收到的 token 顺序由 dispatch 过程决定，和原始 batch 顺序无关。

**示例**：Expert 3 的 order_map = [0, 1, 2, 4, 5] 意味着其 output[0] 对应原始 token 0，output[1] 对应 token 1，等等。output[2] 对应 token 2，output[3] 对应 token 4（跳过了 token 3）。

Combine 时通过反向查找表将 expert 的 local position 映射回 original token index，确保加权求和的目标位置正确。

### Q10: MoE Combine 为什么需要 router weights？

不同 expert 对同一 token 的贡献应当不同。Softmax 归一化的权重使得贡献总和为 1。

例如 token 0 的权重为 [0.702, 0.298]，expert 3 的贡献近乎 expert 2 的 2.4 倍。简单平均会忽视这种差异，导致最终输出偏向计算最多的 expert 而非最重要的 expert。

### Q11: 如果 token 顺序恢复错了，会发生什么？

**灾难性后果**：Token 的 hidden state 和其对应的 label/position encoding 错位——模型对位置 i 用 token j 的信息做预测。这是静默错误：没有报错、loss 可下降、但最终评估异常。调试极难。

### Q12: RDMA 为什么比 TCP 更适合分布式训练？

TCP 路径：GPU -> CPU -> Socket Buffer -> NIC（4 次拷贝 + 内核切换），CPU 占用 30-70%。
RDMA 路径：GPU（注册显存）-> HCA -> 网络（0 次 CPU 拷贝），CPU 占用 0-5%。

梯度同步是带宽敏感型操作，每步传输 GB 级数据。RDMA 的 zero-copy + kernel bypass 让带宽利用率达 95%+，TCP 下 CPU 被网络栈吃满。

### Q13: 为什么本项目没有实现真实 RDMA？

RDMA 需要 InfiniBand HCA / RoCE 网卡硬件。教学焦点是通信模式而非硬件细节。概念在 `docs/rdma_vs_tcp.md` 中呈现。

### Q14: 这个项目和 NCCL 的差异是什么？

本项目: Python + numpy, 本地 copy 模拟, 逻辑单 ring，教学目的。
NCCL: C++ + CUDA, GPU RDMA/NVLink, 自适应拓扑（ring/tree/nvlink）, 极致优化。

本项目教 NCCL "做什么"而非"怎么做"。

### Q15: 这个项目和 Megatron / DeepSpeed 的差异是什么？

Megatron/DeepSpeed 用通信原语搭建完整训练系统（TP/PP/DP/ZeRO/MoE）。本项目理解原语本身的数据流。类比：本项目像 ALU 逻辑门，Megatron/DeepSpeed 像完整 CPU。

---

## 三、白板讲解脚本

### 脚本 1：Ring AllReduce（5 分钟）

**0:00 - 0:30 | 问题引出**
"分布式训练中每块 GPU 各自算梯度，但更新前必须让所有 GPU 看到相同的平均梯度——这就是 AllReduce 解决的问题。最直接的方式是每块 GPU 把梯度广播给所有其他卡，但假设有 100 张卡，每张卡要发 99 次——带宽需求随卡数线性增长。怎么优化？"

**0:30 - 1:30 | 方案概览**
"Ring AllReduce 的答案是：把 GPU 排成一个逻辑环。每张卡只和左右邻居说话。数据拆成 chunk 在环上流动。不管有多少卡，每张卡总共只发送 2N 个元素（N 是梯度总大小）。注意，2N 和卡数 W 无关。"

1:30 - 3:00 | 数据流（白板上画 4 个 rank 的环）
"第一阶段叫 scatter-reduce。4 张卡，每张有 8 个元素的梯度，拆成 4 个 chunk 每 chunk 2 元素。"

"Step 1：rank 0 把 chunk 0 发给 rank 1，同时从 rank 3 收到 chunk 3——收到后累加到自己的 chunk 3 上。1+4=5。其他卡同理。"

"Step 2：继续转圈。注意每步发送的 chunk 索引在变——Step 1 发 chunk 0，Step 2 发 chunk 3（刚刚累加过的），Step 3 发 chunk 2。"

"3 步后，每个 rank 有一个 chunk 累加了所有 4 张卡的数据：rank 0 的 chunk 1=10，rank 1 的 chunk 2=10，rank 2 的 chunk 3=10，rank 3 的 chunk 0=10。"

**3:00 - 4:00 | 第二阶段 + 清理（白板上继续）**
"第二阶段叫 all-gather。需要把分散在各 rank 的归约 chunk 复制给所有人。但注意，归约 chunk 目前不在正确的位置——rank 0 持有的是 chunk 1 的归约结果，不是 chunk 0。"

"先做一次 reorder：把 rank 0 的 chunk 1（归约后）给到最终 chunk 1 的位置，rank 3 的 chunk 0 给到 chunk 0 的位置……这样 rank r 现在持有 chunk r 的归约结果。"

"然后 3 步 all-gather：每步每 rank 发送自己的 chunk 给下家，收到上家的 chunk 填到对应 slot。3 步后所有 slot 填满，每个 rank 有完整的 [10,10,10,10,10,10,10,10]。"

**4:00 - 4:30 | 代价分析**
"代价：2(W-1) 步，延迟与 W 成正比。小数据时不如 tree allreduce（log W 步）。现代框架（NCCL）根据消息大小自动选择算法。"

**4:30 - 5:00 | 项目实现与差异**
"本项目的 ring_allreduce 代码完全按这 5 步实现：split -> scatter-reduce loops -> extract -> reorder -> allgather。23 个测试验证了 2/4/8 rank 和随机值。真实 NCCL 在此基础上加了 GPU kernel launch、NVLink 拓扑感知、异步流水线。"

### 脚本 2：ReduceScatter + AllGather（5 分钟）

**0:00 - 0:30 | 问题引出**
"Ring AllReduce 实际上由两个独立的子操作组成。这两个子操作在其他场景下也单独有用。"

**0:30 - 2:00 | ReduceScatter**

"ReduceScatter 做分布式归约但结果分散在各节点——每个节点只拿到归约结果的一个分片。"

"白板上画 4 个 rank，每 rank 8 元素。拆 chunk -> W-1 步环上累加。完成后 rank 0 有 chunk 0 的归约结果 [10,10]，rank 1 有 chunk 1 的 [10,10]……"

"测试验证：merge_chunks([rank0_chunk, rank1_chunk, ...]) = 完整 AllReduce 结果。这个等式在 `test_reduce_scatter.py` 中通过断言验证。"

"**应用场景**：ZeRO Distributed Optimizer。梯度归约后每 rank 只保留自己的参数分片梯度，不保留全部。Optimizer state 内存降低 W 倍。"

**2:00 - 3:30 | AllGather**

"AllGather 是逆操作：各节点持有不同数据分片，想收集到完整数据。"

"白板上画 4 个 rank 各持 [1,1]/[2,2]/[3,3]/[4,4]。W-1 步环上转发：每步发 chunk[(r-s)%W] 到右邻，收到左邻的数据填对应 slot。"

"3 步后所有 rank 都有 [1,1,2,2,3,3,4,4]。"

"**应用场景**：Megatron 的 Tensor Parallelism。Column-parallel linear 的输出被拆在两块 GPU 上，需要 all-gather 恢复完整输出。"

**3:30 - 4:00 | AllReduce 的关系**

"所以 AllReduce = ReduceScatter + AllGather。项目代码中 ring_allreduce 的 Phase 1 是 reduce_scatter（内联实现），Phase 2 是 allgather（独立模块调用）。"

**4:00 - 4:30 | 独立 vs 组合**
"组合使用：Ring AllReduce。单独使用：ReduceScatter（ZeRO）、AllGather（TP）。理解分解有助于理解更复杂的通信模式。"

**4:30 - 5:00 | 项目差异**
"本项目 ReduceScatter 和 AllGather 的每步拓扑相同（逻辑环）。实际 NCCL 中 AllGather 和 ReduceScatter 可能使用不同的底层 kernel。"

### 脚本 3：MoE Dispatch + Combine（5 分钟）

**0:00 - 0:30 | 问题引出**
"MoE 层用多个 expert FFN 替代标准 FFN，每个 token 只激活部分 expert。这带来了分布式问题：expert 可能在不同 GPU 上，token 怎么过去？怎么回来？"

**0:30 - 1:00 | 方案概览**
"两阶段：Dispatch（token 发往 expert）和 Combine（expert 输出合并后召回）。中间需要 order_map 记录映射。"

**1:00 - 2:30 | Router 和 Dispatch**

"Router 是一个小网络，输出每个 token 对所有 expert 的 score。选 top-2 -> softmax 出权重。"

"白板上列 6 个 token、4 个 expert。token 0 -> expert 2 (w=0.702), expert 3 (w=0.298)。"

"Dispatch 根据 router 决策把 token hidden states 物理发送到对应 expert。注意这是 All-to-All——不同 expert 收到不同的 token 集合。"

"同时记录 order_map：expert 2 的 input[0]=token 0, input[1]=token 1...expert 3 的 input[0]=token 0, input[1]=token 1, input[2]=token 2, input[3]=token 4..."

**2:30 - 3:30 | Combine**

"每个 expert 对自己的 token 做 FFN 计算。现在需要把输出收回来，恢复原始顺序。"

"Combine 分三步：
1. 根据 order_map 建立反向查找表：expert e 的 input 中位置 j 对应原始 token t
2. 对每个原始 token t，找出哪些 expert 处理过它（top-k），以及位置和权重
3. 加权求和：combined[t] = sum(w_k * expert_k.output[local_pos_k])"

"白板上手算至少一个 token 的 combine：假设 token 0 的权重 w=[0.702, 0.298]，expert 3 输出 [A]，expert 2 输出 [B]。combined[0] = 0.702*A + 0.298*B。"

**3:30 - 4:00 | 为什么顺序重要**
"如果不使用 order_map 而假设专家输出按原始 token 顺序排列，会出错——expert 3 没有 token 3，其 output[3] 实际上是 token 4 的结果。错误的对应关系会导致静默错误。"

**4:00 - 4:30 | 代价分析**
"MoE routing 本身是 All-to-All 通信：每个 GPU 向所有其他 GPU 发送数据。通信量 = top_k * token_per_gpu * hidden_dim。当 top_k 较大或 expert 数很多时，通信可能成为瓶颈。"

**4:30 - 5:00 | 项目差异**
"本项目是单机模拟，expert 就是 Python dict。真实系统中 expert 分散在 GPU 上，dispatch 使用 NCCL all-to-all，结合 tensor parallelism 增加复杂度。DeepSpeed MoE 还有 capacity、token dropping、auxiliary loss 等工程细节。"

### 脚本 4：RDMA vs TCP（3 分钟）

**0:00 - 0:30 | 问题引出**
"分布式训练中 GPU 之间需要频繁传输大规模梯度数据。用普通的 TCP/IP 协议栈能行吗？答案是——行是行，但效率差很远。核心原因是 TCP 的路径太长了。"

**0:30 - 1:15 | TCP 的瓶颈**

"白板上画一条 TCP 路径：GPU -> PCIe -> CPU 内存 -> Socket Buffer（系统调用到内核态）-> NIC 驱动 -> NIC 硬件 -> 网络。"

"注意这里的 3 个问题：
1. 4 次内存拷贝（GPU->CPU 内存->Socket Buffer->NIC 的 DMA->对端反转）
2. 两次系统调用（send/recv 触发用户态/内核态切换）
3. 每个数据包都触发 CPU 中断

结果：30-70% 的 CPU 被网络栈消耗，100Gbps 网卡只能用到 60-80 Gbps。"

**1:15 - 2:15 | RDMA 的方案**

"RDMA 把 CPU 彻底踢出数据路径。白板画 RDMA 路径：GPU（注册显存）-> HCA（网卡直接 DMA 读显存）-> 网络 -> HCA -> GPU。"

"关键概念：
1. Memory Registration：GPU 显存预先注册到 HCA，HCA 有硬件访问权限
2. Kernel Bypass：应用通过 verbs API 直接和 HCA 通信，不经过内核
3. Zero-Copy：GPU 显存到网络之间没有中间拷贝

结果：CPU 占用 0-5%，100Gbps 利用率 95%+，延迟从 10-50μs 降到 1-5μs。"

**2:15 - 2:45 | GPU Direct RDMA**

"更进一步的是 GPU Direct RDMA（GDR）。没有 GDR：GPU->CPU->NIC。有 GDR：GPU->GPU（HCA 直接通过 PCIe 读 GPU 显存，网络传输到远端 HCA，HCA 直接写入远端 GPU 显存）。减少了 PCIe 往返。"

**2:45 - 3:00 | 在项目中的位置**

"本项目不涉及真实 RDMA——教学焦点在通信模式而非硬件。但 `docs/rdma_vs_tcp.md` 有详细文档，包括 InfiniBand vs RoCE vs iWARP 的区别对比表。理解 RDMA 的原理对于 AI Infra 面试很重要，因为它解释了为什么现代框架能实现这么高的通信效率。"

---

## 四、面试官追问（30 题）

### 基础理解题

1. **Q**: AllReduce 的通信量为什么是 2N 而不是 N？
   **A**: 两阶段各需 W-1 步发送 N/W 元素。总计 = 2(W-1) * N/W ≈ 2N。

2. **Q**: Ring 和 Tree AllReduce 各适合什么场景？
   **A**: Ring 带宽最优适合大数据；Tree 延迟 O(log W) 适合小消息。NCCL 自动选择。

3. **Q**: ReduceScatter 后每个 rank 的 chunk 直接拼接是否就是完整归约结果？
   **A**: 是的。因为每个 chunk 都是对应位置在所有 rank 上的归约和。

4. **Q**: AllGather 中每步发送的 chunk 索引为什么在变化？
   **A**: 因为每步需要把"已经收到的最近 chunk"（最早到达的）转发出去，使所有 chunk 能最快传播到全环。

5. **Q**: MoE 中 top-k 的 softmax 是对 top-k scores 做还是对所有 scores 做？
   **A**: 对 top-k scores 做，使被选中的 expert 权重之和为 1。

6. **Q**: MoE 比密集模型好在哪？
   **A**: 参数总量大（容量大）但推理计算量固定（效率高）。

7. **Q**: Parameter Server 的通信量是 O(N*W)，为什么 Ring 可以到 O(2N)？
   **A**: PS 有中心节点瓶颈，Ring 去中心化。理解"把数据拆散在环上流动"的拓扑设计。

### 项目实现题

8. **Q**: 为什么 scatter-reduce 后 rank 0 持有的是 chunk 1 而不是 chunk 0 的归约结果？
   **A**: 因为归约最后一步 rank 0 接收并累加了 rank 3 的 chunk 1，所以 chunk 1 的累加数最多。rank 0 的最后一次 recv 来自 rank 3 的 chunk 1。

9. **Q**: 代码中的 reorder 具体做了什么？
   **A**: `allgather_chunks = [owned_chunks[(r - 1) % W] for r in range(W)]`——把 rank 0 归约的 chunk 1 映射到最终位置 1，rank 3 归约的 chunk 0 映射到最终位置 0。

10. **Q**: 为什么 reduce_scatter.py 单独提取 chunk 时需要重新排列？
    **A**: 因为 rank r 的归约 chunk 在 (r+1)%W 而不是 r，需要显式映射：`result[fully_reduced_idx] = chunks[r][fully_reduced_idx].copy()`。

11. **Q**: 测试中 test_non_uniform_values 为什么用随机值？
    **A**: 验证算法不依赖输入值的规律性。常量值测试可能隐藏索引错位 bug。

12. **Q**: 为什么 MoE 的 order_map 是 Python dict of lists 而不是数组？
    **A**: 不同 expert 收到的 token 数不同，不适合用等长数组。稀疏表示更自然。

13. **Q**: Combine 中的 expert_lookup 反向查找表是怎么构建的？
    **A**: `for local_pos, orig_t in enumerate(order_map[e]): lookup[orig_t] = local_pos`。这样已知 original token t 可以 O(1) 找到在 expert e 输出列表中的位置。

### 系统设计题

14. **Q**: 如果 tensor 不能被 W 整除怎么办？
    **A**: Padding 到对齐。NCCL 有内部的 buffer alignment 逻辑。

15. **Q**: 某 rank 故障，Ring AllReduce 还能继续吗？
    **A**: 环断裂。需要重建拓扑（跳过故障节点）。NCCL 2.8+ 支持 NVLink 域内容错。

16. **Q**: 大规模下（万卡），Ring AllReduce 还适用吗？
    **A**: 2W-2 步延迟成为瓶颈。万卡时使用 hierarchical allreduce：节点内 NVLink（ring） + 跨节点 RDMA（tree）。

17. **Q**: MoE 中 expert 负载不均衡如何处理？
    **A**: Auxiliary loss（router 上的负载均衡损失）、capacity factor（容量上限 + token dropping）、expert 并行中的动态 rebalancing。

18. **Q**: AllReduce 能否只用 W-1 步（而不是 2W-2 步）？
    **A**: 不能同时达到 reduce + gather。如果不需要 gather（只归约不分发），scatter-reduce 就够了。

19. **Q**: 相比 PS，Ring 的缺点是什么？
    **A**: 延迟随 W 增长（2W-2 步），小集群下 PS 实现更简单，且 PS 支持异步训练（Ring 本质同步）。

### 性能分析题

20. **Q**: 为什么 Python 模拟中 Ring 比 Naive 慢？
    **A**: 模拟没有真实通信延迟，计算量决定了时间。Ring 做了更多切片操作。

21. **Q**: 真实系统中 Ring AllReduce 为什么快？
    **A**: RDMA zero-copy + 通信计算 overlap + CUDA kernel launch 流水线。Python 无法模拟这些。

22. **Q**: AllReduce 的带宽利用率能达到多少？
    **A**: NCCL 在 NVLink 下可 >95%，跨节点 RDMA 下 >90%。

23. **Q**: 通信和计算 overlap 是什么意思？
    **A**: 在反向传播计算某层梯度时，同时传输已算好的另一层梯度。需要 gradient bucketing + 异步 NCCL。

24. **Q**: 小数据量时 AllReduce 该用什么算法？
    **A**: Tree AllReduce（或 direct broadcast + local reduce），减少步数 O(log W) 优于 Ring 的 O(W)。

### 与真实系统差异题

25. **Q**: 本项目 Ring 和 NCCL Ring 的最大差异？
    **A**: 本系统同步模拟 + numpy；NCCL 异步 CUDA kernel + GPU 间 NVLink/RDMA 直连 + 多流重叠。

26. **Q**: DeepSpeed MoE 和本项目 MoE 的差异？
    **A**: DeepSpeed 有 expert capacity、token dropping、auxiliary loss、PRNG 状态管理、residual connection 处理。本项目只有路由逻辑。

27. **Q**: 本项目的 SimRank 和真实 GPU 的差异？
    **A**: SimRank 的 tensor 是 numpy array；真实 GPU 有独立显存、SM 计算单元、高速互联（NVLink）。

28. **Q**: 真实系统中如何处理 MoE 的 All-to-All 通信？
    **A**: 使用 NCCL 的 alltoall collective，通过 RDMA 传输 token hidden states。本项目用 Python list append + stack 模拟。

29. **Q**: Megatron 中 Tensor Parallelism 怎么用 AllReduce？
    **A**: MLP 的 ffn 用 reduce_scatter + allgather 实现。这与本项目的 reduce_scatter + allgather 模块对应。

30. **Q**: 本项目能否扩展成真实训练系统？
    **A**: 理论上可以但实践不建议：需加 torch、NCCL 绑定、分布式 sampler、optimizer、checkpoint。更适合作为独立的教学项目。

---

## 五、简历 Bullet

### 选项 A（偏技术深度）

> Implemented a distributed communication primitives lab (~1500 lines Python + numpy) demonstrating Ring AllReduce, ReduceScatter, AllGather, MoE Dispatch, and MoE Combine via local simulation. Validated correctness across 23 pytest tests covering 2/4/8-rank configurations and non-uniform value distributions. The project decomposes AllReduce into reduce-scatter + all-gather phases with per-step data-flow logging.

### 选项 B（偏项目完整度）

> Built an interview-oriented distributed systems lab with 5 standalone modules, 4 interactive demos, and comprehensive documentation including Mermaid diagrams and interview Q&A. The implementation covers communication topology design (logical ring for collectives, all-to-all for MoE routing), weighted combine with order-map reconstruction, and comparative analysis of RDMA vs TCP in training scenarios.

### 选项 C（偏知识广度）

> Developed a teaching framework that visualizes the data flow of distributed training primitives: ring-based all-reduce (O(2N) bandwidth independent of world size), scatter-reduce for gradient partitioning (ZeRO-compatible), all-gather for tensor parallel collection, and MoE top-k routing with dispatch/combine lifecycle (order-map mapping, weighted gradient merging). Includes pytest-validated correctness checks at each phase.

### 每条 bullet 的核心理念

- **不说 production-ready**——明确是 educational lab
- **强调通信原语**——AllReduce / ReduceScatter / AllGather / MoE Dispatch / Combine
- **量化**——1500 行、23 tests、2/4/8 rank
- **不提 NCCL**——没有实现 NCCL，只是教学模拟
- **体现面试价值**——"proves understanding of distributed communication primitives"
