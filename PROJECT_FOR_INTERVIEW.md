# Distributed Infra Lab — Interview Guide

面试官您好。这是一个**教学型**分布式通信原语项目，面试者可以用它展示对 AI Infra 基础概念的掌握程度。

## 面试关键问题速查

### 1. Ring AllReduce 解决什么问题？

> 解决分布式训练中梯度同步的效率问题。

**One-line answer**: 通过将 GPU 组织成逻辑环，使 AllReduce 的通信量从 `O(N * W)` 降至 `O(N)`，且与 GPU 数量 W 无关。

**追问点**：
- 为什么是 2N 而不是 N？答：需要 scatter-reduce + all-gather 两阶段。
- 相比 Tree AllReduce 的优劣？

### 2. ReduceScatter + AllGather 和 AllReduce 的关系？

> **AllReduce = ReduceScatter + AllGather**

- ReduceScatter：分布式归约结果分片到各节点
- AllGather：各节点分片全收集

两者可以独立使用：
- ReduceScatter 可用于 ZeRO optimizer 的梯度分片
- AllGather 可用于 Tensor Parallelism 的激活值收集

**追问点**：
- 为什么先 scatter-reduce 再 all-gather 比直接 all-reduce 好？
- AllGather 是否可以单独用来做 broadcast？

### 3. MoE Dispatch 为什么不是 broadcast？

因为每个 expert 需要**不同的 token 子集**。

- Broadcast：同数据发给所有人（一对多）
- Dispatch (All-to-All)：不同数据发给不同人（多对多）

体现在通信模式上：
- Broadcast：一棵树就可以
- Dispatch：需要 All-to-All 网络

**追问点**：
- order_map 的作用是什么？
- 如果 top_k > 1，token 副本如何处理？

### 4. MoE Combine 为什么需要 order_map？

Expert 接收 token 后，输入顺序不再是原始批次顺序。order_map 记录了每个 expert 输入 token 的**原始位置索引**，combine 时才能正确把 output 加回对应位置。

**追问点**：
- 如果有 top_k = 2 并且 weight = [0.6, 0.4]，combine 具体怎么算？
- 多个 expert 输出同一 token 位置时如何处理冲突？

### 5. 为什么 Parameter Server 容易成为瓶颈？

- PS 是星型拓扑，server 节点需要处理所有 worker 的梯度推送和参数拉取
- 总带宽 = `W * N`，每增加一个 worker，server 带宽需求线性增长
- Ring AllReduce 不需要中心节点，每个 rank 带宽需求固定

### 6. RDMA 比 TCP 好在哪里？

| 维度 | TCP | RDMA |
|------|-----|------|
| 数据路径 | 应用→内核→网卡→网络（3-4 次拷贝） | 应用→HCA→网络（0 拷贝） |
| CPU 参与 | 每包中断，高 CPU 占用 | Kernel bypass，几乎不占 CPU |
| 延迟 | 10-50 μs | 1-5 μs |
| 带宽利用率 | 60-80% | 95%+ |

**追问点**：
- GPU Direct RDMA (GDR) 是什么？为什么重要？
- InfiniBand vs RoCE vs iWARP 区别？

### 7. 本项目和真实 NCCL / DeepSpeed / Megatron 的差异

| 方面 | 本项目 | 真实框架 |
|------|--------|----------|
| GPU | 纯 numpy 模拟 | 真实 CUDA GPU |
| 通信 | 本地内存拷贝 | NCCL + RDMA |
| 多机 | 不支持 | 跨节点 InfiniBand |
| 性能 | Python 模拟，无优化 | C++/CUDA，极致优化 |
| 训练 | 无 | Pytorch 完整训练流程 |
| 模型并行 | 无 | Tensor/Pipeline 并行 |
| 混合精度 | 无 | FP16/BF16 自动混合精度 |

本项目的目的**不是**复现生产级框架，而是**教学演示**——让面试者用 2 小时就能理解核心数据流。

## 面试时建议考核方向

### Level 1: 概念理解
- [ ] 能否讲清楚 Ring AllReduce 的两阶段过程？
- [ ] 能否说出 ReduceScatter 和 AllGather 互为逆操作？

### Level 2: 细节理解
- [ ] 为什么 scatter-reduce 需要 W-1 步？最后一步做了什么？
- [ ] 在 All-Gather 中，为什么每步发送的 chunk 索引在变化？

### Level 3: 深入追问
- [ ] AllReduce 能否只用 W-1 步（而不是 2W-2 步）？
- [ ] 如果 tensor 长度不能被 W 整除怎么办？
- [ ] MoE 的负载均衡问题和 Dropping 策略？
- [ ] 本项目和 DeepSpeed MoE / Tutel 的实际差异？

## 参考

- 所有 demo 运行命令：`python examples/demo_*.py`
- 测试命令：`pytest -q`
- 文档位于 `docs/` 目录，每篇含 Mermaid 图和面试 Q&A
