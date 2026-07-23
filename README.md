# Distributed Infra Lab

分布式通信原语的结构化实现：Ring AllReduce、Reduce-Scatter、All-Gather、MoE Dispatch/Combine。

## 项目目标

Ring AllReduce、MoE Dispatch/Combine 等分布式原语在 AI Infra 中频繁出现。传统资料要么过于理论化，要么封装在 NCCL / DeepSpeed / Megatron 等框架中，核心数据流难以直接观察。

本项目用约 1500 行 Python + numpy 代码清晰地实现这些原语的核心数据流，并提供详细的每步日志和正确性验证。

## 实现内容

| 原语 | 说明 |
|------|------|
| **Ring AllReduce** | 模拟 W 个 rank 的环状梯度同步，包含 scatter-reduce + all-gather 两阶段 |
| **ReduceScatter** | 单纯 scatter-reduce 阶段，展示如何将归约结果分散到各 rank |
| **AllGather** | 单纯 all-gather 阶段，展示如何从各 rank 收集分片 |
| **MoE Dispatch** | 根据 router top-k 决策，将 token 分发到对应 expert |
| **MoE Combine** | 根据 order_map 和 router weight，将 expert 输出加权合并回原始顺序 |

每个模块包括：
- **可运行 demo**：打印每一轮每个 rank 的发送、接收、reduce 详情
- **pytest 单元测试**：验证正确性

## 未实现的部分

- ❌ 真实 GPU / NCCL / MPI / torch.distributed
- ❌ 训练框架（forward/backward/optimizer）
- ❌ 分布式训练流水线
- ❌ RDMA / 真实网络模拟
- ❌ 性能优化（仅做正确性演示）
- ❌ 大规模扩展（超过 8 rank）

## 项目结构

```
distributed-infra-lab/
├── distributed_infra_lab/       # 核心库
│   ├── common/                  # 基础工具
│   │   ├── tensor.py            # tensor 分片、合并
│   │   ├── rank.py              # SimRank: 模拟 GPU rank
│   │   └── utils.py             # 数据生成、计时器
│   ├── collectives/             # 通信原语
│   │   ├── ring_allreduce.py    # Ring AllReduce 实现
│   │   ├── reduce_scatter.py    # Reduce-Scatter
│   │   └── allgather.py         # All-Gather
│   ├── moe/                     # MoE 路由
│   │   ├── router.py            # Top-k 路由
│   │   ├── dispatch.py          # Token → Expert 分发
│   │   └── combine.py           # Expert → Token 合并
│   └── benchmarks/              # 性能基准
│       └── benchmark_collectives.py
├── examples/                    # 可运行 demo
│   ├── demo_ring_allreduce.py
│   ├── demo_reduce_scatter.py
│   ├── demo_allgather.py
│   └── demo_moe_dispatch_combine.py
├── tests/                       # pytest 测试
│   ├── test_ring_allreduce.py
│   ├── test_reduce_scatter.py
│   ├── test_allgather.py
│   └── test_moe_dispatch_combine.py
└── docs/                        # 文档
    ├── ring_allreduce_explained.md
    ├── reduce_scatter_allgather.md
    ├── moe_dispatch_combine.md
    └── rdma_vs_tcp.md
```

## 快速开始

### 安装依赖

```bash
pip install numpy pytest
```

### 运行 demo

```bash
python examples/demo_ring_allreduce.py
python examples/demo_reduce_scatter.py
python examples/demo_allgather.py
python examples/demo_moe_dispatch_combine.py
```

### 运行测试

```bash
pytest -q
```

## 核心依赖

- **Python ≥ 3.10**
- **numpy**：所有 tensor 操作基于 numpy

**不依赖** torch、NCCL、MPI、torch.distributed。

## 设计原则

1. **数据流可见**：代码优先保证每步操作的清晰可追溯，每步打印关键中间状态。
2. **模拟非仿真**：用 numpy 数组模拟 GPU tensor，用 Python 列表模拟环拓扑。
3. **关注数据流**：核心目标是展示数据如何在节点间流动、如何被处理。
4. **文档配套**：每个模块的文档包含 Mermaid 图和技术说明。

## License

MIT
