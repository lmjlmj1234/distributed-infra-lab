# RDMA vs TCP: 分布式训练的通信基础

## 问题背景

在分布式训练中，GPU 之间需要高效传输数据。传统 TCP/IP 协议栈在 AI 场景下存在性能瓶颈。

## 为什么 TCP 不够用？

```mermaid
flowchart LR
    subgraph TCP_Stack ["TCP 数据路径"]
        App1[应用\nsend()]
        --> SocketBuf[Socket Buffer]
        --> KernelTCP[Kernel TCP 协议栈]
        --> NICDrv[NIC 驱动]
        --> NIC[HW NIC]
        --> Wire[网络]
        --> NICr[HW NIC]
        --> NICDrvr[NIC 驱动]
        --> KernelTCPr[Kernel TCP 协议栈]
        --> SocketBufr[Socket Buffer]
        --> App2[应用\nrecv()]
    end

    subgraph RDMA_Stack ["RDMA 数据路径"]
        AppRDMA1[应用\nRDMA write]
        --> HBAReg[HCA 注册内存]
        --> HCA[HCA 硬件\n（免 CPU 拷贝）]
        --> WireRDMA[网络]
        --> HCAr[HCA 硬件]
        --> HBARegr[HCA 注册内存]
        --> AppRDMA2[应用\n数据已就绪]
    end
```

### TCP 的关键瓶颈

| 因素 | 说明 |
|------|------|
| **多次内存拷贝** | 应用缓冲区 → Socket 缓冲区 → DMA → 网络 → 反向 |
| **内核上下文切换** | `send()` / `recv()` 系统调用触发用户态↔内核态切换 |
| **CPU 中断开销** | 每个数据包触发中断，高吞吐时 CPU 被网络栈耗尽 |
| **延迟高** | 1μs 级别（RDMA 可达 < 1μs，低至亚微秒） |

### TCP vs RDMA 量化对比

| 指标 | TCP (100Gbps) | RDMA (100Gbps) |
|------|--------------|----------------|
| 单侧延迟 | 10-50 μs | 1-5 μs |
| CPU 占用 | 30-70% | 0-5% |
| 带宽利用率 | 60-80% | 95%+ |
| 内存拷贝次数 | 2-4 次 | 0（zero-copy） |

## RDMA 的工作原理

### 关键概念

1. **Memory Registration（内存注册）**：应用预注册一段内存，HCA（Host Channel Adapter）获得直接访问权限
2. **Zero-Copy**：数据从 GPU 显存 → HCA → 网络，全程不经过 CPU/系统内存
3. **Kernel Bypass**：应用直接通过 verbs API 与 HCA 通信，无需系统调用
4. **RNIC Offload**：网络传输层（重传、流控、乱序重组）全部由硬件完成

### RDMA 操作模式

```mermaid
flowchart TD
    subgraph RC["RC (Reliable Connection)\n最常用，类似 TCP"]
        direction LR
        RC1[RDMA Send/Recv] --> RC2[一对一的可靠传输]
        RC3[RDMA Read/Write] --> RC4[远端直接内存访问]
    end
    
    subgraph UD["UD (Unreliable Datagram)\n类似 UDP"]
        UD1[RDMA Send] --> UD2[多播、低延迟]
    end
    
    subgraph SRQ["SRQ (Shared Receive Queue)\n资源优化"]
        SRQ1[共用接收缓冲区] --> SRQ2[减少内存注册开销]
    end
```

### NVLink vs RDMA

现代训练中两种互联方式并存：

```mermaid
flowchart LR
    subgraph Node1["Node 1 (8× GPU)"]
        GPU0[GPU 0] <==NVLink==> GPU1[GPU 1]
        GPU0 <==NVLink==> GPU2[GPU 2]
        GPU0 <==NVLink==> GPU3[GPU 3]
        GPU2 <==NVLink==> GPU3[GPU 3]
        GPU1 <==NVLink==> GPU3[GPU 3]
    end
    
    subgraph Node2["Node 2 (8× GPU)"]
        GPU4[GPU 4] <==NVLink==> GPU5[GPU 5]
    end
    
    GPU0 == RDMA (InfiniBand / RoCE) ==> GPU4
    GPU1 == RDMA (InfiniBand / RoCE) ==> GPU5
```

| 特性 | NVLink | RDMA (IB) |
|------|--------|-----------|
| 带宽 | 900 GB/s (NVLink 4.0) | 400 Gbps = 50 GB/s (NDR) |
| 延迟 | ~0.5 μs | ~1-3 μs |
| 范围 | 单机内 | 跨节点 |
| 协议 | NVIDIA 私有 | 开放标准 |

## NCCL 的通信优化

*NVIDIA Collective Communication Library* (NCCL) 根据通信模式自动选择最优算法：

- **Ring AllReduce**：带宽最优，适用于大批量数据传输
- **Tree AllReduce**：延迟最优，适用于小批量
- **NVLink Ring**：利用 NVLink 高带宽
- **PCIe 直连**：同节点不同 PCIe 域

## 面试官可能追问的问题

### 1. RDMA 的三种实现：InfiniBand、RoCE、iWARP 的区别？

| | InfiniBand | RoCE | iWARP |
|--|-----------|------|-------|
| 标准 | IBTA | InfiniBand over Ethernet | IETF |
| 硬件 | 专用 HCA+交换机 | 支持 RoCE 的网卡 | 普通网卡+软件卸载 |
| 无损保证 | 原生 | 需要 PFC 流控 | 依赖 TCP |
| 性能 | 最好 | 接近 IB | 较差 |
| 成本 | 高 | 中等 | 低 |

### 2. 为什么 GPU Direct RDMA (GDR) 重要？

GDR 允许数据**直接从 GPU 显存通过 RDMA 传输到远端 GPU**，避免 GPU→CPU→NIC 的路径。没有 GDR 时：

```
GPU Mem → CPU Mem (PCIe DMA) → NIC Mem → 网络
```

有 GDR 时：

```
GPU Mem → GPU Mem of peer (跨 PCIe + RDMA)
```

减少了一次 PCIe 往返和一次 CPU 内存拷贝。

### 3. RDMA 在 AI 场景中实际能提升多少？

- 训练吞吐提升：20-50%（相比 TCP）
- 扩展到千卡时，差可达 2-3 倍
- 主要收益来自于 CPU 占用降低，允许计算和通信高度重叠

### 4. 本项目和真实 RDMA 的差异？

本项目是纯模拟，没有：
- 真实网卡 / HCA 硬件
- 内存注册 / 零拷贝
- 内核旁路
- 拥塞控制
- 实际延迟和带宽模拟

目的是帮助理解通信模式本身，而非模拟硬件细节。
