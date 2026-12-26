# GeoCoCo: Performant Synchronization in Geo-Distributed Databases

[![Conference](https://img.shields.io/badge/ACM_SIGMOD-2026-blue.svg)](https://doi.org/10.1145/3786677)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](./LICENSE)

Standalone open-source reference implementation and reproducible benchmark testbed for **GeoCoCo** from our **ACM SIGMOD 2026** paper:

> **Performant Synchronization in Geo-Distributed Databases**  
> Duling Xu, Tong Li\*, Zegang Sun, Zheng Chen, Weixing Zhou, Yanfeng Zhang, Wei Lu, and Xiaoyong Du  
> *Proceedings of the ACM on Management of Data (PACMMOD / SIGMOD), Vol. 4, No. 1, Article 63, February 2026.*  
> DOI: [10.1145/3786677](https://doi.org/10.1145/3786677)

---

## 1. Overview / 项目简介

**GeoCoCo** is a general-purpose, consistency-guaranteed collective synchronization framework for geo-distributed databases operating over Wide Area Networks (WANs). Rather than treating cross-region synchronization as flat $O(N^2)$ point-to-point messaging, GeoCoCo exploits three empirical WAN phenomena—**(1) Geographical clustering hubs**, **(2) Redundant/conflicting "white data" updates**, and **(3) Triangle Inequality Violations (TIVs)**—via three modular components:

```text
+-----------------------------------------------------------------------------+
|            Distributed Database Instances (Multi-Master OCC / Raft)         |
+--------------------------------------+--------------------------------------+
                                       | Collective Intent API
                         all_to_all / broadcast / gather / all_gather / all_reduce
+--------------------------------------v--------------------------------------+
|                                   GeoCoCo                                   |
|  +-----------------------+  +--------------------+  +--------------------+  |
|  |   Planner (§4.2, §5)  |  |    Filter (§4.3)   |  | Communicator (§4.4)|  |
|  | - RTT Monitor/Damping |  | - O(1) White-Data  |  | - 3-Stage Hierarchy|  |
|  | - Vivaldi NCS         |->|   Screening        |->| - Plan Snapshots   |  |
|  | - k*=(N^2/2)^(1/3)    |  | - OCC Conflict Cut |  | - Epoch Delta-CRDT |  |
|  | - MILP (HiGHS/Gurobi) |  | - LWW Coalescing   |  | - Direct Failover  |  |
|  | - K-Center & TIV Path |  | - Fast Bypass      |  | - Composable Zlib  |  |
|  +-----------------------+  +--------------------+  +--------------------+  |
+--------------------------------------+--------------------------------------+
                                       | Async TCP + User-Space TIV Relays
+--------------------------------------v--------------------------------------+
|          Wide Area Network (Empirical CSV Traces / tc-netem / Cloud)        |
+-----------------------------------------------------------------------------+
```

- **开箱即用说明**：为了让外部研究者和开发者**无需配置商业 Gurobi 许可证、无需 root 权限、也无需编译庞大的外部数据库**即可在 1 分钟内跑通全部核心算法与实验，本仓库：
  1. 默认集成开源高性能 **SciPy HiGHS** 整数规划求解器（若环境安装了 `gurobipy` 则自动切换至 Gurobi）；
  2. 内置**未经任何人工修改的真实公开实测云区域时延数据集**（如 AWS CloudPing 全球 35 区域实测 RTT 表），并提供开放的 `--latency-file` 接口供用户上传自己的实测时延文件；
  3. 自带轻量可独立运行的 **多主事务引擎（GeoGauss 风格 OCC + Epoch Delta-CRDT）** 与 **Raft 复制拦截引擎（CockroachDB 风格 `RaftTransport`）**，同时在 [`include/geococo.h`](./include/geococo.h) 与 [`adapters/`](./adapters) 中提供接入外部 C++/Go 数据库系统的头文件与桥接服务。

---

## 2. Repository Structure / 代码目录结构

```text
GeoCoCo/
├── geococo/                       # Core Python package
│   ├── config.py                  # Explicit configuration (Planner, Monitor, Filter, Transport, Evaluation)
│   ├── topology/                  # Empirical CSV loader, PCHIP dynamic WAN trace generator & Vivaldi NCS
│   ├── monitor/                   # Real-time RTT monitor & sliding-window Re-group Damping (>20% threshold)
│   ├── planner/                   # k* cost model, TIV 2-hop analyzer, MILP (HiGHS/Gurobi), K-Center & baselines
│   ├── crdt/                      # Epoch-aware Delta-CRDT state store & ACI merge operator (⊕)
│   ├── filter/                    # Task-Preserved White-Data Filter (OCC conflict, redundant & null pruning)
│   ├── transport/                 # Async TCP overlay, user-space TIV relays, NIC pacing & zlib codec
│   ├── communicator/              # Hierarchical AllToAll/Broadcast/Gather/AllGather/AllReduce & Failover
│   ├── db/                        # Built-in Multi-Master (OCC+CRDT) & RaftTransport database engines
│   ├── workloads/                 # TPC-C (Workloads A-D) & YCSB (Workloads A-D, Zipfian θ, conflict control)
│   ├── c_bridge.py                # Localhost IPC sidecar daemon for C++ / Go database integration
│   └── cli.py                     # Unified CLI entry point (`geococo`)
├── datasets/                      # Empirical WAN RTT datasets & custom CSV format guide
│   ├── aws_cloudping_empirical.csv# Unmodified 35x35 AWS global region median RTTs (CloudPing)
│   ├── aws_10_regions_fig2.csv    # Exact 10-region AWS matrix from Paper Figure 2
│   ├── alibaba_5_nodes.csv        # 5-node Kalgan/Hohhot/HongKong deployment topology (§6.1, §6.3)
│   └── README.md                  # Format specification for uploading custom latency files
├── experiments/                   # Paper reproduction experiment scripts (Exp 1 - Exp 4)
├── include/geococo.h              # Public C/C++ collective communication header
├── adapters/                      # Integration examples for GeoGauss (C++) & CockroachDB (Go)
├── scripts/                       # One-click environment setup, experiment runner & optional tc-netem helper
└── tests/                         # Pytest unit, regression & e2e correctness suite (25 test cases)
```

---

## 3. Quick Start / 快速开始

### Step 1: Setup Environment (Linux / macOS, Python >= 3.9, No Root Needed)

```bash
cd GeoCoCo
bash scripts/setup_env.sh
source .venv/bin/activate
```

*(Optional)* To enable the commercial Gurobi solver backend if you hold a Gurobi license:
```bash
pip install -e ".[gurobi]"
```

### Step 2: Run Quick Interactive Demo / 运行对比演示

```bash
geococo demo --nodes 8
```

### Step 3: Reproduce All Core Experiments / 一键复现四大核心实验

```bash
bash scripts/run_core_experiments.sh
```

| CLI Command | Paper Reference | Generated Outputs (`results/`) |
| :--- | :--- | :--- |
| `geococo benchmark exp1` | **§6.2 (Fig. 9 & Fig. 10)**: Single-round Makespan CDF (`Origin` vs. `GeoCoCo` vs. `Lower Bound`) & 7-node 400-round communication frequency heatmap | `exp1_makespan_cdf.png`, `exp1_comm_heatmap.png`, `exp1_summary.json` |
| `geococo benchmark exp2` | **§6.4 & §6.6 (Fig. 12, 13, 19)**: 12/15-node grouping strategies (`NoGrouping`, `Random`, `KMeans-2/3`, `Agglomerative`, `GeoCoCo-NoTIV`, `GeoCoCo`), $k^*$ verification, 5–50 node scalability & 256-node Vivaldi NCS | `exp2_grouping_tradeoff.png`, `exp2_optimal_k.png`, `exp2_summary.json` |
| `geococo benchmark exp3` | **§6.4 (Fig. 14 & Table 1)**: YCSB White-Data filtering across `0%–40%` conflict ratios (with strict replica-state lossless verification) | `exp3_whitedata_bandwidth.png`, `exp3_summary.csv` |
| `geococo benchmark exp4` | **§6.3 (Fig. 11)**: End-to-end throughput & p99 latency on Multi-Master **TPC-C (A–D)** and Raft **YCSB (A–D)** | `exp4_e2e_throughput.png`, `exp4_summary.csv` |

### Step 4: Run Automated Test Suite / 运行单元测试

```bash
pytest -v
```

---

## 4. Custom Latency Datasets & Configurable Parameters / 自定义时延表与参数配置

### 4.1 Using Your Own WAN Latency File (`--latency-file`)

Users can evaluate GeoCoCo on their own measured inter-datacenter RTT traces without modifying any code:

```bash
geococo demo --latency-file /path/to/my_cluster_rtt.csv
geococo benchmark all --latency-file /path/to/my_cluster_rtt.csv
```

Supported file formats (see [`datasets/README.md`](./datasets/README.md) for examples):
1. **Labeled Square Matrix CSV** (header row + region names in column 0, values in `ms`)
2. **Pure Numeric Square Matrix CSV** ($N \times N$ matrix in `ms`)
3. **Directed Edge-List CSV** (`src,dst,latency_ms`)
4. **JSON** (`{"regions": [...], "latency_ms": [[...]]}`)

### 4.2 Key Evaluation & Network Configuration Options (`EvaluationConfig`)

All bandwidth, serialization, and timing parameters are explicitly configurable via CLI flags or [`geococo/config.py`](./geococo/config.py):

| CLI Flag / Config Field | Default | Description |
| :--- | :---: | :--- |
| `--timing-mode` (`timing_mode`) | `analytic_wan` | `analytic_wan`: fast deterministic WAN propagation + link serialization accounting for quick single-machine runs;<br>`wall_clock`: pure `time.perf_counter()` stopwatch measurement with live socket pacing (`emulate_wan_delay=True`). |
| `--intra-bw-ratio` (`intra_to_wan_serialization_ratio`) | `0.25` | Ratio $B_{\text{WAN}} / B_{\text{intra-group}}$ scaling intra-group serialization cost relative to cross-region WAN links (`0.25` = 4× higher regional bandwidth; set `1.0` for uniform bandwidth or `0.05` for 20× LAN/WAN gap). |
| `--wan-bw-mbps` (`wan_bandwidth_mbps`) | `40.0` | Inter-region WAN bottleneck link capacity in Mbps. |
| `--local-exec-ms` (`local_tx_exec_overhead_ms`) | `0.0` | Optional per-epoch local SQL/index/WAL engine execution overhead in `ms` (`0.0` for pure in-memory KV; e.g., `60.0` models heavy SQL engines where WAN accounts for ~60% of latency). |

Example sensitivity runs:
```bash
# Pure wall-clock stopwatch mode under 1 Mbps WAN bandwidth constraint:
geococo demo --nodes 8 --timing-mode wall_clock --wan-bw-mbps 1.0

# Sensitivity test with uniform bandwidth ratio (1.0) or heavy local SQL engine overhead (60 ms):
geococo benchmark exp4 --intra-bw-ratio 1.0
geococo benchmark exp4 --intra-bw-ratio 0.25 --local-exec-ms 60
```

---

## 5. Python API & External C++/Go Integration / 编程接口与外部数据库接入

### Python Collective Communication API

```python
import asyncio
from geococo import (
    GeoCoCoConfig, GeoCoCoCommunicator, EpochDeltaBatch, UpdateOp, build_geo_cluster_topology
)

async def example():
    # Load default 35-region empirical AWS dataset or pass latency_file="my_rtt.csv"
    topo = build_geo_cluster_topology(num_nodes=7, preset="aws_wan")
    comm = GeoCoCoCommunicator(GeoCoCoConfig(num_nodes=7), topo.base_latency_ms)
    await comm.start()
    try:
        batches = {
            nid: EpochDeltaBatch(
                epoch_id=1,
                source_node=nid,
                updates=[UpdateOp(f"tx-{nid}", nid, 1, "account:42", "ADD", 10.0, (1, 1, nid))],
            )
            for nid in range(7)
        }
        # Replaces N*(N-1) point-to-point sends with latency-aware hierarchical sync + filtering
        delivered, stats = await comm.all_to_all(epoch_id=1, local_batches=batches)
        print("Converged value on replica 0:", comm.stores[0].read("account:42")[0])
        print("Active group aggregators:", comm.active_plan.group_aggregators)
    finally:
        await comm.stop()

asyncio.run(example())
```

### External C++ (`GeoGauss`) & Go (`CockroachDB`) Sidecar Integration

Start the local GeoCoCo IPC bridge daemon (`geococo bridge --num-nodes 5 --port 19900`) and integrate via [`include/geococo.h`](./include/geococo.h) and [`adapters/`](./adapters/README.md):
- **GeoGauss (C++)**: [`adapters/geogauss_zmq_adapter.hpp`](./adapters/geogauss_zmq_adapter.hpp) replaces flat `zmq_send` / `zmq_recv` loops with `geococo::GeoGaussAdapter::AllToAll(...)`.
- **CockroachDB (Go)**: [`adapters/crdb_raft_hook_example.go`](./adapters/crdb_raft_hook_example.go) intercepts `RaftTransport` messages (`MsgApp`, `MsgHeartbeat`, `MsgSnap`) using snapshot-isolated group & TIV relay plans with automatic direct-link fallback.
- **Multi-VM Kernel WAN Emulation**: [`scripts/tc_netem_helper.sh`](./scripts/tc_netem_helper.sh) configures Linux `tc netem` delay, jitter, loss, and rate limits on dedicated testbed NICs.

---

## 6. Citation / 引用格式

If you use GeoCoCo in your research, please cite our SIGMOD 2026 paper:

```bibtex
@article{xu2026geococo,
  author    = {Xu, Duling and Li, Tong and Sun, Zegang and Chen, Zheng and Zhou, Weixing and Zhang, Yanfeng and Lu, Wei and Du, Xiaoyong},
  title     = {Performant Synchronization in Geo-Distributed Databases},
  journal   = {Proceedings of the ACM on Management of Data},
  volume    = {4},
  number    = {1},
  articleno = {63},
  numpages  = {28},
  year      = {2026},
  doi       = {10.1145/3786677}
}
```

## 7. License

This project is licensed under the [Apache License 2.0](./LICENSE).
