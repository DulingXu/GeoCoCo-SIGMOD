"""Configuration models for GeoCoCo."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional


SolverBackend = Literal["auto", "highs", "gurobi", "kcenter"]
GroupingStrategyName = Literal[
    "geococo",
    "geococo_notiv",
    "kcenter",
    "kmeans_2",
    "kmeans_3",
    "agglomerative",
    "random",
    "none",
]
TimingMode = Literal["analytic_wan", "wall_clock"]


@dataclass(frozen=True)
class PlannerConfig:
    """Configuration for the Latency-Aware Grouping Strategy Orchestrator (§4.2, §5)."""

    strategy: GroupingStrategyName = "geococo"
    solver_backend: SolverBackend = "auto"
    fixed_k: Optional[int] = None
    k_search_tolerance: int = 0
    enable_tiv: bool = True
    tiv_min_gain_ms: float = 2.0
    milp_time_limit_sec: float = 0.45
    milp_mip_gap: float = 0.02
    kcenter_threshold_nodes: int = 32


@dataclass(frozen=True)
class MonitorConfig:
    """Configuration for Real-Time Delay Monitoring and Re-group Damping (§4.2, §5)."""

    probe_interval_ms: float = 100.0
    sliding_window_size: int = 5
    regroup_deviation_threshold: float = 0.20
    sustained_breach_count: int = 3
    min_replan_rounds: int = 10
    enable_vivaldi_ncs: bool = False
    vivaldi_dims: int = 3
    vivaldi_calibration_ratio: float = 0.05


@dataclass(frozen=True)
class FilterConfig:
    """Configuration for Task-Preserved White-Data Filtering (§4.3)."""

    enabled: bool = True
    prune_null_updates: bool = True
    coalesce_redundant_writes: bool = True
    validate_occ_conflicts: bool = True
    fast_bypass_conflict_free: bool = True


@dataclass(frozen=True)
class TransportConfig:
    """Configuration for Overlay Network Transport and WAN Shaping (§4.4, §5, §6)."""

    host: str = "127.0.0.1"
    base_port: int = 19100
    emulate_wan_delay: bool = True
    delay_scale: float = 1.0
    bandwidth_mbps: Optional[float] = None
    intra_group_bw_multiplier: float = 20.0
    jitter_ms: float = 0.0
    packet_loss_rate: float = 0.0
    enable_zlib_compression: bool = False
    zlib_level: int = 6
    rpc_timeout_ms: float = 1500.0
    failover_to_direct: bool = True


@dataclass(frozen=True)
class EvaluationConfig:
    """Configurable parameters for WAN serialization & database throughput accounting.

    Options:
      - `timing_mode`:
          * `"analytic_wan"` (default): Runs real TCP framing, TIV forwarding, white-data
            filtering, and CRDT merging while accounting for WAN propagation + link serialization
            via explicit parameters so multi-epoch benchmarks finish quickly on one machine.
          * `"wall_clock"`: Pure stopwatch (`time.perf_counter()`) measurement with live socket
            delay injection (`emulate_wan_delay=True`) or real cross-region NICs—zero formulas.
      - `wan_bandwidth_mbps`: Bottleneck inter-region WAN link bandwidth in Mbps (default `40.0`).
      - `intra_to_wan_serialization_ratio`: Ratio `B_WAN / B_intra_group` scaling intra-group
        serialization cost relative to cross-region WAN links (default `0.25`, i.e., 4x higher
        intra-region bandwidth; can be set to `1.0` for uniform bandwidth, `0.05` for 20x LAN/WAN
        gap per §2.2, etc.).
      - `local_tx_exec_overhead_ms`: Optional per-epoch local SQL/index/WAL engine overhead in ms
        (default `0.0` for pure in-memory KV; e.g., `60.0` models full SQL engines where WAN is ~60%).
      - `multimaster_worker_concurrency`: Concurrent OLTP worker pipelines per node in
        `"analytic_wan"` mode (default `16.0`).
      - `raft_pipeline_concurrency`: Concurrent Raft range pipelines in `"analytic_wan"` mode
        (default `28.0`).
    """

    timing_mode: TimingMode = "analytic_wan"
    wan_bandwidth_mbps: float = 40.0
    intra_to_wan_serialization_ratio: float = 0.25
    local_tx_exec_overhead_ms: float = 0.0
    multimaster_worker_concurrency: float = 16.0
    raft_pipeline_concurrency: float = 28.0


@dataclass(frozen=True)
class GeoCoCoConfig:
    """Top-level configuration for a GeoCoCo cluster or node."""

    num_nodes: int = 5
    epoch_interval_ms: float = 10.0
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    transport: TransportConfig = field(default_factory=TransportConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
