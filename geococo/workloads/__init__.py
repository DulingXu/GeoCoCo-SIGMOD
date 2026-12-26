"""Benchmark workloads (YCSB & TPC-C) for GeoCoCo evaluation."""

from geococo.workloads.tpcc import (
    TPCC_WORKLOAD_MIXES,
    generate_initial_tpcc_dataset,
    generate_tpcc_epochs,
)
from geococo.workloads.ycsb import (
    YCSB_READ_RATIOS,
    ZipfKeySampler,
    generate_initial_ycsb_dataset,
    generate_ycsb_epochs,
)

__all__ = [
    "YCSB_READ_RATIOS",
    "ZipfKeySampler",
    "generate_initial_ycsb_dataset",
    "generate_ycsb_epochs",
    "TPCC_WORKLOAD_MIXES",
    "generate_initial_tpcc_dataset",
    "generate_tpcc_epochs",
]
