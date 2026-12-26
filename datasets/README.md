# GeoCoCo Empirical WAN Latency Datasets & Custom CSV Guide

This directory contains **unmodified empirical inter-region RTT datasets** (in milliseconds) used by GeoCoCo's topology loader, and documents how users can plug in their own measured WAN latency files.

## Bundled Empirical Datasets

1. **`aws_cloudping_empirical.csv`** (`35 x 35` global AWS EC2 regions):
   - Source: Public 1-year median (`p50`) inter-region HTTP ping measurements across all 35 commercial AWS regions from [CloudPing.co](https://www.cloudping.co/).
   - Natural Triangle Inequality Violation (TIV) ratio: **43.45%** of directed pairs (`37.39%` with `> 2 ms` shortcut gain), zero synthetic modification.
2. **`aws_10_regions_fig2.csv`** (`10 x 10` AWS regions):
   - Exact 10-region latency matrix reported in **Figure 2** of the SIGMOD 2026 paper (`SaoPaulo`, `California`, `Virginia`, `Bahrain`, `Stockholm`, `Frankfurt`, `Canada`, `Jakarta`, `HongKong`, `CapeTown`).
3. **`alibaba_5_nodes.csv`** (`5 x 5` production testbed):
   - 5-node cross-region deployment topology (`Kalgan x2`, `Hohhot x2`, `HongKong x1`) from **§6.1 & §6.3**.

---

## Uploading / Using Your Own Latency Dataset

You can run GeoCoCo (`demo`, `benchmark`, or `bridge`) on **any custom cluster latency trace** via `--latency-file` or `geococo.topology.load_latency_file()`:

```bash
geococo demo --latency-file /path/to/your_cluster_rtt.csv
geococo benchmark exp1 --latency-file /path/to/your_cluster_rtt.csv
```

### Supported File Formats

1. **Labeled Square Matrix CSV** (recommended):
   ```csv
   region,Tokyo,Singapore,Frankfurt,Virginia
   Tokyo,0.0,68.4,238.7,152.1
   Singapore,68.9,0.0,171.8,215.3
   Frankfurt,239.1,172.0,0.0,91.4
   Virginia,151.8,216.0,91.2,0.0
   ```
2. **Pure Numeric Square Matrix CSV** ($N \times N$ numbers without header).
3. **Edge-List CSV** (`src,dst,latency_ms`):
   ```csv
   src,dst,latency_ms
   Node0,Node1,12.4
   Node1,Node0,12.6
   ```
4. **JSON** (`{"regions": [...], "latency_ms": [[...]]}`).
