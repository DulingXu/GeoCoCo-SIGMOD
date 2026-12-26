# External Database Integration Guide (`GeoGauss` & `CockroachDB`)

GeoCoCo is designed as a **non-intrusive collective communication middleware** deployed between a distributed database's commit/replication subsystem and the underlying transport stack (§4.1 & §5 of the SIGMOD 2026 paper).

For instant benchmarking without compiling external multi-million-line databases, GeoCoCo ships with built-in Multi-Master (`geococo/db/multimaster.py`) and Raft (`geococo/db/raft_transport.py`) engines. When integrating GeoCoCo into production C++ or Go database codebases, use the C/C++ header and sidecar adapters provided here:

## 1. Integrating with GeoGauss (C++ / ZeroMQ)

By default, [GeoGauss](https://github.com/iDC-NEU/GeoGauss) performs flat $O(N^2)$ epoch synchronization via low-level `zmq_send` and `zmq_recv` calls.

1. Start the local GeoCoCo bridge sidecar on each replica VM:
   ```bash
   geococo bridge --num-nodes 5 --port 19900
   ```
2. Include [`include/geococo.h`](../include/geococo.h) or the header-only C++17 client [`geogauss_zmq_adapter.hpp`](./geogauss_zmq_adapter.hpp) in GeoGauss's epoch sync worker:
   ```cpp
   #include "geogauss_zmq_adapter.hpp"

   geococo::GeoGaussAdapter coco_comm(local_node_id, "127.0.0.1", 19900);
   coco_comm.Connect();

   // Replace per-peer zmq_send / zmq_recv loop with a single collective call:
   std::string merged_epoch_updates = coco_comm.AllToAll(epoch_id, serialized_local_write_set);
   ```

## 2. Integrating with CockroachDB (Go / RaftTransport)

GeoCoCo hooks into CockroachDB's `RaftTransport` (`pkg/kv/kvserver/raft_transport.go`) without modifying the `etcd/raft` state machine or quorum rules:

- See [`crdb_raft_hook_example.go`](./crdb_raft_hook_example.go) for `GeoCoCoRaftInterceptor`, which pulls immutable `GroupPlanSnapshot` updates (`GET_PLAN`) from the local GeoCoCo sidecar and routes `MsgApp` (`AppendEntries`), `MsgHeartbeat`, and `MsgSnap` via TIV relays and regional group aggregators with automatic direct-path fallback.
