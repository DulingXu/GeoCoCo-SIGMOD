/*
 * GeoCoCo Public C/C++ Collective Communication Interface
 * Paper: "Performant Synchronization in Geo-Distributed Databases" (ACM SIGMOD 2026)
 */

#ifndef GEOCOCO_H_
#define GEOCOCO_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct geococo_ctx geococo_ctx_t;

typedef enum {
    GEOCOCO_OK = 0,
    GEOCOCO_ERR_CONN = -1,
    GEOCOCO_ERR_PROTOCOL = -2,
    GEOCOCO_ERR_TIMEOUT = -3,
    GEOCOCO_ERR_INVALID_ARG = -4
} geococo_status_t;

typedef enum {
    GEOCOCO_REDUCE_SUM = 0,
    GEOCOCO_REDUCE_MAX = 1,
    GEOCOCO_REDUCE_MIN = 2
} geococo_reduce_op_t;

/*
 * Connect to local GeoCoCo sidecar/bridge daemon (`python -m geococo.cli bridge`).
 * Replaces hard-coded ZeroMQ / P2P point-to-point sockets with GeoCoCo's WAN-adaptive engine.
 */
geococo_status_t geococo_connect(const char* bridge_host, uint16_t bridge_port,
                                 int32_t local_node_id, geococo_ctx_t** out_ctx);

/*
 * High-level collective AllToAll synchronization (§5, p.14-15).
 * Automatically executes intra-group gather, white-data filtering, TIV-aware inter-aggregator
 * exchange, and intra-group dissemination under an immutable epoch plan snapshot.
 */
geococo_status_t geococo_all_to_all(geococo_ctx_t* ctx, uint64_t epoch_id,
                                    const uint8_t* tx_batch_buf, size_t tx_batch_len,
                                    uint8_t** rx_merged_buf, size_t* rx_merged_len);

/*
 * Hierarchical Broadcast from `root_node` across latency-aware groups.
 */
geococo_status_t geococo_broadcast(geococo_ctx_t* ctx, uint64_t epoch_id, int32_t root_node,
                                   const uint8_t* payload_buf, size_t payload_len,
                                   uint8_t** rx_buf, size_t* rx_len);

/*
 * Hierarchical AllReduce across geo-distributed replicas.
 */
geococo_status_t geococo_all_reduce_f64(geococo_ctx_t* ctx, uint64_t epoch_id,
                                        geococo_reduce_op_t op,
                                        const double* send_vals, double* recv_vals,
                                        size_t count);

/*
 * Report online peer RTT measurement (in milliseconds) to the DelayMonitor.
 */
geococo_status_t geococo_report_rtt(geococo_ctx_t* ctx, int32_t peer_node_id, double rtt_ms);

void geococo_free_buffer(uint8_t* buf);
void geococo_close(geococo_ctx_t* ctx);

#ifdef __cplusplus
}
#endif

#endif /* GEOCOCO_H_ */
