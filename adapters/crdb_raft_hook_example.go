// CockroachDB RaftTransport Integration Hook Example (§5, p.15 & §6.3, p.18)
//
// Shows how GeoCoCo hooks non-intrusively into CockroachDB's `kvserver.RaftTransport`
// (`pkg/kv/kvserver/raft_transport.go`) to route `MsgApp` (AppendEntries), `MsgHeartbeat`,
// and `MsgSnap` across latency-aware group aggregators and TIV user-space relays without
// altering etcd/raft consensus or majority quorum semantics.

package geococohook

import (
	"encoding/binary"
	"encoding/json"
	"io"
	"net"
	"sync"
)

type GroupPlanSnapshot struct {
	PlanID           int     `json:"plan_id"`
	NumGroups        int     `json:"num_groups"`
	NodeToGroup      []int   `json:"node_to_group"`
	GroupAggregators []int   `json:"group_aggregators"`
	RelayMatrix      [][]int `json:"relay_matrix"`
}

type RaftMessage struct {
	RangeID uint64
	FromNode int
	ToNode   int
	MsgType  string // "MsgApp", "MsgHeartbeat", "MsgSnap"
	Payload  []byte
}

type UnderlyingTransport interface {
	SendDirect(nextHopNode int, msg RaftMessage) error
}

type GeoCoCoRaftInterceptor struct {
	mu        sync.RWMutex
	localNode int
	bridgeAddr string
	plan      *GroupPlanSnapshot
	transport UnderlyingTransport
}

func NewGeoCoCoRaftInterceptor(localNode int, bridgeAddr string, base UnderlyingTransport) *GeoCoCoRaftInterceptor {
	return &GeoCoCoRaftInterceptor{
		localNode:  localNode,
		bridgeAddr: bridgeAddr,
		transport:  base,
	}
}

// RefreshPlan Snapshot-isolates the latest latency-aware grouping & TIV relay plan from GeoCoCo.
func (g *GeoCoCoRaftInterceptor) RefreshPlan() error {
	conn, err := net.Dial("tcp", g.bridgeAddr)
	if err != nil {
		return err
	}
	defer conn.Close()

	reqBytes, _ := json.Marshal(map[string]string{"cmd": "GET_PLAN"})
	var hdr [4]byte
	binary.BigEndian.PutUint32(hdr[:], uint32(len(reqBytes)))
	if _, err := conn.Write(hdr[:]); err != nil {
		return err
	}
	if _, err := conn.Write(reqBytes); err != nil {
		return err
	}

	if _, err := io.ReadFull(conn, hdr[:]); err != nil {
		return err
	}
	respLen := binary.BigEndian.Uint32(hdr[:])
	respBuf := make([]byte, respLen)
	if _, err := io.ReadFull(conn, respBuf); err != nil {
		return err
	}

	var snap GroupPlanSnapshot
	if err := json.Unmarshal(respBuf, &snap); err != nil {
		return err
	}
	g.mu.Lock()
	g.plan = &snap
	g.mu.Unlock()
	return nil
}

// SendAsync intercepts outgoing Raft replication messages, routing via TIV relay or
// group aggregator with automatic direct-link fallback on relay failure.
func (g *GeoCoCoRaftInterceptor) SendAsync(msg RaftMessage) error {
	g.mu.RLock()
	plan := g.plan
	g.mu.RUnlock()

	if plan == nil || msg.FromNode >= len(plan.NodeToGroup) || msg.ToNode >= len(plan.NodeToGroup) {
		return g.transport.SendDirect(msg.ToNode, msg)
	}

	// Check TIV user-space relay table first
	relay := plan.RelayMatrix[msg.FromNode][msg.ToNode]
	if relay >= 0 && relay != msg.FromNode && relay != msg.ToNode {
		if err := g.transport.SendDirect(relay, msg); err == nil {
			return nil
		}
		// Automatic fallback to direct link if relay is unreachable (§5, p.14)
	}

	// Route cross-group replication through local group's designated Aggregator hub
	srcGroup := plan.NodeToGroup[msg.FromNode]
	dstGroup := plan.NodeToGroup[msg.ToNode]
	if srcGroup != dstGroup {
		localAgg := plan.GroupAggregators[srcGroup]
		if localAgg != msg.FromNode {
			if err := g.transport.SendDirect(localAgg, msg); err == nil {
				return nil
			}
		}
	}

	return g.transport.SendDirect(msg.ToNode, msg)
}
