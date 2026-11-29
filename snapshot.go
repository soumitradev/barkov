package barkov

import (
	"encoding/gob"
	"fmt"
	"io"
)

const snapshotVersion byte = 1

var (
	chainMagic    = [4]byte{'B', 'K', 'C', 'H'}
	compiledMagic = [4]byte{'B', 'K', 'C', 'C'}
)

type chainSnapshot[T comparable] struct {
	Model         map[string]map[T]uint32
	FollowerOrder map[string][]T
	StateSize     int
	Sentinels     Sentinels[T]
}

type compiledSnapshot[T comparable] struct {
	Nodes        []compiledNode
	Edges        []Edge[T]
	Nexts        []stateID
	Resolved     []stateID
	Fallbacks    []stateID
	StateOrder   []uint16
	Begin        stateID
	MinStateSize int
	MaxStateSize int
	Sentinels    Sentinels[T]
	StateIDs     map[uint64]stateID
}

// Save writes the chain to w in a gob-encoded snapshot format
func (c *Chain[T]) Save(w io.Writer) error {
	if err := writeSnapshotHeader(w, chainMagic); err != nil {
		return err
	}
	snap := chainSnapshot[T]{
		Model:         c.Model,
		FollowerOrder: c.followerOrder,
		StateSize:     c.StateSize,
		Sentinels:     c.sentinels,
	}
	if err := gob.NewEncoder(w).Encode(&snap); err != nil {
		return fmt.Errorf("barkov: encode chain snapshot: %w", err)
	}
	return nil
}

// LoadChain reads a Chain snapshot from r. Because key functions cannot be
// serialized, callers must pass the same key function used to build the chain
func LoadChain[T comparable](r io.Reader, key func([]T) string) (*Chain[T], error) {
	if key == nil {
		return nil, fmt.Errorf("barkov: key function is required")
	}
	if err := readSnapshotHeader(r, chainMagic, "chain"); err != nil {
		return nil, err
	}
	var snap chainSnapshot[T]
	if err := gob.NewDecoder(r).Decode(&snap); err != nil {
		return nil, fmt.Errorf("barkov: decode chain snapshot: %w", err)
	}
	if snap.Model == nil {
		snap.Model = make(map[string]map[T]uint32)
	}
	if snap.FollowerOrder == nil {
		snap.FollowerOrder = make(map[string][]T)
	}
	c := &Chain[T]{
		Model:         snap.Model,
		StateSize:     snap.StateSize,
		sentinels:     snap.Sentinels,
		key:           key,
		followerOrder: snap.FollowerOrder,
	}
	c.precomputeBeginState()
	return c, nil
}

// Save writes the compiled chain to w in a gob-encoded snapshot format
func (c *CompiledChain[T]) Save(w io.Writer) error {
	if err := writeSnapshotHeader(w, compiledMagic); err != nil {
		return err
	}
	snap := compiledSnapshot[T]{
		Nodes:        c.nodes,
		Edges:        c.edges,
		Nexts:        c.nexts,
		Resolved:     c.resolved,
		Fallbacks:    c.fallbacks,
		StateOrder:   c.stateOrder,
		Begin:        c.begin,
		MinStateSize: c.minStateSize,
		MaxStateSize: c.maxStateSize,
		Sentinels:    c.sentinels,
		StateIDs:     c.stateIDs,
	}
	if err := gob.NewEncoder(w).Encode(&snap); err != nil {
		return fmt.Errorf("barkov: encode compiled chain snapshot: %w", err)
	}
	return nil
}

// LoadCompiled reads a CompiledChain snapshot from r. Because key functions
// cannot be serialized, callers must pass the same key function used to compile it
func LoadCompiled[T comparable](r io.Reader, key func([]T) string) (*CompiledChain[T], error) {
	if key == nil {
		return nil, fmt.Errorf("barkov: key function is required")
	}
	if err := readSnapshotHeader(r, compiledMagic, "compiled chain"); err != nil {
		return nil, err
	}
	var snap compiledSnapshot[T]
	if err := gob.NewDecoder(r).Decode(&snap); err != nil {
		return nil, fmt.Errorf("barkov: decode compiled chain snapshot: %w", err)
	}
	if err := validateCompiledSnapshot(&snap); err != nil {
		return nil, err
	}
	return &CompiledChain[T]{
		nodes:        snap.Nodes,
		edges:        snap.Edges,
		nexts:        snap.Nexts,
		resolved:     snap.Resolved,
		fallbacks:    snap.Fallbacks,
		stateOrder:   snap.StateOrder,
		begin:        snap.Begin,
		minStateSize: snap.MinStateSize,
		maxStateSize: snap.MaxStateSize,
		sentinels:    snap.Sentinels,
		stateIDs:     snap.StateIDs,
		hash:         func(state []T) uint64 { return hashStateKey(key(state)) },
	}, nil
}

func validateCompiledSnapshot[T comparable](snap *compiledSnapshot[T]) error {
	if len(snap.Edges) != len(snap.Nexts) {
		return fmt.Errorf("barkov: corrupt compiled chain snapshot: edges (%d) != nexts (%d)", len(snap.Edges), len(snap.Nexts))
	}
	if len(snap.Nodes) != len(snap.Resolved) {
		return fmt.Errorf("barkov: corrupt compiled chain snapshot: nodes (%d) != resolved (%d)", len(snap.Nodes), len(snap.Resolved))
	}
	if len(snap.Fallbacks) != len(snap.Nodes) || len(snap.StateOrder) != len(snap.Nodes) {
		return fmt.Errorf("barkov: corrupt compiled chain snapshot: backoff metadata length mismatch")
	}
	if snap.Begin != deadState && int(snap.Begin) >= len(snap.Nodes) {
		return fmt.Errorf("barkov: corrupt compiled chain snapshot: begin state %d out of range", snap.Begin)
	}
	for i, n := range snap.Nodes {
		if uint64(n.EdgeOffset)+uint64(n.EdgeCount) > uint64(len(snap.Edges)) {
			return fmt.Errorf("barkov: corrupt compiled chain snapshot: node %d edge slice out of range", i)
		}
	}
	return nil
}

func writeSnapshotHeader(w io.Writer, magic [4]byte) error {
	header := [5]byte{magic[0], magic[1], magic[2], magic[3], snapshotVersion}
	if _, err := w.Write(header[:]); err != nil {
		return fmt.Errorf("barkov: write snapshot header: %w", err)
	}
	return nil
}

func readSnapshotHeader(r io.Reader, expected [4]byte, kind string) error {
	var header [5]byte
	if _, err := io.ReadFull(r, header[:]); err != nil {
		return fmt.Errorf("barkov: read %s snapshot header: %w", kind, err)
	}
	if [4]byte(header[:4]) != expected {
		return fmt.Errorf("barkov: invalid %s snapshot header", kind)
	}
	if header[4] != snapshotVersion {
		return fmt.Errorf("barkov: unsupported %s snapshot version %d", kind, header[4])
	}
	return nil
}
