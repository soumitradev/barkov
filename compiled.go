package barkov

import (
	"fmt"
	"slices"
)

// stateID is an index into CompiledChain.nodes
type stateID uint32

const deadState = ^stateID(0)

type compiledNode struct {
	EdgeOffset uint32
	EdgeCount  uint32
}

type CompiledChain[T comparable] struct {
	nodes        []compiledNode
	edges        []Edge[T]
	nexts        []stateID // parallel to edges: stateID reached by each edge
	resolved     []stateID // cached lookup array for corresponding state which matched minSupport
	fallbacks    []stateID // nearest shorter supported ancestor for O(1) Backoff()
	stateOrder   []uint16  // Markov order of each stateID
	begin        stateID
	minStateSize int
	maxStateSize int
	sentinels    Sentinels[T]
	stateIndex   []stateEntry // sorted by Hash for compact binary-search lookup
	hash         func(state []T) uint64
}

var _ Transitioner[string] = (*CompiledChain[string])(nil)
var _ BackoffWalk[string] = (*compiledWalk[string])(nil)

// Compile builds a CompiledChain from corpus
func Compile[T comparable](corpus [][]T, cfg CompileConfig[T]) *CompiledChain[T] {
	if cfg.MinSupport == 0 {
		cfg.MinSupport = 1
	}
	if cfg.MinStateSize == 0 {
		cfg.MinStateSize = cfg.MaxStateSize
	}

	table := countTransitions(corpus, cfg)
	resolved := resolveBackoff(table, cfg.MinSupport)
	if cfg.MinSupport > 1 {
		pruneDeadEnds(table, resolved, cfg.Sentinels.End)
	}
	nodes, edges, nexts := flattenEdges(table)
	fallbacks := resolveFallbacks(table, resolved, nodes)
	stateIndex := freezeStateIndex(table.ids)
	return &CompiledChain[T]{
		nodes:        nodes,
		edges:        edges,
		nexts:        nexts,
		resolved:     resolved,
		fallbacks:    fallbacks,
		stateOrder:   table.stateOrder,
		begin:        resolved[0],
		minStateSize: cfg.MinStateSize,
		maxStateSize: cfg.MaxStateSize,
		sentinels:    cfg.Sentinels,
		stateIndex:   stateIndex,
		hash:         table.hash,
	}
}

func (c *CompiledChain[T]) lookupState(h uint64) (stateID, bool) {
	idx, ok := slices.BinarySearchFunc(c.stateIndex, h, func(e stateEntry, target uint64) int {
		if e.Hash < target {
			return -1
		}
		if e.Hash > target {
			return 1
		}
		return 0
	})
	if !ok {
		return deadState, false
	}
	return c.stateIndex[idx].ID, true
}

func (c *CompiledChain[T]) Sentinels() Sentinels[T] { return c.sentinels }

func (c *CompiledChain[T]) Start(seed []T) (Walk[T], error) {
	id, err := c.enter(seed)
	if err != nil {
		return nil, err
	}
	return &compiledWalk[T]{chain: c, state: id}, nil
}

// ChoicesAt returns the outgoing edges for the exact state (length in
// [MinStateSize, MaxStateSize]) without backing off to shorter orders.
// The returned slice is read-only.
func (c *CompiledChain[T]) ChoicesAt(state []T) ([]Edge[T], error) {
	if len(state) < c.minStateSize || len(state) > c.maxStateSize {
		return nil, ErrStateNotFound
	}
	id, ok := c.lookupState(c.hash(state))
	if !ok {
		return nil, ErrStateNotFound
	}
	if c.resolved[id] != id {
		return nil, ErrInsufficientSupport
	}
	node := c.nodes[id]
	if node.EdgeCount == 0 {
		return nil, ErrStateNotFound
	}
	return c.edges[node.EdgeOffset : node.EdgeOffset+node.EdgeCount], nil
}

func (c *CompiledChain[T]) enter(seed []T) (stateID, error) {
	if len(seed) == 0 {
		if c.begin != deadState {
			return c.begin, nil
		}
		if len(c.nodes) > 1 || c.nodes[0].EdgeCount > 0 {
			return deadState, ErrInsufficientSupport
		}
		return deadState, ErrStateNotFound
	}

	padded := initState(c.maxStateSize, c.sentinels.Begin, seed)
	sawLowSupport := false
	for order := c.maxStateSize; order >= c.minStateSize; order-- {
		suffix := padded[len(padded)-order:]
		id, ok := c.lookupState(c.hash(suffix))
		if !ok {
			continue
		}
		if c.resolved[id] != deadState {
			return c.resolved[id], nil
		}
		if id != 0 {
			sawLowSupport = true
		}
	}
	if sawLowSupport {
		return deadState, fmt.Errorf("barkov: state %v: %w", seed, ErrInsufficientSupport)
	}
	return deadState, fmt.Errorf("barkov: state %v not in model: %w", seed, ErrStateNotFound)
}

type compiledWalk[T comparable] struct {
	chain *CompiledChain[T]
	state stateID
}

func (w *compiledWalk[T]) Choices() ([]Edge[T], error) {
	if w.state == deadState {
		return nil, ErrInsufficientSupport
	}
	node := w.chain.nodes[w.state]
	if node.EdgeCount == 0 {
		return nil, ErrStateNotFound
	}
	return w.chain.edges[node.EdgeOffset : node.EdgeOffset+node.EdgeCount], nil
}

func (w *compiledWalk[T]) Advance(i int) {
	node := w.chain.nodes[w.state]
	w.state = w.chain.nexts[node.EdgeOffset+uint32(i)]
}

func (w *compiledWalk[T]) Order() int {
	if w.state == deadState || int(w.state) >= len(w.chain.stateOrder) {
		return 0
	}
	return int(w.chain.stateOrder[w.state])
}

func (w *compiledWalk[T]) Backoff() bool {
	if w.state == deadState || int(w.state) >= len(w.chain.fallbacks) {
		return false
	}
	next := w.chain.fallbacks[w.state]
	if next == deadState {
		return false
	}
	w.state = next
	return true
}
