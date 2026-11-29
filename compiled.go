package barkov

import (
	"fmt"
	"math/rand/v2"
	"sort"
)

// stateID is an index into CompiledChain.nodes
type stateID uint32

const deadState = ^stateID(0)

type compiledNode struct {
	edgeOffset uint32
	edgeCount  uint32
}

type compiledEdge[T comparable] struct {
	cumWeight uint32
	token     T
	next      stateID
}

type CompiledChain[T comparable] struct {
	nodes []compiledNode
	edges []compiledEdge[T]
	// cached lookup array for corresponding state which matched minSupport
	resolved     []stateID
	begin        stateID
	minStateSize int
	maxStateSize int
	sentinels    Sentinels[T]
	stateIDs     map[string]stateID
	key          func(state []T) string
}

// Compile-time check that Chain implements Transitioner
var _ Transitioner[string] = (*CompiledChain[string])(nil)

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
	nodes, edges := flattenEdges(table.counts)
	return &CompiledChain[T]{
		nodes:        nodes,
		edges:        edges,
		resolved:     resolved,
		begin:        resolved[0],
		minStateSize: cfg.MinStateSize,
		maxStateSize: cfg.MaxStateSize,
		sentinels:    cfg.Sentinels,
		stateIDs:     table.ids,
		key:          cfg.Key,
	}
}

// Implements Transitioner[T]
func (c *CompiledChain[T]) Sentinels() Sentinels[T] { return c.sentinels }
func (c *CompiledChain[T]) Walk(seed []T) (func() (T, error), error) {
	state, err := c.enter(seed)
	if err != nil {
		return nil, err
	}
	return func() (T, error) {
		token, next, err := c.step(state)
		state = next
		return token, err
	}, nil
}

func (c *CompiledChain[T]) Move(state []T) (T, error) {
	id, err := c.enter(state)
	if err != nil {
		var zero T
		return zero, err
	}
	token, _, err := c.step(id)
	return token, err
}

func (c *CompiledChain[T]) enter(seed []T) (stateID, error) {
	if len(seed) == 0 {
		if c.begin != deadState {
			return c.begin, nil
		}
		if c.nodes[0].edgeCount > 0 {
			return deadState, ErrInsufficientSupport
		}
		return deadState, ErrStateNotFound
	}

	padded := initState(c.maxStateSize, c.sentinels.Begin, seed)
	sawLowSupport := false
	for order := c.maxStateSize; order >= c.minStateSize; order-- {
		suffix := padded[len(padded)-order:]
		id, ok := c.stateIDs[c.key(suffix)]
		if !ok || c.nodes[id].edgeCount == 0 {
			continue
		}
		if c.resolved[id] != deadState {
			return c.resolved[id], nil
		}
		sawLowSupport = true
	}
	if sawLowSupport {
		return deadState, fmt.Errorf("barkov: state %v: %w", seed, ErrInsufficientSupport)
	}
	return deadState, fmt.Errorf("barkov: state %v not in model: %w", seed, ErrStateNotFound)
}

func (c *CompiledChain[T]) step(from stateID) (T, stateID, error) {
	if from == deadState {
		var zero T
		return zero, deadState, ErrInsufficientSupport
	}
	node := c.nodes[from]
	if node.edgeCount == 0 {
		var zero T
		return zero, 0, ErrStateNotFound
	}
	if node.edgeCount == 1 {
		edge := c.edges[node.edgeOffset]
		return edge.token, edge.next, nil
	}
	edges := c.edges[node.edgeOffset : node.edgeOffset+node.edgeCount]
	edge := edges[pickCompiledEdge(edges)]
	return edge.token, edge.next, nil
}

func pickCompiledEdge[T comparable](edges []compiledEdge[T]) int {
	roll := rand.Uint32N(edges[len(edges)-1].cumWeight)
	// if the slice is <= 16 then this is faster
	if len(edges) <= 16 {
		for i := range edges {
			if edges[i].cumWeight > roll {
				return i
			}
		}
	}
	return sort.Search(len(edges), func(i int) bool { return edges[i].cumWeight > roll })
}
