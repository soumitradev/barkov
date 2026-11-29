package barkov

import "fmt"

// stateID is an index into CompiledChain.nodes
type stateID uint32

const deadState = ^stateID(0)

type compiledNode struct {
	edgeOffset uint32
	edgeCount  uint32
}

type CompiledChain[T comparable] struct {
	nodes        []compiledNode
	edges        []Edge[T]
	nexts        []stateID // parallel to edges: stateID reached by each edge
	resolved     []stateID // cached lookup array for corresponding state which matched minSupport
	begin        stateID
	minStateSize int
	maxStateSize int
	sentinels    Sentinels[T]
	stateIDs     map[string]stateID
	key          func(state []T) string
}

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
	nodes, edges, nexts := flattenEdges(table.counts)
	return &CompiledChain[T]{
		nodes:        nodes,
		edges:        edges,
		nexts:        nexts,
		resolved:     resolved,
		begin:        resolved[0],
		minStateSize: cfg.MinStateSize,
		maxStateSize: cfg.MaxStateSize,
		sentinels:    cfg.Sentinels,
		stateIDs:     table.ids,
		key:          cfg.Key,
	}
}

func (c *CompiledChain[T]) Sentinels() Sentinels[T] { return c.sentinels }

func (c *CompiledChain[T]) Start(seed []T) (Walk[T], error) {
	id, err := c.enter(seed)
	if err != nil {
		return nil, err
	}
	return &compiledWalk[T]{chain: c, state: id}, nil
}

func (c *CompiledChain[T]) Move(state []T) (T, error) {
	w, err := c.Start(state)
	if err != nil {
		var zero T
		return zero, err
	}
	choices, err := w.Choices()
	if err != nil {
		var zero T
		return zero, err
	}
	return choices[pickChoice(choices)].Token, nil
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

type compiledWalk[T comparable] struct {
	chain *CompiledChain[T]
	state stateID
}

func (w *compiledWalk[T]) Choices() ([]Edge[T], error) {
	if w.state == deadState {
		return nil, ErrInsufficientSupport
	}
	node := w.chain.nodes[w.state]
	if node.edgeCount == 0 {
		return nil, ErrStateNotFound
	}
	return w.chain.edges[node.edgeOffset : node.edgeOffset+node.edgeCount], nil
}

func (w *compiledWalk[T]) Advance(i int) {
	node := w.chain.nodes[w.state]
	w.state = w.chain.nexts[node.edgeOffset+uint32(i)]
}
