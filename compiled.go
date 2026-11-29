package barkov

import (
	"fmt"
	"math/rand/v2"
	"slices"
)

// StateID is just an ID for the states in a CompiledChain
type StateID uint32

type CompiledNode struct {
	offset uint32
	count  uint32
}

type CompiledEdge[T comparable] struct {
	cum  uint32
	tok  T
	next StateID
}

// CompileConfig configures Compile
type CompileConfig[T comparable] struct {
	StateSize int
	Sentinels Sentinels[T]
	Key       func(state []T) string
}

type CompiledChain[T comparable] struct {
	nodes     []CompiledNode
	edges     []CompiledEdge[T]
	begin     StateID
	stateSize int
	sentinels Sentinels[T]
	stateIDs  map[string]StateID
	key       func(state []T) string
}

var (
	_ Transitioner[string] = (*CompiledChain[string])(nil)
)

type edgeCount struct {
	count uint32
	next  StateID
}

type transitionTable[T comparable] struct {
	ids    map[string]StateID
	counts []map[T]edgeCount
	key    func([]T) string
}

func (t *transitionTable[T]) intern(window []T) StateID {
	k := t.key(window)
	if id, ok := t.ids[k]; ok {
		return id
	}
	id := StateID(len(t.counts))
	t.ids[k] = id
	t.counts = append(t.counts, make(map[T]edgeCount))
	return id
}

func (t *transitionTable[T]) record(from StateID, follow T, next StateID) {
	e := t.counts[from][follow]
	e.count++
	e.next = next
	t.counts[from][follow] = e
}

func countTransitions[T comparable](corpus [][]T, cfg CompileConfig[T]) *transitionTable[T] {
	table := &transitionTable[T]{
		ids: make(map[string]StateID),
		key: cfg.Key,
	}
	beginSeq := slices.Repeat([]T{cfg.Sentinels.Begin}, cfg.StateSize)
	table.intern(beginSeq) // StateID 0

	for _, run := range corpus {
		items := make([]T, 0, cfg.StateSize+len(run)+1)
		items = append(items, beginSeq...)
		items = append(items, run...)
		items = append(items, cfg.Sentinels.End)

		for i := 0; i < len(run)+1; i++ {
			from := table.intern(items[i : i+cfg.StateSize])
			follow := items[i+cfg.StateSize]
			var next StateID
			if follow != cfg.Sentinels.End {
				next = table.intern(items[i+1 : i+1+cfg.StateSize])
			}
			table.record(from, follow, next)
		}
	}
	return table
}

func flattenEdges[T comparable](counts []map[T]edgeCount) ([]CompiledNode, []CompiledEdge[T]) {
	nodes := make([]CompiledNode, len(counts))
	var edges []CompiledEdge[T]
	for id, followers := range counts {
		offset := uint32(len(edges))
		var total uint32
		for tok, e := range followers {
			total += e.count
			edges = append(edges, CompiledEdge[T]{
				cum:  total,
				tok:  tok,
				next: e.next,
			})
		}
		nodes[id] = CompiledNode{
			offset: offset,
			count:  uint32(len(edges)) - offset,
		}
	}
	return nodes, edges
}

func Compile[T comparable](corpus [][]T, cfg CompileConfig[T]) *CompiledChain[T] {
	table := countTransitions(corpus, cfg)
	nodes, edges := flattenEdges(table.counts)
	return &CompiledChain[T]{
		nodes:     nodes,
		edges:     edges,
		begin:     0,
		stateSize: cfg.StateSize,
		sentinels: cfg.Sentinels,
		stateIDs:  table.ids,
		key:       cfg.Key,
	}
}

// CompiledChain[T] implements Transitioner[T]
func (c *CompiledChain[T]) Sentinels() Sentinels[T] { return c.sentinels }
func (c *CompiledChain[T]) Walk(seed []T) (func() (T, error), error) {
	state, err := c.Enter(seed)
	if err != nil {
		return nil, err
	}
	return func() (T, error) {
		tok, next, err := c.Step(state)
		state = next
		return tok, err
	}, nil
}

func (c *CompiledChain[T]) StateSize() int { return c.stateSize }
func (c *CompiledChain[T]) Enter(seed []T) (StateID, error) {
	if len(seed) == 0 {
		if c.nodes[c.begin].count == 0 {
			return 0, ErrStateNotFound
		}
		return c.begin, nil
	}
	padded := initState(c.stateSize, c.sentinels.Begin, seed)
	id, ok := c.stateIDs[c.key(padded)]
	if !ok || c.nodes[id].count == 0 {
		return 0, fmt.Errorf("barkov: state %v not in model: %w", seed, ErrStateNotFound)
	}
	return id, nil
}
func (c *CompiledChain[T]) Step(from StateID) (T, StateID, error) {
	n := c.nodes[from]
	if n.count == 0 {
		var zero T
		return zero, 0, ErrStateNotFound
	}
	if n.count == 1 {
		e := c.edges[n.offset]
		return e.tok, e.next, nil
	}
	edges := c.edges[n.offset : n.offset+n.count]
	e := edges[pickCompiledEdge(edges)]
	return e.tok, e.next, nil
}

// CompiledChain[T] implements Transitioner[T]
func (c *CompiledChain[T]) Move(state []T) (T, error) {
	id, err := c.Enter(state)
	if err != nil {
		var zero T
		return zero, err
	}
	tok, _, err := c.Step(id)
	return tok, err
}

func pickCompiledEdge[T comparable](edges []CompiledEdge[T]) int {
	r := rand.Uint32N(edges[len(edges)-1].cum)
	if len(edges) <= 16 {
		for i := range edges {
			if edges[i].cum > r {
				return i
			}
		}
	}
	lo, hi := 0, len(edges)-1
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		if edges[mid].cum > r {
			hi = mid
		} else {
			lo = mid + 1
		}
	}
	return lo
}
