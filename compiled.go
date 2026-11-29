package barkov

import (
	"fmt"
	"math/rand/v2"
	"slices"
)

// stateID is just an ID for the states in a CompiledChain
type stateID uint32

const deadState = ^stateID(0)

type compiledNode struct {
	offset uint32
	count  uint32
}

type compiledEdge[T comparable] struct {
	cum  uint32
	tok  T
	next stateID
}

// CompileConfig configures Compile
type CompileConfig[T comparable] struct {
	Sentinels    Sentinels[T]
	Key          func(state []T) string
	MinStateSize int
	MaxStateSize int
	MinSupport   uint32
}

type CompiledChain[T comparable] struct {
	nodes        []compiledNode
	edges        []compiledEdge[T]
	eff          []stateID
	begin        stateID
	minStateSize int
	maxStateSize int
	sentinels    Sentinels[T]
	stateIDs     map[string]stateID
	key          func(state []T) string
}

var (
	_ Transitioner[string] = (*CompiledChain[string])(nil)
)

type edgeCount struct {
	count uint32
	next  stateID
}

type transitionTable[T comparable] struct {
	ids     map[string]stateID
	counts  []map[T]edgeCount
	support []uint32
	backoff []stateID
	key     func([]T) string
}

func (t *transitionTable[T]) intern(window []T) stateID {
	k := t.key(window)
	if id, ok := t.ids[k]; ok {
		return id
	}
	id := stateID(len(t.counts))
	t.ids[k] = id
	t.counts = append(t.counts, make(map[T]edgeCount))
	t.support = append(t.support, 0)
	t.backoff = append(t.backoff, deadState)
	return id
}

func (t *transitionTable[T]) record(from stateID, follow T, next stateID) {
	e := t.counts[from][follow]
	e.count++
	t.support[from]++
	e.next = next
	t.counts[from][follow] = e
}

func resolveBackoff[T comparable](table *transitionTable[T], minSupport uint32) []stateID {
	eff := make([]stateID, len(table.counts))
	for id := range eff {
		s := stateID(id)
		for s != deadState && table.support[s] < minSupport {
			s = table.backoff[s]
		}
		eff[id] = s
	}
	for _, followers := range table.counts {
		for tok, e := range followers {
			if e.next != deadState {
				e.next = eff[e.next]
				followers[tok] = e
			}
		}
	}
	return eff
}

func countTransitions[T comparable](corpus [][]T, cfg CompileConfig[T]) *transitionTable[T] {
	table := &transitionTable[T]{
		ids: make(map[string]stateID),
		key: cfg.Key,
	}
	beginSeq := slices.Repeat([]T{cfg.Sentinels.Begin}, cfg.MaxStateSize)
	table.intern(beginSeq) // StateID 0

	for _, run := range corpus {
		for o := cfg.MinStateSize; o <= cfg.MaxStateSize; o++ {
			items := make([]T, 0, o+len(run)+1)
			items = append(items, beginSeq[:o]...)
			items = append(items, run...)
			items = append(items, cfg.Sentinels.End)

			for i := 0; i < len(run)+1; i++ {
				window := items[i : i+o]
				from := table.intern(window)
				if o > cfg.MinStateSize {
					table.backoff[from] = table.intern(window[1:])
				}
				follow := items[i+o]
				next := deadState
				if follow != cfg.Sentinels.End {
					if o < cfg.MaxStateSize {
						next = table.intern(items[i : i+o+1])
					} else {
						next = table.intern(items[i+1 : i+1+o])
					}
				}
				table.record(from, follow, next)
			}
		}
	}
	return table
}

func flattenEdges[T comparable](counts []map[T]edgeCount) ([]compiledNode, []compiledEdge[T]) {
	nodes := make([]compiledNode, len(counts))
	var edges []compiledEdge[T]
	for id, followers := range counts {
		offset := uint32(len(edges))
		var total uint32
		for tok, e := range followers {
			total += e.count
			edges = append(edges, compiledEdge[T]{
				cum:  total,
				tok:  tok,
				next: e.next,
			})
		}
		nodes[id] = compiledNode{
			offset: offset,
			count:  uint32(len(edges)) - offset,
		}
	}
	return nodes, edges
}

func Compile[T comparable](corpus [][]T, cfg CompileConfig[T]) *CompiledChain[T] {
	// Default to MinSupport = 1
	if cfg.MinSupport == 0 {
		cfg.MinSupport = 1
	}
	// Default to MaxStateSize
	if cfg.MinStateSize == 0 {
		cfg.MinStateSize = cfg.MaxStateSize
	}

	table := countTransitions(corpus, cfg)
	eff := resolveBackoff(table, cfg.MinSupport)
	nodes, edges := flattenEdges(table.counts)
	return &CompiledChain[T]{
		nodes:        nodes,
		edges:        edges,
		eff:          eff,
		begin:        eff[0],
		minStateSize: cfg.MinStateSize,
		maxStateSize: cfg.MaxStateSize,
		sentinels:    cfg.Sentinels,
		stateIDs:     table.ids,
		key:          cfg.Key,
	}
}

// CompiledChain[T] implements Transitioner[T]
func (c *CompiledChain[T]) Sentinels() Sentinels[T] { return c.sentinels }
func (c *CompiledChain[T]) Walk(seed []T) (func() (T, error), error) {
	state, err := c.enter(seed)
	if err != nil {
		return nil, err
	}
	return func() (T, error) {
		tok, next, err := c.step(state)
		state = next
		return tok, err
	}, nil
}

func (c *CompiledChain[T]) enter(seed []T) (stateID, error) {
	if len(seed) == 0 {
		if c.begin != deadState {
			return c.begin, nil
		}
		if c.nodes[0].count > 0 {
			return deadState, ErrInsufficientSupport
		}
		return deadState, ErrStateNotFound
	}

	padded := initState(c.maxStateSize, c.sentinels.Begin, seed)
	sawLowSupport := false
	for l := c.maxStateSize; l >= c.minStateSize; l-- {
		id, ok := c.stateIDs[c.key(padded[len(padded)-l:])]
		if !ok || c.nodes[id].count == 0 {
			continue
		}
		if c.eff[id] != deadState {
			return c.eff[id], nil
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
	id, err := c.enter(state)
	if err != nil {
		var zero T
		return zero, err
	}
	tok, _, err := c.step(id)
	return tok, err
}

func pickCompiledEdge[T comparable](edges []compiledEdge[T]) int {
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
