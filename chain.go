package barkov

import (
	"fmt"
	"math"
	"strings"
)

// Compile-time check that Chain implements Transitioner
var _ Transitioner[string] = (*Chain[string])(nil)

// Sentinels to signify begin or end
type Sentinels[T comparable] struct {
	Begin T
	End   T
}

// Config, for a chain (duh)
type ChainConfig[T comparable] struct {
	StateSize int
	Sentinels Sentinels[T]
	// Key turns a state into a map key. It must give distinct keys to
	// distinct states of length StateSize
	Key func(state []T) string
	// Weight returns the weight for corpus[i]; nil defaults to 1
	Weight func(i int) uint32
}

// Chain is the generic markov chain type
type Chain[T comparable] struct {
	Model     map[string]map[T]uint32
	StateSize int
	sentinels Sentinels[T]
	key       func(state []T) string
	weight    func(i int) uint32

	followerOrder map[string][]T
	beginEdges    []Edge[T]
}

// chainWalk implements Walk[T] for Chain without copying the cached begin edges
type chainWalk[T comparable] struct {
	chain   *Chain[T]
	state   []T
	scratch []Edge[T]
	current []Edge[T]
}

func (w *chainWalk[T]) Choices() ([]Edge[T], error) {
	if w.chain.isBeginState(w.state) && len(w.chain.beginEdges) > 0 {
		w.current = w.chain.beginEdges
		return w.current, nil
	}
	stateKey := w.chain.key(w.state)
	followers, ok := w.chain.Model[stateKey]
	if !ok {
		return nil, fmt.Errorf("barkov: state %v not in model: %w", w.state, ErrStateNotFound)
	}
	w.scratch = appendEdges(w.scratch[:0], followers, w.chain.followerOrder[stateKey])
	w.current = w.scratch
	return w.current, nil
}

func (w *chainWalk[T]) Advance(i int) {
	copy(w.state, w.state[1:])
	w.state[len(w.state)-1] = w.current[i].Token
}

// Safe way to add uint32s to prevent overflow
func addUint32Sat(a, b uint32) uint32 {
	if a > math.MaxUint32-b {
		return math.MaxUint32
	}
	return a + b
}

// Make a chain with a config
func NewChain[T comparable](cfg ChainConfig[T]) *Chain[T] {
	return &Chain[T]{
		Model:         make(map[string]map[T]uint32),
		StateSize:     cfg.StateSize,
		sentinels:     cfg.Sentinels,
		key:           cfg.Key,
		weight:        cfg.Weight,
		followerOrder: make(map[string][]T),
	}
}

// Build constructs the chain from a corpus
func (c *Chain[T]) Build(corpus [][]T) *Chain[T] {
	beginSeq := make([]T, c.StateSize)
	for i := range beginSeq {
		beginSeq[i] = c.sentinels.Begin
	}

	maxLen := 0
	for _, run := range corpus {
		if len(run) > maxLen {
			maxLen = len(run)
		}
	}
	items := make([]T, 0, c.StateSize+maxLen+1)

	for runIdx, run := range corpus {
		w := uint32(1)
		if c.weight != nil {
			w = c.weight(runIdx)
			if w == 0 {
				continue
			}
		}

		items = items[:0]
		items = append(items, beginSeq...)
		items = append(items, run...)
		items = append(items, c.sentinels.End)

		for i := 0; i < len(run)+1; i++ {
			state := c.key(items[i : i+c.StateSize])
			follow := items[i+c.StateSize]

			followers, ok := c.Model[state]
			if !ok {
				followers = make(map[T]uint32)
				c.Model[state] = followers
			}
			if _, seen := followers[follow]; !seen {
				c.followerOrder[state] = append(c.followerOrder[state], follow)
			}
			followers[follow] = addUint32Sat(followers[follow], w)
		}
	}

	c.precomputeBeginState()
	return c
}

func (c *Chain[T]) precomputeBeginState() {
	beginSeq := make([]T, c.StateSize)
	for i := range beginSeq {
		beginSeq[i] = c.sentinels.Begin
	}
	key := c.key(beginSeq)
	if choices, ok := c.Model[key]; ok {
		c.beginEdges = appendEdges(make([]Edge[T], 0, len(choices)), choices, c.followerOrder[key])
	}
}

// Implements Transitioner[T]
func (c *Chain[T]) Sentinels() Sentinels[T] { return c.sentinels }
func (c *Chain[T]) Start(seed []T) (Walk[T], error) {
	return &chainWalk[T]{
		chain: c,
		state: initState(c.StateSize, c.sentinels.Begin, seed),
	}, nil
}

func (c *Chain[T]) isBeginState(state []T) bool {
	if len(state) != c.StateSize {
		return false
	}
	for _, tok := range state {
		if tok != c.sentinels.Begin {
			return false
		}
	}
	return true
}

func appendEdges[T comparable](dst []Edge[T], next map[T]uint32, followerOrder []T) []Edge[T] {
	var total uint32
	if len(followerOrder) > 0 {
		for _, k := range followerOrder {
			v := next[k]
			if v == 0 {
				continue
			}
			total = addUint32Sat(total, v)
			dst = append(dst, Edge[T]{Token: k, CumWeight: total})
		}
		return dst
	}
	for k, v := range next {
		total = addUint32Sat(total, v)
		dst = append(dst, Edge[T]{Token: k, CumWeight: total})
	}
	return dst
}

// InitChain is syntax sugar for a default string chain
func InitChain(stateSize int) *Chain[string] {
	return NewChain(ChainConfig[string]{
		StateSize: stateSize,
		Sentinels: Sentinels[string]{Begin: BEGIN, End: END},
		Key:       joinKey,
	})
}

// joinKey is the default key for string chains. Tokens must not contain SEP,
// or two states can share a key
func joinKey(state []string) string {
	return strings.Join(state, SEP)
}
