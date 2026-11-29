package barkov

import "fmt"

// ChoicesIndex points into the flat Choices/CumDist arrays
type ChoicesIndex struct {
	Offset uint32
	Count  uint32
}

// CompressedChain uses a struct-of-arrays layout for cache performance
type CompressedChain[T comparable] struct {
	Model     map[string]ChoicesIndex
	Choices   []T
	CumDist   []uint32
	StateSize int
	sentinels Sentinels[T]
	key       func(state []T) string
}

// Compile-time check that CompressedChain implements Transitioner
var _ Transitioner[string] = (*CompressedChain[string])(nil)

// Compress converts the chain to SoA layout for better cache performance
func (c *Chain[T]) Compress() *CompressedChain[T] {
	totalEntries := 0
	for _, choices := range c.Model {
		totalEntries += len(choices)
	}

	cc := &CompressedChain[T]{
		StateSize: c.StateSize,
		sentinels: c.sentinels,
		key:       c.key,
		Model:     make(map[string]ChoicesIndex, len(c.Model)),
		Choices:   make([]T, 0, totalEntries),
		CumDist:   make([]uint32, 0, totalEntries),
	}

	for state, choices := range c.Model {
		offset := uint32(len(cc.Choices))
		keys, cumDist := calculateCumDist(choices)
		cc.Choices = append(cc.Choices, keys...)
		cc.CumDist = append(cc.CumDist, cumDist...)
		cc.Model[state] = ChoicesIndex{
			Offset: offset,
			Count:  uint32(len(keys)),
		}
	}
	return cc
}

// Implements Transitioner[T]
func (cc *CompressedChain[T]) Sentinels() Sentinels[T] { return cc.sentinels }
func (cc *CompressedChain[T]) Start(seed []T) (Walk[T], error) {
	return newWindowWalk(cc.StateSize, cc.sentinels.Begin, seed, cc.distribution), nil
}

func (cc *CompressedChain[T]) distribution(state []T) ([]T, []uint32, error) {
	idx, ok := cc.Model[cc.key(state)]
	if !ok {
		return nil, nil, fmt.Errorf("barkov: state %v not in model: %w", state, ErrStateNotFound)
	}
	choices := cc.Choices[idx.Offset : idx.Offset+idx.Count]
	cumDist := cc.CumDist[idx.Offset : idx.Offset+idx.Count]
	return choices, cumDist, nil
}

// Move transitions from a state to a randomly chosen next token
func (cc *CompressedChain[T]) Move(state []T) (T, error) {
	choices, cumDist, err := cc.distribution(state)
	if err != nil {
		var zero T
		return zero, err
	}
	return choices[chooseToken32(cumDist)], nil
}
