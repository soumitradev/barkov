package barkov

import (
	"context"
	"fmt"
	"iter"
	"math/rand/v2"
	"sort"
)

// GenIter streams tokens from a generation attempt as an iter.Seq2
// On the first non-nil error the iterator stops yielding
// ctx cancellation is checked between tokens
func GenIter[T comparable](
	ctx context.Context,
	chain Transitioner[T],
	opts ...GenOption[T],
) iter.Seq2[T, error] {
	var cfg genConfig[T]
	for _, opt := range opts {
		opt(&cfg)
	}
	if cfg.parallelism > 1 {
		return genIterThreaded(ctx, chain, cfg)
	}
	return genIterSingle(ctx, chain, cfg)
}

// Gen collects a generated sequence into a slice
func Gen[T comparable](
	ctx context.Context,
	chain Transitioner[T],
	opts ...GenOption[T],
) ([]T, error) {
	if len(opts) == 0 {
		return genSingle(ctx, chain, genConfig[T]{})
	}
	var cfg genConfig[T]
	for _, opt := range opts {
		opt(&cfg)
	}
	if cfg.parallelism > 1 {
		return genThreaded(ctx, chain, cfg)
	}
	return genSingle(ctx, chain, cfg)
}

func initState[T comparable](stateSize int, begin T, seed []T) []T {
	state := make([]T, 0, stateSize)
	for i := 0; i < stateSize-len(seed); i++ {
		state = append(state, begin)
	}
	if len(seed) <= stateSize {
		state = append(state, seed...)
	} else {
		state = append(state, seed[len(seed)-stateSize:]...)
	}
	return state
}

func pickChoice[T comparable](edges []Edge[T], rng *rand.Rand) int {
	if len(edges) == 1 {
		return 0
	}
	total := edges[len(edges)-1].CumWeight
	var roll uint32
	if rng != nil {
		roll = rng.Uint32N(total)
	} else {
		roll = rand.Uint32N(total)
	}
	if len(edges) <= 16 {
		for i := range edges {
			if edges[i].CumWeight > roll {
				return i
			}
		}
	}
	return sort.Search(len(edges), func(i int) bool { return edges[i].CumWeight > roll })
}

func genSingle[T comparable](
	ctx context.Context,
	chain Transitioner[T],
	cfg genConfig[T],
) ([]T, error) {
	walk, err := chain.Start(cfg.seed)
	if err != nil {
		return nil, err
	}
	sentinels := chain.Sentinels()

	out := make([]T, 0, 32)
	for _, tok := range cfg.seed {
		if tok != sentinels.Begin && tok != sentinels.End {
			out = append(out, tok)
		}
	}

	done := ctx.Done()
	for {
		if done != nil {
			select {
			case <-done:
				return nil, ctx.Err()
			default:
			}
		}

		choices, err := walk.Choices()
		if err != nil {
			return nil, err
		}
		idx := pickChoice(choices, cfg.rng)
		next := choices[idx].Token
		if next == sentinels.End {
			return out, nil
		}
		out = append(out, next)
		if cfg.validator != nil && !cfg.validator(out) {
			return nil, fmt.Errorf("barkov: n-gram failed validation: %w", ErrSentenceFailedValidation)
		}
		walk.Advance(idx)
	}
}

func genIterSingle[T comparable](
	ctx context.Context,
	chain Transitioner[T],
	cfg genConfig[T],
) iter.Seq2[T, error] {
	return func(yield func(T, error) bool) {
		walk, err := chain.Start(cfg.seed)
		if err != nil {
			var zero T
			yield(zero, err)
			return
		}
		sentinels := chain.Sentinels()

		var history []T
		if cfg.validator != nil {
			history = make([]T, 0, 64)
		}

		for _, tok := range cfg.seed {
			if tok != sentinels.Begin && tok != sentinels.End {
				if cfg.validator != nil {
					history = append(history, tok)
				}
				if !yield(tok, nil) {
					return
				}
			}
		}

		done := ctx.Done()
		for {
			if done != nil {
				select {
				case <-done:
					var zero T
					yield(zero, ctx.Err())
					return
				default:
				}
			}

			choices, err := walk.Choices()
			if err != nil {
				var zero T
				yield(zero, err)
				return
			}
			idx := pickChoice(choices, cfg.rng)
			next := choices[idx].Token
			if next == sentinels.End {
				return
			}
			if cfg.validator != nil {
				history = append(history, next)
				if !cfg.validator(history) {
					var zero T
					yield(zero, fmt.Errorf("barkov: n-gram failed validation: %w", ErrSentenceFailedValidation))
					return
				}
			}
			if !yield(next, nil) {
				return
			}
			walk.Advance(idx)
		}
	}
}
