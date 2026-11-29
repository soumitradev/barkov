package barkov

import (
	"context"
	"errors"
	"iter"
	"math/rand/v2"
	"sync"
)

// genThreaded fans out parallel attempts and returns the first success
func genThreaded[T comparable](
	ctx context.Context,
	chain Transitioner[T],
	cfg genConfig[T],
) ([]T, error) {
	type result struct {
		tokens []T
		err    error
	}

	workerCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	resultCh := make(chan result, cfg.parallelism)
	var wg sync.WaitGroup

	for range cfg.parallelism {
		workerCfg := genConfig[T]{
			seed:      cfg.seed,
			validator: cfg.validator,
		}
		if cfg.rng != nil {
			workerCfg.rng = rand.New(rand.NewPCG(cfg.rng.Uint64(), cfg.rng.Uint64()))
		}
		wg.Go(func() {
			tokens, err := genSingle(workerCtx, chain, workerCfg)
			select {
			case resultCh <- result{tokens: tokens, err: err}:
			case <-workerCtx.Done():
			}
		})
	}

	go func() {
		wg.Wait()
		close(resultCh)
	}()

	var lastErr error
	for res := range resultCh {
		if res.err != nil {
			lastErr = res.err
			if errors.Is(res.err, ErrStateNotFound) {
				cancel()
			}
			continue
		}
		cancel()
		return res.tokens, nil
	}
	return nil, lastErr
}

func genIterThreaded[T comparable](
	ctx context.Context,
	chain Transitioner[T],
	cfg genConfig[T],
) iter.Seq2[T, error] {
	return func(yield func(T, error) bool) {
		tokens, err := genThreaded(ctx, chain, cfg)
		if err != nil {
			var zero T
			yield(zero, err)
			return
		}
		for _, tok := range tokens {
			if !yield(tok, nil) {
				return
			}
		}
	}
}
