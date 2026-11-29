package barkov_test

import (
	"context"
	"errors"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/soumitradev/barkov/v2"
)

func stringCompileCfg(minOrder, maxOrder int, minSupport uint32) barkov.CompileConfig[string] {
	return barkov.CompileConfig[string]{
		MinStateSize: minOrder,
		MaxStateSize: maxOrder,
		MinSupport:   minSupport,
		Sentinels:    barkov.Sentinels[string]{Begin: barkov.BEGIN, End: barkov.END},
		Key:          func(s []string) string { return strings.Join(s, barkov.SEP) },
	}
}

func TestCompileStringCorpusEndToEnd(t *testing.T) {
	corpus := [][]string{
		{"the", "quick", "brown", "fox"},
		{"the", "quick", "red", "fox"},
		{"the", "lazy", "dog"},
	}

	c := barkov.Compile(corpus, stringCompileCfg(0, 2, 0))
	for range 30 {
		out, err := barkov.Gen(context.Background(), c)
		if err != nil {
			t.Fatalf("Gen: %v", err)
		}
		if len(out) == 0 {
			t.Fatal("Gen returned empty output")
		}
		for _, w := range out {
			if !slices.ContainsFunc(corpus, func(s []string) bool { return slices.Contains(s, w) }) {
				t.Errorf("generated %q not in corpus", w)
			}
		}
	}
}

func TestCompileSeededGeneration(t *testing.T) {
	corpus := [][]string{
		{"the", "quick", "brown", "fox"},
		{"the", "lazy", "dog"},
	}

	c := barkov.Compile(corpus, stringCompileCfg(0, 2, 0))

	out, err := barkov.Gen(context.Background(), c, barkov.WithSeed([]string{"the", "quick"}))
	if err != nil {
		t.Fatalf("Gen seeded: %v", err)
	}
	want := []string{"the", "quick", "brown", "fox"}
	if !slices.Equal(out, want) {
		t.Errorf("Gen seeded = %v, want %v", out, want)
	}

	if _, err := barkov.Gen(context.Background(), c, barkov.WithSeed([]string{"nope"})); !errors.Is(err, barkov.ErrStateNotFound) {
		t.Errorf("unseen seed: got %v, want ErrStateNotFound", err)
	}
}

func TestCompileEmptyCorpusReturnsNotFound(t *testing.T) {
	c := barkov.Compile([][]string{}, stringCompileCfg(0, 2, 0))
	if _, err := barkov.Gen(context.Background(), c); !errors.Is(err, barkov.ErrStateNotFound) {
		t.Errorf("empty corpus Gen: got %v, want ErrStateNotFound", err)
	}
}

func TestCompileBackoffToMinStateSize(t *testing.T) {
	corpus := [][]string{
		{"the", "quick", "brown", "fox"},
		{"a", "slow", "brown", "dog"},
	}

	c := barkov.Compile(corpus, stringCompileCfg(1, 3, 1))
	// Never seen as a 3-gram or 2-gram; only "brown" exists at order 1.
	walk, err := c.Start([]string{"fox", "the", "brown"})
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	choices, err := walk.Choices()
	if err != nil {
		t.Fatalf("Choices: %v", err)
	}
	if len(choices) != 2 || choices[0].Token != "fox" || choices[1].Token != "dog" {
		t.Errorf("Choices = %v, want [fox, dog]", choices)
	}
}

func TestCompileRespectsMinSupport(t *testing.T) {
	corpus := [][]string{
		{"alpha", "beta", "rare"},
		{"gamma", "beta", "common"},
		{"delta", "beta", "common"},
		{"epsilon", "beta", "common"},
	}

	c := barkov.Compile(corpus, stringCompileCfg(1, 2, 2))
	// Order 2 ("alpha", "beta") has support 1 (< 2) and backs off to order 1 ("beta").
	// "rare" has support 1 (< 2) so its dead-end edge is pruned; only "common" survives.
	walk, err := c.Start([]string{"alpha", "beta"})
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	choices, err := walk.Choices()
	if err != nil {
		t.Fatalf("Choices: %v", err)
	}
	if len(choices) != 1 || choices[0].Token != "common" || choices[0].CumWeight != 3 {
		t.Errorf("Choices = %v, want [common(3)] after backing off and pruning dead end", choices)
	}
}

func TestCompilePrunesDeadEndsSoWalksNeverFailMidway(t *testing.T) {
	corpus := [][]string{
		{"the", "quick", "deadend"},
		{"the", "quick", "alive"},
		{"a", "slow", "alive"},
	}

	c := barkov.Compile(corpus, stringCompileCfg(1, 2, 2))
	rng := rand.New(rand.NewPCG(1, 2))
	for i := range 200 {
		out, err := barkov.Gen(context.Background(), c, barkov.WithRNG[string](rng))
		if err != nil {
			t.Fatalf("walk %d failed mid-way: %v", i, err)
		}
		if !slices.Equal(out, []string{"the", "quick", "alive"}) {
			t.Fatalf("walk %d = %v, want [the quick alive]", i, out)
		}
	}
}

func TestCompileDistinguishesInsufficientSupportFromNotFound(t *testing.T) {
	corpus := [][]string{
		{"one", "two", "three"},
	}
	c := barkov.Compile(corpus, stringCompileCfg(1, 2, 3))

	if _, err := c.Start(nil); !errors.Is(err, barkov.ErrInsufficientSupport) {
		t.Errorf("unseeded low-support model: got %v, want ErrInsufficientSupport", err)
	}
	if _, err := c.Start([]string{"one", "two"}); !errors.Is(err, barkov.ErrInsufficientSupport) {
		t.Errorf("seen low-support state: got %v, want ErrInsufficientSupport", err)
	}
	if _, err := c.Start([]string{"ghost", "phantom"}); !errors.Is(err, barkov.ErrStateNotFound) {
		t.Errorf("unseen state: got %v, want ErrStateNotFound", err)
	}
}

func TestCompiledChoicesAtExactOrder(t *testing.T) {
	corpus := [][]string{
		{"a", "b", "c"},
		{"w", "c"},
		{"x", "b", "d"},
		{"y", "b", "d"},
	}
	c := barkov.Compile(corpus, stringCompileCfg(1, 2, 2))

	// Exact order-2 state "a b" exists but has support 1 (< 2): must not back off to "b"
	if _, err := c.ChoicesAt([]string{"a", "b"}); !errors.Is(err, barkov.ErrInsufficientSupport) {
		t.Errorf("ChoicesAt(a, b) = %v, want ErrInsufficientSupport", err)
	}
	// Exact order-1 state "b" has support 3: returns its edges directly
	edges, err := c.ChoicesAt([]string{"b"})
	if err != nil {
		t.Fatalf("ChoicesAt(b): %v", err)
	}
	if len(edges) != 2 || edges[len(edges)-1].CumWeight != 3 {
		t.Errorf("ChoicesAt(b) = %v, want 2 edges summing to 3", edges)
	}
	// Unseen state returns ErrStateNotFound
	if _, err := c.ChoicesAt([]string{"z", "b"}); !errors.Is(err, barkov.ErrStateNotFound) {
		t.Errorf("ChoicesAt(z, b) = %v, want ErrStateNotFound", err)
	}
}

func TestCompiledBackoffWalkOrderAndBackoff(t *testing.T) {
	corpus := [][]string{
		{"the", "quick", "brown", "fox"},
		{"a", "quick", "red", "dog"},
		{"some", "brown", "cat"},
	}
	c := barkov.Compile(corpus, stringCompileCfg(1, 3, 1))

	walk, err := c.Start([]string{"the", "quick", "brown"})
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	bw, ok := walk.(barkov.BackoffWalk[string])
	if !ok {
		t.Fatalf("CompiledChain walk does not implement BackoffWalk")
	}
	if bw.Order() != 3 {
		t.Fatalf("initial Order() = %d, want 3", bw.Order())
	}
	choices3, _ := bw.Choices()
	if len(choices3) != 1 || choices3[0].Token != "fox" {
		t.Fatalf("order-3 choices = %v, want [fox]", choices3)
	}

	// Step down to order 2 ("quick brown") then order 1 ("brown")
	if !bw.Backoff() || bw.Order() != 2 {
		t.Fatalf("first Backoff() -> order %d, want 2", bw.Order())
	}
	if !bw.Backoff() || bw.Order() != 1 {
		t.Fatalf("second Backoff() -> order %d, want 1", bw.Order())
	}
	choices1, _ := bw.Choices()
	if len(choices1) != 2 {
		t.Fatalf("order-1 choices for 'brown' = %v, want 2 (fox, cat)", choices1)
	}
	// No shorter order below MinStateSize=1
	if bw.Backoff() {
		t.Fatal("Backoff() returned true below MinStateSize")
	}
}

func TestWeightedTrainingAppliesWeightsWithoutInflatingSupport(t *testing.T) {
	corpus := [][]string{
		{"alpha", "beta", "boosted"},
		{"gamma", "beta", "normal"},
		{"delta", "beta", "ignored"},
		{"x", "boosted"},
		{"y", "normal"},
	}
	weights := []uint32{10, 1, 0, 1, 1}

	cfg := stringCompileCfg(1, 2, 2)
	cfg.Weight = func(i int) uint32 { return weights[i] }
	c := barkov.Compile(corpus, cfg)

	// "alpha beta" appeared once with weight 10, so support is still 1 (< MinSupport=2)
	// and it must back off to "beta" (support 2: "boosted" weight 10, "normal" weight 1).
	walk, err := c.Start([]string{"alpha", "beta"})
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	choices, err := walk.Choices()
	if err != nil {
		t.Fatalf("Choices: %v", err)
	}

	got := make(map[string]uint32, len(choices))
	var prev uint32
	for _, edge := range choices {
		got[edge.Token] = edge.CumWeight - prev
		prev = edge.CumWeight
	}
	if got["boosted"] != 10 || got["normal"] != 1 || len(got) != 2 {
		t.Errorf("weighted choices = %v, want boosted=10 normal=1 (ignored omitted)", got)
	}

	// Same Weight callback on plain Chain.Build.
	ch := barkov.NewChain(barkov.ChainConfig[string]{
		StateSize: 1,
		Sentinels: barkov.Sentinels[string]{Begin: barkov.BEGIN, End: barkov.END},
		Key:       func(s []string) string { return strings.Join(s, barkov.SEP) },
		Weight:    func(i int) uint32 { return weights[i] },
	}).Build(corpus)
	if ch.Model["beta"]["boosted"] != 10 || ch.Model["beta"]["normal"] != 1 || ch.Model["beta"]["ignored"] != 0 {
		t.Errorf("Chain weighted Model[beta] = %v, want boosted=10 normal=1", ch.Model["beta"])
	}
}

func TestCompileWithRNGIsReproducibleAcrossRebuilds(t *testing.T) {
	corpus := [][]string{
		{"the", "quick", "brown", "fox"},
		{"the", "quick", "red", "fox"},
		{"the", "lazy", "brown", "dog"},
		{"the", "lazy", "red", "cat"},
		{"a", "fast", "fox", "jumps"},
	}

	c1 := barkov.Compile(corpus, stringCompileCfg(1, 3, 1))
	c2 := barkov.Compile(corpus, stringCompileCfg(1, 3, 1))

	r1 := rand.New(rand.NewPCG(42, 99))
	r2 := rand.New(rand.NewPCG(42, 99))
	for i := range 25 {
		got1, err := barkov.Gen(context.Background(), c1, barkov.WithRNG[string](r1))
		if err != nil {
			t.Fatalf("Gen c1[%d]: %v", i, err)
		}
		got2, err := barkov.Gen(context.Background(), c2, barkov.WithRNG[string](r2))
		if err != nil {
			t.Fatalf("Gen c2[%d]: %v", i, err)
		}
		if !slices.Equal(got1, got2) {
			t.Fatalf("iter %d: c1=%v != c2=%v (edge order or RNG not deterministic)", i, got1, got2)
		}
	}

	// Parallel generation with WithRNG must remain race-free.
	rPar := rand.New(rand.NewPCG(7, 8))
	if _, err := barkov.Gen(context.Background(), c1, barkov.WithParallelism[string](4), barkov.WithRNG[string](rPar)); err != nil {
		t.Fatalf("parallel Gen with RNG: %v", err)
	}
}
