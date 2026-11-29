package barkov_test

import (
	"context"
	"errors"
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
	next, err := c.Move([]string{"fox", "the", "brown"})
	if err != nil {
		t.Fatalf("Move: %v", err)
	}
	if next != "fox" && next != "dog" {
		t.Errorf("Move = %q, want fox or dog", next)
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
	// Order 2 ("alpha", "beta") has support 1 (< 2) and leads only to "rare".
	// Order 1 ("beta") has support 4 (>= 2) and leads to "common" 3/4 of the time.
	sawCommon := false
	for range 40 {
		next, err := c.Move([]string{"alpha", "beta"})
		if err != nil {
			t.Fatalf("Move: %v", err)
		}
		if next == "common" {
			sawCommon = true
			break
		}
	}
	if !sawCommon {
		t.Fatal("Move never backed off past low-support order-2 state to order-1")
	}
}

func TestCompileDistinguishesInsufficientSupportFromNotFound(t *testing.T) {
	corpus := [][]string{
		{"one", "two", "three"},
	}
	c := barkov.Compile(corpus, stringCompileCfg(1, 2, 3))

	if _, err := c.Move([]string{"one", "two"}); !errors.Is(err, barkov.ErrInsufficientSupport) {
		t.Errorf("seen low-support state: got %v, want ErrInsufficientSupport", err)
	}
	if _, err := c.Move([]string{"ghost", "phantom"}); !errors.Is(err, barkov.ErrStateNotFound) {
		t.Errorf("unseen state: got %v, want ErrStateNotFound", err)
	}
}

func TestWeightedTrainingAppliesWeightsWithoutInflatingSupport(t *testing.T) {
	corpus := [][]string{
		{"alpha", "beta", "boosted"},
		{"gamma", "beta", "normal"},
		{"delta", "beta", "ignored"},
	}
	weights := []uint32{10, 1, 0}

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
