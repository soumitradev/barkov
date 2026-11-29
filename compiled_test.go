package barkov_test

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/soumitradev/barkov/v2"
)

func stringCompileCfg(stateSize int) barkov.CompileConfig[string] {
	return barkov.CompileConfig[string]{
		StateSize: stateSize,
		Sentinels: barkov.Sentinels[string]{Begin: barkov.BEGIN, End: barkov.END},
		Key:       func(s []string) string { return strings.Join(s, barkov.SEP) },
	}
}

func TestCompileStringCorpusEndToEnd(t *testing.T) {
	corpus := [][]string{
		{"the", "quick", "brown", "fox"},
		{"the", "quick", "red", "fox"},
		{"the", "lazy", "dog"},
	}

	c := barkov.Compile(corpus, stringCompileCfg(2))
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

	c := barkov.Compile(corpus, stringCompileCfg(2))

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
	c := barkov.Compile([][]string{}, stringCompileCfg(2))
	if _, err := barkov.Gen(context.Background(), c); !errors.Is(err, barkov.ErrStateNotFound) {
		t.Errorf("empty corpus Gen: got %v, want ErrStateNotFound", err)
	}
}
