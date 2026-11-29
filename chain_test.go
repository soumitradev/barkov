package barkov

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

func TestChainBuildRaw(t *testing.T) {
	cfg := ChainConfig[string]{
		StateSize: 2,
		Sentinels: Sentinels[string]{Begin: BEGIN, End: END},
		Key:       JoinKey,
	}
	chain := NewChain(cfg)

	corpus := [][]string{
		{"the", "quick", "brown", "fox"},
		{"the", "lazy", "dog"},
	}
	chain.Build(corpus)

	// Verify model has expected states
	beginState := JoinKey([]string{BEGIN, BEGIN})
	if _, ok := chain.Model[beginState]; !ok {
		t.Errorf("expected begin state %q in model", beginState)
	}

	// "the" should follow the begin state twice (both sentences start with "the")
	if chain.Model[beginState]["the"] != 2 {
		t.Errorf("expected 'the' count of 2 after begin state, got %d", chain.Model[beginState]["the"])
	}

	// "the quick" should lead to "brown"
	theQuickState := JoinKey([]string{"the", "quick"})
	if chain.Model[theQuickState]["brown"] != 1 {
		t.Errorf("expected 'brown' after 'the quick'")
	}
}

func TestChainStartAndChoices(t *testing.T) {
	cfg := ChainConfig[string]{
		StateSize: 2,
		Sentinels: Sentinels[string]{Begin: BEGIN, End: END},
		Key:       JoinKey,
	}
	chain := NewChain(cfg)
	corpus := [][]string{{"a", "b", "c"}}
	chain.Build(corpus)

	// Valid state should expose its outgoing choices
	walk, err := chain.Start([]string{"a", "b"})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	choices, err := walk.Choices()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(choices) != 1 || choices[0].Token != "c" {
		t.Errorf("expected single choice 'c', got %v", choices)
	}

	// Invalid state should return wrapped ErrStateNotFound
	badWalk, err := chain.Start([]string{"nonexistent"})
	if err == nil {
		_, err = badWalk.Choices()
	}
	if err == nil {
		t.Fatal("expected error for nonexistent state")
	}
	if !errors.Is(err, ErrStateNotFound) {
		t.Errorf("expected ErrStateNotFound, got %v", err)
	}
	// Error message should contain the state
	if !strings.Contains(err.Error(), "nonexistent") {
		t.Errorf("error message should contain the state, got: %s", err.Error())
	}
}

func TestChainWithIntTokens(t *testing.T) {
	// Test that the generic chain works with non-string token types
	cfg := ChainConfig[int]{
		StateSize: 2,
		Sentinels: Sentinels[int]{Begin: -1, End: -2},
		Key:       intKey,
	}
	chain := NewChain(cfg)

	corpus := [][]int{
		{1, 2, 3},
		{1, 2, 4},
	}
	chain.Build(corpus)

	// Verify model was built
	if len(chain.Model) == 0 {
		t.Error("expected non-empty model")
	}
}

// intKey formats states like "[1 2]", which is distinct for distinct int slices
func intKey(state []int) string {
	return fmt.Sprint(state)
}

func TestJoinKeyDistinguishesStates(t *testing.T) {
	states := [][]string{
		{"a", "b"},
		{"ab", ""},
		{"", "ab"},
		{BEGIN, "a"},
		{BEGIN, BEGIN},
	}
	seen := make(map[string][]string)
	for _, state := range states {
		key := JoinKey(state)
		if prev, ok := seen[key]; ok {
			t.Errorf("%v and %v share key %q", prev, state, key)
		}
		seen[key] = state
	}
}

func TestChainWithRNGIsReproducibleAcrossRebuilds(t *testing.T) {
	corpus := [][]string{
		{"a", "b", "c", "d"},
		{"a", "b", "e", "f"},
		{"a", "g", "h", "i"},
		{"b", "c", "e", "g"},
		{"b", "d", "f", "h"},
		{"c", "a", "b", "d"},
	}

	c1 := InitChain(1).Build(corpus)
	c2 := InitChain(1).Build(corpus)

	r1 := rand.New(rand.NewPCG(42, 99))
	r2 := rand.New(rand.NewPCG(42, 99))
	r3 := rand.New(rand.NewPCG(42, 99))

	for i := range 50 {
		got1, err := Gen(context.Background(), c1, WithRNG[string](r1))
		if err != nil {
			t.Fatalf("c1 gen %d: %v", i, err)
		}
		gotSame, err := Gen(context.Background(), c1, WithRNG[string](r2))
		if err != nil {
			t.Fatalf("c1 repeat gen %d: %v", i, err)
		}
		got2, err := Gen(context.Background(), c2, WithRNG[string](r3))
		if err != nil {
			t.Fatalf("c2 gen %d: %v", i, err)
		}
		if !slices.Equal(got1, gotSame) {
			t.Fatalf("gen %d on same chain diverged: %v vs %v", i, got1, gotSame)
		}
		if !slices.Equal(got1, got2) {
			t.Fatalf("gen %d across rebuilds diverged: %v vs %v", i, got1, got2)
		}
	}
}
