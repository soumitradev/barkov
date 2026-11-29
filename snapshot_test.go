package barkov

import (
	"bytes"
	"context"
	"errors"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestChainSaveLoadRoundTrip(t *testing.T) {
	corpus := [][]string{
		{"a", "b", "c", "d"},
		{"a", "b", "e", "f"},
		{"a", "g", "h", "i"},
		{"b", "c", "e", "g"},
	}
	orig := InitChain(1).Build(corpus)

	var buf bytes.Buffer
	if err := orig.Save(&buf); err != nil {
		t.Fatalf("Save: %v", err)
	}
	loaded, err := LoadChain[string](&buf, JoinKey)
	if err != nil {
		t.Fatalf("LoadChain: %v", err)
	}

	r1 := rand.New(rand.NewPCG(7, 13))
	r2 := rand.New(rand.NewPCG(7, 13))
	for i := range 50 {
		want, err := Gen(context.Background(), orig, WithRNG[string](r1))
		if err != nil {
			t.Fatalf("orig gen %d: %v", i, err)
		}
		got, err := Gen(context.Background(), loaded, WithRNG[string](r2))
		if err != nil {
			t.Fatalf("loaded gen %d: %v", i, err)
		}
		if !slices.Equal(want, got) {
			t.Fatalf("gen %d diverged after Save/Load: want %v, got %v", i, want, got)
		}
	}
}

func TestChainSaveLoadEmptyAndGenericInt(t *testing.T) {
	cfg := ChainConfig[int]{
		StateSize: 2,
		Sentinels: Sentinels[int]{Begin: -1, End: -2},
		Key:       intKey,
	}
	empty := NewChain(cfg)

	var buf bytes.Buffer
	if err := empty.Save(&buf); err != nil {
		t.Fatalf("Save empty: %v", err)
	}
	loaded, err := LoadChain[int](&buf, intKey)
	if err != nil {
		t.Fatalf("LoadChain empty: %v", err)
	}

	// Loaded empty chain should still accept Build without panicking
	loaded.Build([][]int{{1, 2, 3}})
	got, err := Gen(context.Background(), loaded)
	if err != nil {
		t.Fatalf("Gen after Build on loaded empty chain: %v", err)
	}
	if !slices.Equal(got, []int{1, 2, 3}) {
		t.Fatalf("got %v, want [1 2 3]", got)
	}
}

func TestCompiledChainSaveLoadRoundTrip(t *testing.T) {
	corpus := [][]int{
		{1, 2, 3, 4},
		{1, 2, 5, 6},
		{1, 7, 8, 9},
		{2, 3, 5, 7},
		{1, 2, 3, 4},
	}
	orig := Compile(corpus, CompileConfig[int]{
		MinStateSize: 1,
		MaxStateSize: 2,
		MinSupport:   2,
		Sentinels:    Sentinels[int]{Begin: -1, End: -2},
		Key:          intKey,
		Weight: func(i int) uint32 {
			if i == 0 {
				return 5
			}
			return 1
		},
	})

	var buf bytes.Buffer
	if err := orig.Save(&buf); err != nil {
		t.Fatalf("Save: %v", err)
	}
	loaded, err := LoadCompiled[int](&buf, intKey)
	if err != nil {
		t.Fatalf("LoadCompiled: %v", err)
	}

	r1 := rand.New(rand.NewPCG(99, 101))
	r2 := rand.New(rand.NewPCG(99, 101))
	for i := range 50 {
		want, err := Gen(context.Background(), orig, WithRNG[int](r1))
		if err != nil {
			t.Fatalf("orig gen %d: %v", i, err)
		}
		got, err := Gen(context.Background(), loaded, WithRNG[int](r2))
		if err != nil {
			t.Fatalf("loaded gen %d: %v", i, err)
		}
		if !slices.Equal(want, got) {
			t.Fatalf("gen %d diverged after Save/Load: want %v, got %v", i, want, got)
		}
	}

	// Seeded lookup and error classification should also match
	if _, err := loaded.Start([]int{999}); !errors.Is(err, ErrStateNotFound) {
		t.Fatalf("unseen seed err = %v, want ErrStateNotFound", err)
	}
	if _, err := loaded.Start([]int{7, 8}); !errors.Is(err, ErrInsufficientSupport) {
		t.Fatalf("low-support seed err = %v, want ErrInsufficientSupport", err)
	}
}

func TestCompiledChainSaveLoadEmpty(t *testing.T) {
	orig := Compile([][]string(nil), CompileConfig[string]{
		MaxStateSize: 2,
		Sentinels:    Sentinels[string]{Begin: BEGIN, End: END},
		Key:          JoinKey,
	})
	var buf bytes.Buffer
	if err := orig.Save(&buf); err != nil {
		t.Fatalf("Save empty compiled: %v", err)
	}
	loaded, err := LoadCompiled[string](&buf, JoinKey)
	if err != nil {
		t.Fatalf("LoadCompiled empty: %v", err)
	}
	if _, err := loaded.Start(nil); !errors.Is(err, ErrStateNotFound) {
		t.Fatalf("Start on empty loaded compiled chain = %v, want ErrStateNotFound", err)
	}
}

func TestSnapshotRejectsInvalidInputs(t *testing.T) {
	chain := InitChain(1).Build([][]string{{"a", "b"}})
	var chainBytes bytes.Buffer
	if err := chain.Save(&chainBytes); err != nil {
		t.Fatalf("Save chain: %v", err)
	}

	// Cross-type magic mismatch
	if _, err := LoadCompiled[string](bytes.NewReader(chainBytes.Bytes()), JoinKey); err == nil {
		t.Error("LoadCompiled accepted a Chain snapshot")
	}

	// Unsupported version byte
	badVer := slices.Clone(chainBytes.Bytes())
	badVer[4] = 99
	if _, err := LoadChain[string](bytes.NewReader(badVer), JoinKey); err == nil {
		t.Error("LoadChain accepted unsupported version")
	}

	// Truncated payload
	if _, err := LoadChain[string](bytes.NewReader(chainBytes.Bytes()[:8]), JoinKey); err == nil {
		t.Error("LoadChain accepted truncated snapshot")
	}

	// Nil key function
	if _, err := LoadChain[string](bytes.NewReader(chainBytes.Bytes()), nil); err == nil {
		t.Error("LoadChain accepted nil key")
	}
	if _, err := LoadCompiled[string](bytes.NewReader(chainBytes.Bytes()), nil); err == nil {
		t.Error("LoadCompiled accepted nil key")
	}
}
