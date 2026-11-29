package interned_test

import (
	"bytes"
	"context"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/soumitradev/barkov/v2"
	"github.com/soumitradev/barkov/v2/interned"
)

func TestVocabularyAndChainSaveLoad(t *testing.T) {
	corpus := [][]string{
		{"the", "quick", "brown", "fox"},
		{"the", "lazy", "dog"},
		{"quick", "brown", "dog"},
	}

	vocab := interned.NewVocabulary()
	ids := vocab.InternCorpus(corpus)
	chain := interned.Build(2, ids)

	var vocabBuf, chainBuf bytes.Buffer
	if err := vocab.Save(&vocabBuf); err != nil {
		t.Fatalf("vocab.Save: %v", err)
	}
	if err := chain.Save(&chainBuf); err != nil {
		t.Fatalf("chain.Save: %v", err)
	}

	loadedVocab, err := interned.LoadVocabulary(&vocabBuf)
	if err != nil {
		t.Fatalf("LoadVocabulary: %v", err)
	}
	loadedChain, err := barkov.LoadCompiled[interned.TokenID](&chainBuf, interned.PackedKey)
	if err != nil {
		t.Fatalf("LoadCompiled: %v", err)
	}

	for _, word := range []string{"the", "quick", "brown", "fox", "lazy", "dog"} {
		wantID, _ := vocab.ID(word)
		gotID, ok := loadedVocab.ID(word)
		if !ok || gotID != wantID {
			t.Fatalf("ID(%q) = (%d, %v), want (%d, true)", word, gotID, ok, wantID)
		}
		gotWord, ok := loadedVocab.Word(gotID)
		if !ok || gotWord != word {
			t.Fatalf("Word(%d) = (%q, %v), want (%q, true)", gotID, gotWord, ok, word)
		}
	}

	// Interning a new word after load should continue from the existing max ID
	newID := loadedVocab.Intern("cat")
	if got, ok := loadedVocab.Word(newID); !ok || got != "cat" {
		t.Fatalf("Word(newID) = (%q, %v), want (\"cat\", true)", got, ok)
	}

	r1 := rand.New(rand.NewPCG(11, 22))
	r2 := rand.New(rand.NewPCG(11, 22))
	for i := range 30 {
		want, err := barkov.Gen(context.Background(), chain, barkov.WithRNG[interned.TokenID](r1))
		if err != nil {
			t.Fatalf("orig gen %d: %v", i, err)
		}
		got, err := barkov.Gen(context.Background(), loadedChain, barkov.WithRNG[interned.TokenID](r2))
		if err != nil {
			t.Fatalf("loaded gen %d: %v", i, err)
		}
		if !slices.Equal(want, got) {
			t.Fatalf("gen %d diverged: want %v, got %v", i, want, got)
		}
	}
}

func TestLoadVocabularyRejectsBadHeader(t *testing.T) {
	if _, err := interned.LoadVocabulary(bytes.NewReader([]byte("NOPE\x01"))); err == nil {
		t.Error("LoadVocabulary accepted invalid magic")
	}
	if _, err := interned.LoadVocabulary(bytes.NewReader([]byte("BKVC\x09"))); err == nil {
		t.Error("LoadVocabulary accepted unsupported version")
	}
}
