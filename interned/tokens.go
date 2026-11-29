package interned

import (
	"encoding/binary"

	"github.com/soumitradev/barkov/v2"
)

type TokenID uint32

// Reserved IDs
const BEGIN_TOKEN TokenID = 0
const END_TOKEN TokenID = 1

// Vocabulary for interned tokens, tokens acts like a map from ID to str
type Vocabulary struct {
	ids    map[string]TokenID
	tokens []string
}

func NewVocabulary() *Vocabulary {
	return &Vocabulary{
		ids:    make(map[string]TokenID),
		tokens: []string{barkov.BEGIN, barkov.END},
	}
}

func (v *Vocabulary) Intern(word string) TokenID {
	if res, ok := v.ids[word]; !ok {
		new := TokenID(len(v.tokens))
		v.ids[word] = new
		v.tokens = append(v.tokens, word)
		return new
	} else {
		return res
	}
}

func (v *Vocabulary) ID(word string) (TokenID, bool) {
	id, ok := v.ids[word]
	return id, ok
}

func (v *Vocabulary) Word(id TokenID) (string, bool) {
	if int(id) >= len(v.tokens) {
		return "", false
	}
	return v.tokens[id], true
}

func (v *Vocabulary) InternCorpus(corpus [][]string) [][]TokenID {
	res := make([][]TokenID, len(corpus))
	for i, run := range corpus {
		line := make([]TokenID, len(run))
		for j, word := range run {
			line[j] = v.Intern(word)
		}
		res[i] = line
	}
	return res
}

func Build(stateSize int, corpus [][]TokenID) *barkov.CompiledChain[TokenID] {
	return barkov.Compile(corpus, barkov.CompileConfig[TokenID]{
		MaxStateSize: stateSize,
		Sentinels:    barkov.Sentinels[TokenID]{Begin: BEGIN_TOKEN, End: END_TOKEN},
		Hash:         HashKey,
	})
}

// PackedKey packs token IDs into a string key for Chain or LoadCompiled
func PackedKey(state []TokenID) string {
	buf := make([]byte, 0, 4*len(state))
	for _, id := range state {
		buf = binary.LittleEndian.AppendUint32(buf, uint32(id))
	}
	return string(buf)
}

// HashKey hashes token IDs directly with zero allocations, matching FNV-1a(PackedKey)
func HashKey(state []TokenID) uint64 {
	const (
		offset64 = 14695981039346656037
		prime64  = 1099511628211
	)
	h := uint64(offset64)
	for _, id := range state {
		v := uint32(id)
		h ^= uint64(byte(v))
		h *= prime64
		h ^= uint64(byte(v >> 8))
		h *= prime64
		h ^= uint64(byte(v >> 16))
		h *= prime64
		h ^= uint64(byte(v >> 24))
		h *= prime64
	}
	return h
}
