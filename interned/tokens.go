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

type Chain struct {
	*barkov.CompiledChain[TokenID]
}

func Build(stateSize int, corpus [][]TokenID) *barkov.CompiledChain[TokenID] {
	return barkov.Compile(corpus, barkov.CompileConfig[TokenID]{
		StateSize: stateSize,
		Sentinels: barkov.Sentinels[TokenID]{Begin: BEGIN_TOKEN, End: END_TOKEN},
		Key:       packedKey,
	})
}

// Just a way to pack tokenIDs into string
func packedKey(state []TokenID) string {
	buf := make([]byte, 0, 4*len(state))
	for _, id := range state {
		buf = binary.LittleEndian.AppendUint32(buf, uint32(id))
	}
	return string(buf)
}
