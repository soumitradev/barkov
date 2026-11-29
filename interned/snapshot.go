package interned

import (
	"encoding/gob"
	"fmt"
	"io"
)

const vocabSnapshotVersion byte = 1

var vocabMagic = [4]byte{'B', 'K', 'V', 'C'}

type vocabSnapshot struct {
	Tokens []string
}

// Save writes the vocabulary to w
func (v *Vocabulary) Save(w io.Writer) error {
	header := [5]byte{vocabMagic[0], vocabMagic[1], vocabMagic[2], vocabMagic[3], vocabSnapshotVersion}
	if _, err := w.Write(header[:]); err != nil {
		return fmt.Errorf("barkov/interned: write vocabulary header: %w", err)
	}
	if err := gob.NewEncoder(w).Encode(&vocabSnapshot{Tokens: v.tokens}); err != nil {
		return fmt.Errorf("barkov/interned: encode vocabulary: %w", err)
	}
	return nil
}

// LoadVocabulary reads a Vocabulary snapshot from r
func LoadVocabulary(r io.Reader) (*Vocabulary, error) {
	var header [5]byte
	if _, err := io.ReadFull(r, header[:]); err != nil {
		return nil, fmt.Errorf("barkov/interned: read vocabulary header: %w", err)
	}
	if [4]byte(header[:4]) != vocabMagic {
		return nil, fmt.Errorf("barkov/interned: invalid vocabulary snapshot header")
	}
	if header[4] != vocabSnapshotVersion {
		return nil, fmt.Errorf("barkov/interned: unsupported vocabulary snapshot version %d", header[4])
	}
	var snap vocabSnapshot
	if err := gob.NewDecoder(r).Decode(&snap); err != nil {
		return nil, fmt.Errorf("barkov/interned: decode vocabulary: %w", err)
	}
	if len(snap.Tokens) < 2 {
		return nil, fmt.Errorf("barkov/interned: corrupt vocabulary snapshot: missing reserved tokens")
	}
	ids := make(map[string]TokenID, len(snap.Tokens)-2)
	for i := 2; i < len(snap.Tokens); i++ {
		ids[snap.Tokens[i]] = TokenID(i)
	}
	return &Vocabulary{
		ids:    ids,
		tokens: snap.Tokens,
	}, nil
}
