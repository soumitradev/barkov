package barkov

import "slices"

// CompileConfig configures Compile
type CompileConfig[T comparable] struct {
	Sentinels Sentinels[T]
	Key       func(state []T) string
	// Hash hashes a state directly without allocating a string; if nil, Key is hashed
	Hash         func(state []T) uint64
	MinStateSize int
	MaxStateSize int
	MinSupport   uint32
	// Weight returns the weight for corpus[i]; nil defaults to 1
	Weight func(i int) uint32
}

type edgeCount struct {
	count uint32
	next  stateID
}

const (
	followerEmpty uint8 = iota
	followerSingle
	followerMulti
)

// singleFollower keeps the common 1-follower case inline without any map or
// slice pointers in the dense per-state array
type singleFollower[T comparable] struct {
	mode  uint8
	token T
	edge  edgeCount
}

type multiFollowers[T comparable] struct {
	counts map[T]edgeCount
	order  []T
}

type stateEntry struct {
	Hash uint64
	ID   stateID
}

type transitionTable[T comparable] struct {
	ids        map[uint64]stateID
	single     []singleFollower[T]
	multi      map[stateID]*multiFollowers[T]
	support    []uint32
	backoff    []stateID
	stateOrder []uint16
	hash       func([]T) uint64
}

func stateHasher[T comparable](cfg CompileConfig[T]) func([]T) uint64 {
	if cfg.Hash != nil {
		return cfg.Hash
	}
	return func(state []T) uint64 { return hashStateKey(cfg.Key(state)) }
}

func hashStateKey(s string) uint64 {
	const (
		offset64 = 14695981039346656037
		prime64  = 1099511628211
	)
	h := uint64(offset64)
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= prime64
	}
	return h
}

func (t *transitionTable[T]) intern(window []T) stateID {
	key := t.hash(window)
	if id, ok := t.ids[key]; ok {
		return id
	}
	id := stateID(len(t.single))
	t.ids[key] = id
	t.single = append(t.single, singleFollower[T]{})
	t.support = append(t.support, 0)
	t.backoff = append(t.backoff, deadState)
	t.stateOrder = append(t.stateOrder, uint16(len(window)))
	return id
}

func (t *transitionTable[T]) record(from stateID, follow T, next stateID, weight uint32) {
	t.support[from]++
	f := &t.single[from]
	switch f.mode {
	case followerEmpty:
		f.mode = followerSingle
		f.token = follow
		f.edge = edgeCount{count: weight, next: next}
	case followerSingle:
		if f.token == follow {
			f.edge.count = addUint32Sat(f.edge.count, weight)
			f.edge.next = next
			return
		}
		// Promote to the sparse multi map on the 2nd distinct follower
		f.mode = followerMulti
		m := &multiFollowers[T]{
			counts: map[T]edgeCount{
				f.token: f.edge,
				follow:  {count: weight, next: next},
			},
			order: []T{f.token, follow},
		}
		t.multi[from] = m
	case followerMulti:
		m := t.multi[from]
		entry, exists := m.counts[follow]
		if !exists {
			m.order = append(m.order, follow)
		}
		entry.count = addUint32Sat(entry.count, weight)
		entry.next = next
		m.counts[follow] = entry
	}
}

func countTransitions[T comparable](corpus [][]T, cfg CompileConfig[T]) *transitionTable[T] {
	totalTokens := 0
	for _, run := range corpus {
		totalTokens += len(run)
	}
	table := &transitionTable[T]{
		ids:        make(map[uint64]stateID, totalTokens),
		single:     make([]singleFollower[T], 0, totalTokens),
		multi:      make(map[stateID]*multiFollowers[T]),
		support:    make([]uint32, 0, totalTokens),
		backoff:    make([]stateID, 0, totalTokens),
		stateOrder: make([]uint16, 0, totalTokens),
		hash:       stateHasher(cfg),
	}
	beginSeq := slices.Repeat([]T{cfg.Sentinels.Begin}, cfg.MaxStateSize)
	table.intern(beginSeq) // stateID 0

	for runIdx, run := range corpus {
		weight := uint32(1)
		if cfg.Weight != nil {
			weight = cfg.Weight(runIdx)
			if weight == 0 {
				continue
			}
		}

		for order := cfg.MinStateSize; order <= cfg.MaxStateSize; order++ {
			// Construct the padded run
			paddedRun := make([]T, 0, order+len(run)+1)
			paddedRun = append(paddedRun, beginSeq[:order]...)
			paddedRun = append(paddedRun, run...)
			paddedRun = append(paddedRun, cfg.Sentinels.End)

			for i := 0; i < len(run)+1; i++ {
				window := paddedRun[i : i+order]
				from := table.intern(window)
				if order > cfg.MinStateSize {
					table.backoff[from] = table.intern(window[1:])
				}
				follow := paddedRun[i+order]
				next := deadState
				if follow != cfg.Sentinels.End {
					if order < cfg.MaxStateSize {
						next = table.intern(paddedRun[i : i+order+1])
					} else {
						next = table.intern(paddedRun[i+1 : i+1+order])
					}
				}
				table.record(from, follow, next, weight)
			}
		}
	}
	return table
}

func resolveBackoff[T comparable](table *transitionTable[T], minSupport uint32) []stateID {
	resolved := make([]stateID, len(table.single))
	for id := range resolved {
		state := stateID(id)
		for state != deadState && table.support[state] < minSupport {
			state = table.backoff[state]
		}
		resolved[id] = state
	}
	for id := range table.single {
		f := &table.single[id]
		if f.mode == followerSingle && f.edge.next != deadState {
			f.edge.next = resolved[f.edge.next]
		}
	}
	for _, m := range table.multi {
		for token, entry := range m.counts {
			if entry.next != deadState {
				entry.next = resolved[entry.next]
				m.counts[token] = entry
			}
		}
	}
	return resolved
}

// pruneDeadEnds runs a reverse BFS from End and removes any transition that cannot reach End
// Returns distToEnd[id] (minimum steps to reach End, 0 = unreachable)
func pruneDeadEnds[T comparable](table *transitionTable[T], resolved []stateID, end T) []uint8 {
	numStates := len(table.single)
	distToEnd := make([]uint8, numStates)
	revEdges := make([][]stateID, numStates)
	queue := make([]stateID, 0, numStates)

	addEdge := func(state stateID, token T, next stateID) {
		if token == end {
			if distToEnd[state] == 0 {
				distToEnd[state] = 1
				queue = append(queue, state)
			}
		} else if next != deadState {
			revEdges[next] = append(revEdges[next], state)
		}
	}

	for id := range table.single {
		state := stateID(id)
		if resolved[state] != state {
			continue
		}
		f := &table.single[id]
		switch f.mode {
		case followerSingle:
			addEdge(state, f.token, f.edge.next)
		case followerMulti:
			for token, entry := range table.multi[state].counts {
				addEdge(state, token, entry.next)
			}
		}
	}

	for head := 0; head < len(queue); head++ {
		cur := queue[head]
		nextDist := distToEnd[cur]
		if nextDist < 255 {
			nextDist++
		}
		for _, prev := range revEdges[cur] {
			if distToEnd[prev] == 0 {
				distToEnd[prev] = nextDist
				queue = append(queue, prev)
			}
		}
	}

	// Drop edges that cannot reach End and keep follower order in sync
	for id := range table.single {
		state := stateID(id)
		f := &table.single[id]
		switch f.mode {
		case followerSingle:
			reachable := f.token == end || (f.edge.next != deadState && distToEnd[f.edge.next] > 0)
			if !reachable {
				f.mode = followerEmpty
			}
		case followerMulti:
			m := table.multi[state]
			kept := m.order[:0]
			for _, token := range m.order {
				entry := m.counts[token]
				reachable := token == end || (entry.next != deadState && distToEnd[entry.next] > 0)
				if reachable {
					kept = append(kept, token)
				} else {
					delete(m.counts, token)
				}
			}
			m.order = kept
		}
	}

	for id, target := range resolved {
		if target != deadState && distToEnd[target] == 0 {
			resolved[id] = deadState
		}
	}
	return distToEnd
}

func flattenEdges[T comparable](table *transitionTable[T]) ([]compiledNode, []Edge[T], []stateID) {
	nodes := make([]compiledNode, len(table.single))
	var edges []Edge[T]
	var nexts []stateID
	for id := range table.single {
		state := stateID(id)
		f := &table.single[id]
		edgeOffset := uint32(len(edges))
		switch f.mode {
		case followerSingle:
			edges = append(edges, Edge[T]{
				Token:     f.token,
				CumWeight: f.edge.count,
			})
			nexts = append(nexts, f.edge.next)
		case followerMulti:
			m := table.multi[state]
			var total uint32
			for _, token := range m.order {
				entry := m.counts[token]
				total = addUint32Sat(total, entry.count)
				edges = append(edges, Edge[T]{
					Token:     token,
					CumWeight: total,
				})
				nexts = append(nexts, entry.next)
			}
		}
		nodes[id] = compiledNode{
			EdgeOffset: edgeOffset,
			EdgeCount:  uint32(len(edges)) - edgeOffset,
		}
	}
	return nodes, edges, nexts
}

func freezeStateIndex(ids map[uint64]stateID) []stateEntry {
	index := make([]stateEntry, 0, len(ids))
	for h, id := range ids {
		index = append(index, stateEntry{Hash: h, ID: id})
	}
	slices.SortFunc(index, func(a, b stateEntry) int {
		if a.Hash < b.Hash {
			return -1
		}
		if a.Hash > b.Hash {
			return 1
		}
		return 0
	})
	return index
}

func resolveFallbacks[T comparable](table *transitionTable[T], resolved []stateID, nodes []compiledNode) []stateID {
	fallbacks := make([]stateID, len(nodes))
	for id := range fallbacks {
		parent := table.backoff[id]
		found := deadState
		for parent != deadState {
			cand := resolved[parent]
			if cand != deadState && cand != stateID(id) && nodes[cand].EdgeCount > 0 {
				found = cand
				break
			}
			parent = table.backoff[parent]
		}
		fallbacks[id] = found
	}
	return fallbacks
}
