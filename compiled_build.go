package barkov

import "slices"

// CompileConfig configures Compile
type CompileConfig[T comparable] struct {
	Sentinels    Sentinels[T]
	Key          func(state []T) string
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

// stateFollowers keeps a single follower inline to avoid allocating a map and
// slice for the ~90% of high-order states that only ever have one follower
type stateFollowers[T comparable] struct {
	hasFirst bool
	firstTok T
	first    edgeCount
	more     map[T]edgeCount // nil while the state has <= 1 distinct follower
	order    []T             // populated once more != nil
}

type transitionTable[T comparable] struct {
	ids        map[uint64]stateID
	followers  []stateFollowers[T]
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
	id := stateID(len(t.followers))
	t.ids[key] = id
	t.followers = append(t.followers, stateFollowers[T]{})
	t.support = append(t.support, 0)
	t.backoff = append(t.backoff, deadState)
	t.stateOrder = append(t.stateOrder, uint16(len(window)))
	return id
}

func (t *transitionTable[T]) record(from stateID, follow T, next stateID, weight uint32) {
	t.support[from]++
	f := &t.followers[from]
	if f.more == nil {
		if !f.hasFirst {
			f.hasFirst = true
			f.firstTok = follow
			f.first = edgeCount{count: weight, next: next}
			return
		}
		if f.firstTok == follow {
			f.first.count = addUint32Sat(f.first.count, weight)
			f.first.next = next
			return
		}
		// Promote to map + order slice on the 2nd distinct follower
		f.more = make(map[T]edgeCount, 2)
		f.more[f.firstTok] = f.first
		f.order = []T{f.firstTok, follow}
		f.more[follow] = edgeCount{count: weight, next: next}
		return
	}
	entry, exists := f.more[follow]
	if !exists {
		f.order = append(f.order, follow)
	}
	entry.count = addUint32Sat(entry.count, weight)
	entry.next = next
	f.more[follow] = entry
}

func countTransitions[T comparable](corpus [][]T, cfg CompileConfig[T]) *transitionTable[T] {
	totalTokens := 0
	for _, run := range corpus {
		totalTokens += len(run)
	}
	table := &transitionTable[T]{
		ids:        make(map[uint64]stateID, totalTokens),
		followers:  make([]stateFollowers[T], 0, totalTokens),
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
	resolved := make([]stateID, len(table.followers))
	for id := range resolved {
		state := stateID(id)
		for state != deadState && table.support[state] < minSupport {
			state = table.backoff[state]
		}
		resolved[id] = state
	}
	for id := range table.followers {
		f := &table.followers[id]
		if f.more == nil {
			if f.hasFirst && f.first.next != deadState {
				f.first.next = resolved[f.first.next]
			}
			continue
		}
		for token, entry := range f.more {
			if entry.next != deadState {
				entry.next = resolved[entry.next]
				f.more[token] = entry
			}
		}
	}
	return resolved
}

// pruneDeadEnds runs a reverse BFS from End and removes any transition that cannot reach End
// Returns distToEnd[id] (minimum steps to reach End, 0 = unreachable)
func pruneDeadEnds[T comparable](table *transitionTable[T], resolved []stateID, end T) []uint8 {
	numStates := len(table.followers)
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

	for id := range table.followers {
		state := stateID(id)
		if resolved[state] != state {
			continue
		}
		f := &table.followers[id]
		if f.more == nil {
			if f.hasFirst {
				addEdge(state, f.firstTok, f.first.next)
			}
			continue
		}
		for token, entry := range f.more {
			addEdge(state, token, entry.next)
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
	for id := range table.followers {
		f := &table.followers[id]
		if f.more == nil {
			if f.hasFirst {
				reachable := f.firstTok == end || (f.first.next != deadState && distToEnd[f.first.next] > 0)
				if !reachable {
					f.hasFirst = false
				}
			}
			continue
		}
		kept := f.order[:0]
		for _, token := range f.order {
			entry := f.more[token]
			reachable := token == end || (entry.next != deadState && distToEnd[entry.next] > 0)
			if reachable {
				kept = append(kept, token)
			} else {
				delete(f.more, token)
			}
		}
		f.order = kept
	}

	for id, target := range resolved {
		if target != deadState && distToEnd[target] == 0 {
			resolved[id] = deadState
		}
	}
	return distToEnd
}

func flattenEdges[T comparable](followers []stateFollowers[T]) ([]compiledNode, []Edge[T], []stateID) {
	nodes := make([]compiledNode, len(followers))
	var edges []Edge[T]
	var nexts []stateID
	for id := range followers {
		f := &followers[id]
		edgeOffset := uint32(len(edges))
		if f.more == nil {
			if f.hasFirst {
				edges = append(edges, Edge[T]{
					Token:     f.firstTok,
					CumWeight: f.first.count,
				})
				nexts = append(nexts, f.first.next)
			}
		} else {
			var total uint32
			for _, token := range f.order {
				entry := f.more[token]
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
