package barkov

import "slices"

// CompileConfig configures Compile
type CompileConfig[T comparable] struct {
	Sentinels    Sentinels[T]
	Key          func(state []T) string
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

type transitionTable[T comparable] struct {
	ids           map[uint64]stateID
	counts        []map[T]edgeCount
	followerOrder [][]T // reproducible order in which we saw followers, so that builds are deterministic
	support       []uint32
	backoff       []stateID
	stateOrder    []uint16
	key           func([]T) string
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
	key := hashStateKey(t.key(window))
	if id, ok := t.ids[key]; ok {
		return id
	}
	id := stateID(len(t.counts))
	t.ids[key] = id
	t.counts = append(t.counts, make(map[T]edgeCount))
	t.followerOrder = append(t.followerOrder, nil)
	t.support = append(t.support, 0)
	t.backoff = append(t.backoff, deadState)
	t.stateOrder = append(t.stateOrder, uint16(len(window)))
	return id
}

func (t *transitionTable[T]) record(from stateID, follow T, next stateID, weight uint32) {
	entry, exists := t.counts[from][follow]
	if !exists {
		t.followerOrder[from] = append(t.followerOrder[from], follow)
	}
	entry.count = addUint32Sat(entry.count, weight)
	t.support[from]++
	entry.next = next
	t.counts[from][follow] = entry
}

func countTransitions[T comparable](corpus [][]T, cfg CompileConfig[T]) *transitionTable[T] {
	table := &transitionTable[T]{
		ids: make(map[uint64]stateID),
		key: cfg.Key,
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
	resolved := make([]stateID, len(table.counts))
	for id := range resolved {
		state := stateID(id)
		for state != deadState && table.support[state] < minSupport {
			state = table.backoff[state]
		}
		resolved[id] = state
	}
	for _, followers := range table.counts {
		for token, entry := range followers {
			if entry.next != deadState {
				entry.next = resolved[entry.next]
				followers[token] = entry
			}
		}
	}
	return resolved
}

// pruneDeadEnds runs a reverse BFS from End and removes any transition that cannot reach End
// Returns distToEnd[id] (minimum steps to reach End, 0 = unreachable)
func pruneDeadEnds[T comparable](table *transitionTable[T], resolved []stateID, end T) []uint8 {
	numStates := len(table.counts)
	distToEnd := make([]uint8, numStates)
	revEdges := make([][]stateID, numStates)
	queue := make([]stateID, 0, numStates)

	for id, followers := range table.counts {
		state := stateID(id)
		if resolved[state] != state {
			continue
		}
		for token, entry := range followers {
			if token == end {
				if distToEnd[state] == 0 {
					distToEnd[state] = 1
					queue = append(queue, state)
				}
			} else if entry.next != deadState {
				revEdges[entry.next] = append(revEdges[entry.next], state)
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

	// Drop edges that cannot reach End and keep followerOrder in sync
	for id, followers := range table.counts {
		kept := table.followerOrder[id][:0]
		for _, token := range table.followerOrder[id] {
			entry := followers[token]
			reachable := token == end || (entry.next != deadState && distToEnd[entry.next] > 0)
			if reachable {
				kept = append(kept, token)
			} else {
				delete(followers, token)
			}
		}
		table.followerOrder[id] = kept
	}

	for id, target := range resolved {
		if target != deadState && distToEnd[target] == 0 {
			resolved[id] = deadState
		}
	}
	return distToEnd
}

func flattenEdges[T comparable](counts []map[T]edgeCount, followerOrder [][]T) ([]compiledNode, []Edge[T], []stateID) {
	nodes := make([]compiledNode, len(counts))
	var edges []Edge[T]
	var nexts []stateID
	for id, followers := range counts {
		edgeOffset := uint32(len(edges))
		var total uint32
		for _, token := range followerOrder[id] {
			entry := followers[token]
			total = addUint32Sat(total, entry.count)
			edges = append(edges, Edge[T]{
				Token:     token,
				CumWeight: total,
			})
			nexts = append(nexts, entry.next)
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
