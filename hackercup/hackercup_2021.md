# Meta Hacker Cup 2021

# Final Round

## Problem D: Vacation

### Solution 1: Tree DP + value-threshold Lagrangian relaxation (WQS binary search)

#### Reformulating the trip as paths

Between two teleports, Melody may not immediately traverse an edge in the reverse direction. On a
tree, this means that each maximal driving segment is a simple path. Therefore a trip with `t`
teleports is equivalent to choosing `t + 1` simple tree paths and collecting the ore in their union.

Let

```text
F(p) = maximum ore collectable by the union of p paths.
```

The problem is the inverse query

```text
minimum p such that F(p) >= K,
```

and the requested answer is `p - 1` teleports. If the total ore of the tree is less than `K`, the
answer is immediately `-1`.

#### Why this is a different Alien's-trick query

The usual exact-count form gives a count `p` and asks for `F(p)`. Here the given constraint is the
ore threshold `K`; the count is the unknown answer. We still attach a price `lambda` to every path
and let the DP solve

```text
G(lambda) = max_p (F(p) - lambda * p).
```

`solve_penalty(lambda)` returns both the penalized value and the selected path count. Equal
penalized values are resolved in favor of fewer paths. The corresponding unpenalized ore is

```cpp
raw_ore = result.val + lambda * result.cnt;
```

As `lambda` increases, paths become more expensive, so both the selected count and its raw ore are
non-increasing. Consequently, the code binary-searches for the largest `lambda` for which the
selected solution still has `raw_ore >= K`. This search is driven by achieved value, not by a known
target count.

The required structural condition is that `F` is discretely concave: the marginal ore contributed
by one more path is non-increasing. This is the WQS/Alien's-trick condition.

#### Recovering the unknown count

Let the two oracle results at `lambda` and `lambda + 1` give frontier points

```text
(p1, o1), with o1 >= K
(p2, o2), with o2 < K.
```

Then `p2 < p1`. Every count skipped between these points belongs to one block of equal marginal
gain. Thus the frontier is linear on this block, and the interpolation is exact rather than a
numerical approximation:

```text
p = p2 + ceil((K - o2) * (p1 - p2) / (o1 - o2)).
```

The code computes this with `num`, `den`, and an integer ceiling division, then returns `p - 1`.

#### The tree-path DP oracle

`dp[u][up]` stores the best pair `(penalized ore, completed path count)` inside the subtree of `u`
when `up` open path strands leave that subtree through the edge from `u` to its parent. Only
`up = 0, 1, 2` are necessary: an optimal path family can be uncrossed so that no tree edge is used
by more than two strands.

Children are merged one at a time. For a child with `child_up` open strands:

- `to_parent` strands continue upward through `u`;
- the remaining strands stop or are joined at `u`;
- every path completed by that decision pays `lambda` once through `add_paths`.

While children are being combined, `state` summarizes at most two unresolved endpoints at `u`:

| State | Meaning |
| --- | --- |
| `0` | no unresolved endpoint |
| `1` | one endpoint |
| `2` | two endpoints originating from the same component |
| `3` | two endpoints from different components, which may be joined into one path |

`build_transitions()` precomputes every constant-size way to keep at most two endpoints and to
finish the rest using the fewest paths. `finish_cost = {0, 1, 2, 1}` is precisely the number of
paths needed to close the four endpoint states. The `active` flag records whether any child path
touches `u`, so `ore[u]` is added exactly once even when several chosen paths contain `u`. If no
path touches `u`, the transition may instead create the single-vertex path `{u}`.

The nodes are numbered parent-before-child, so iterating from `n` down to `1` evaluates every child
before its parent without recursion. The final relaxed optimum is `dp[1][0]`, because no strand may
leave the root.

#### Correctness outline

1. Splitting the trip at teleports gives one simple path per driving segment, and any ordered family
   of paths can be realized with one teleport between consecutive paths.
2. The DP enumerates every normalized way for zero, one, or two strands to cross each parent edge,
   charges each completed path exactly once, and counts each visited node's ore exactly once.
   Therefore `solve_penalty(lambda)` maximizes `ore - lambda * paths`.
3. Discrete concavity makes the oracle's selected raw ore monotone in `lambda`, so the binary search
   finds the last supporting slope whose point reaches `K`.
4. Adjacent integer penalties bracket one equal-marginal block. Exact interpolation within it gives
   the smallest path count reaching `K`; subtracting one converts paths back to teleports.

Each oracle call is `O(N)` time and `O(N)` memory. There are
`O(log(sum(C_i)))` penalty values, so the total complexity is
`O(N log(sum(C_i)))` time and `O(N)` memory.

```cpp

const int64 NEG = -(1LL << 60);

struct Res {
    int64 val;
    int64 cnt;
};

bool better(const Res& a, const Res& b) {
    if (a.val != b.val) return a.val > b.val;
    return a.cnt < b.cnt;
}

Res add_res(Res a, const Res& b) {
    if (a.val <= NEG / 2 || b.val <= NEG / 2) return {NEG, 0};
    a.val += b.val;
    a.cnt += b.cnt;
    return a;
}

Res add_paths(Res a, int groups, int64 penalty) {
    if (a.val <= NEG / 2) return {NEG, 0};
    a.val -= penalty * groups;
    a.cnt += groups;
    return a;
}

struct Solver {
    int n;
    int64 need;
    vector<int64> ore;
    vector<int> head, nxt;
    vector<array<Res, 3>> dp;
    vector<pair<int, int>> trans[4][3];
    int finish_cost[4] = {0, 1, 2, 1};

    int state_of(const vector<int>& labels) {
        if (labels.empty()) return 0;
        if ((int)labels.size() == 1) return 1;
        return labels[0] == labels[1] ? 2 : 3;
    }

    int min_groups(vector<int> labels) {
        int m = labels.size();
        int best = m;
        for (int mask = 0; mask < (1 << m); ++mask) {
            int groups = 0;
            bool ok = true;
            vector<int> used(m, 0);
            for (int i = 0; i < m; ++i) {
                if (!(mask >> i & 1)) continue;
                if (used[i]) continue;
                bool paired = false;
                for (int j = i + 1; j < m; ++j) {
                    if ((mask >> j & 1) && !used[j] && labels[i] != labels[j]) {
                        used[i] = used[j] = 1;
                        paired = true;
                        ++groups;
                        break;
                    }
                }
                if (!paired) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            for (int i = 0; i < m; ++i) {
                if (!(mask >> i & 1)) ++groups;
            }
            best = min(best, groups);
        }
        return best;
    }

    vector<int> labels_for_state(int state) {
        if (state == 0) return {};
        if (state == 1) return {0};
        if (state == 2) return {0, 0};
        return {0, 1};
    }

    void build_transitions() {
        for (int state = 0; state < 4; ++state) {
            for (int rem = 0; rem <= 2; ++rem) {
                vector<int> labels = labels_for_state(state);
                for (int i = 0; i < rem; ++i) labels.push_back(2);

                map<int, int> best;
                int m = labels.size();
                for (int keep = 0; keep < (1 << m); ++keep) {
                    if (__builtin_popcount((unsigned)keep) > 2) continue;

                    vector<int> kept, done;
                    for (int i = 0; i < m; ++i) {
                        if (keep >> i & 1) kept.push_back(labels[i]);
                        else done.push_back(labels[i]);
                    }

                    int nstate = state_of(kept);
                    int groups = min_groups(done);
                    if (!best.count(nstate) || groups < best[nstate]) {
                        best[nstate] = groups;
                    }
                }

                for (auto [nstate, groups] : best) {
                    trans[state][rem].push_back({nstate, groups});
                }
            }
        }
    }

    Res solve_penalty(int64 penalty) {
        for (int u = n; u >= 1; --u) {
            Res cur[3][4][2], nxt_state[3][4][2];
            for (int used = 0; used <= 2; ++used) {
                for (int state = 0; state < 4; ++state) {
                    for (int active = 0; active <= 1; ++active) {
                        cur[used][state][active] = {NEG, 0};
                    }
                }
            }
            cur[0][0][0] = {0, 0};

            for (int e = head[u]; e != 0; e = nxt[e]) {
                int v = e;
                for (int used = 0; used <= 2; ++used) {
                    for (int state = 0; state < 4; ++state) {
                        for (int active = 0; active <= 1; ++active) {
                            nxt_state[used][state][active] = {NEG, 0};
                        }
                    }
                }

                for (int used = 0; used <= 2; ++used) {
                    for (int state = 0; state < 4; ++state) {
                        for (int active = 0; active <= 1; ++active) {
                            Res base = cur[used][state][active];
                            if (base.val <= NEG / 2) continue;

                            for (int child_up = 0; child_up <= 2; ++child_up) {
                                Res with_child = add_res(base, dp[v][child_up]);
                                if (with_child.val <= NEG / 2) continue;

                                for (int to_parent = 0; to_parent <= child_up; ++to_parent) {
                                    if (used + to_parent > 2) continue;

                                    int rem = child_up - to_parent;
                                    for (auto [nstate, groups] : trans[state][rem]) {
                                        Res cand = add_paths(with_child, groups, penalty);
                                        int nactive = active || (child_up > 0);

                                        Res& dest = nxt_state[used + to_parent][nstate][nactive];
                                        if (better(cand, dest)) dest = cand;
                                    }
                                }
                            }
                        }
                    }
                }

                for (int used = 0; used <= 2; ++used) {
                    for (int state = 0; state < 4; ++state) {
                        for (int active = 0; active <= 1; ++active) {
                            cur[used][state][active] = nxt_state[used][state][active];
                        }
                    }
                }
            }

            for (int up = 0; up <= 2; ++up) {
                dp[u][up] = {NEG, 0};
                for (int used = 0; used <= up; ++used) {
                    for (int state = 0; state < 4; ++state) {
                        for (int active = 0; active <= 1; ++active) {
                            Res cand = cur[used][state][active];
                            if (cand.val <= NEG / 2) continue;

                            cand = add_paths(cand, finish_cost[state], penalty);
                            bool touches_u = active || (up > 0);
                            if (touches_u) {
                                cand.val += ore[u];
                            } else if (up == 0) {
                                Res single = {ore[u] - penalty, 1};
                                if (better(single, cand)) cand = single;
                            }

                            if (better(cand, dp[u][up])) dp[u][up] = cand;
                        }
                    }
                }
            }
        }

        return dp[1][0];
    }

    int64 collected(const Res& r, int64 penalty) {
        return r.val + r.cnt * penalty;
    }

    int64 solve_case() {
        int64 total = accumulate(ore.begin() + 1, ore.end(), 0LL);
        if (total < need) return -1;

        int64 lo = 0, hi = total;
        while (lo < hi) {
            int64 mid = (lo + hi + 1) / 2;
            Res got = solve_penalty(mid);
            if (collected(got, mid) >= need) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }

        Res a = solve_penalty(lo);
        Res b = solve_penalty(lo + 1);
        int64 oa = collected(a, lo);
        int64 ob = collected(b, lo + 1);

        int64 num = (need - ob) * (a.cnt - b.cnt);
        int64 den = oa - ob;
        int64 paths = b.cnt + (num + den - 1) / den;
        return paths - 1;
    }
};

void solve() {
    Solver s;
    cin >> s.n >> s.need;
    s.build_transitions();

    s.ore.assign(s.n + 1, 0);
    s.head.assign(s.n + 1, 0);
    s.nxt.assign(s.n + 1, 0);
    s.dp.assign(s.n + 1, {{{NEG, 0}, {NEG, 0}, {NEG, 0}}});

    for (int i = 1; i <= s.n; ++i) cin >> s.ore[i];
    for (int i = 1; i < s.n; ++i) {
        int p;
        cin >> p;
        int child = i + 1;
        s.nxt[child] = s.head[p];
        s.head[p] = child;
    }

    cout << s.solve_case() << '\n';
}
```
