# disjoint Sets Union

# Step 1

## Disjoint Sets Union

### Solution 1: union find

**Category:** Basic DSU (union by size + path compression)

The canonical union-find template. Supports two operations online: `union u v` merges the components of `u` and `v`, and any other query asks whether two nodes are connected (`same`). Union by size keeps trees shallow and path compression flattens them during `find`, giving near-constant amortized time per operation.

```cpp
struct UnionFind {
    vector<int> parents, size;
    UnionFind(int n) {
        parents.resize(n);
        iota(parents.begin(),parents.end(),0);
        size.assign(n,1);
    }

    int find(int i) {
        if (i==parents[i]) {
            return i;
        }
        return parents[i]=find(parents[i]);
    }

    void unite(int i, int j) {
        i = find(i), j = find(j);
        if (i!=j) {
            if (size[j]>size[i]) {
                swap(i,j);
            }
            size[i]+=size[j];
            parents[j]=i;
        }
    }

    bool same(int i, int j) {
        return find(i) == find(j);
    }
};

int N, M;

void solve() {
    cin >> N >> M;
    UnionFind dsu(N);
    while (M--) {
        string s;
        int u, v;
        cin >> s >> u >> v;
        u--, v--;
        if (s == "union") {
            dsu.unite(u, v);
        } else {
            if (dsu.same(u, v)) {
                cout << "YES" << endl;
            } else {
                cout << "NO" << endl;
            }
        }
    }
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## Disjoint Sets Union 2

### Solution 1: union find, calculate min, max in disjoint sets

**Category:** DSU with aggregated component data (min / max / size)

Augments the root of each component with the minimum index, maximum index, and size of the set. These aggregates are merged in `unite` (take `min`/`max`, sum sizes), so a `get` query on any node resolves to its root and reports the smallest element, largest element, and size of its component in O(α).

```cpp
struct UnionFind {
    vector<int> parents, size, mn, mx;
    UnionFind(int n) {
        parents.resize(n);
        iota(parents.begin(),parents.end(),0);
        size.assign(n,1);
        mn.resize(n);
        mx.resize(n);
        iota(mn.begin(), mn.end(), 0);
        iota(mx.begin(), mx.end(), 0);
    }

    int find(int i) {
        if (i==parents[i]) {
            return i;
        }
        return parents[i]=find(parents[i]);
    }

    void unite(int i, int j) {
        i = find(i), j = find(j);
        if (i!=j) {
            if (size[j]>size[i]) {
                swap(i,j);
            }
            size[i]+=size[j];
            parents[j]=i;
            mn[i] = min(mn[i], mn[j]);
            mx[i] = max(mx[i], mx[j]);
        }
    }

    bool same(int i, int j) {
        return find(i) == find(j);
    }
};

int N, M;

void solve() {
    cin >> N >> M;
    UnionFind dsu(N);
    while (M--) {
        string s;
        cin >> s;
        if (s == "union") {
            int u, v;
            cin >> u >> v;
            u--, v--;
            dsu.unite(u, v);
        } else {
            int u;
            cin >> u;
            u--;
            u = dsu.find(u);
            cout << dsu.mn[u] + 1 << " " << dsu.mx[u] + 1 << " " << dsu.size[u] << endl;
        }
    }
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## Experience

### Solution 1: union find, prefix sum, order

**Category:** DSU without path compression + per-node prefix sums (time-versioned aggregation)

Path compression is intentionally removed so the parent tree preserves the history of when each link was created. Each root keeps a prefix-sum array of `add` values keyed by query index (`order`), and each edge records the query index at which it was formed (`linkIndex`). A `valuation` query walks a node up to the root, and at every ancestor only sums the contributions that were added *after* the edge into that ancestor existed (via `upper_bound` on `order`), correctly attributing values that accumulated on a component before this node joined it.

I need to remove path compression from dsu.

When you query for value you take the node and follow it parent links and when you do that you track the rank or at which query index that this parent link was created. 

This is important because then in that parent node it will have different query indexes where integer was added to it, you want to query with lower bound for the appropriate index.  

That is if you have order = [0, 1, 4, 6, 8] but the lastEdge = 5, that means this parent connection wasn't created until 5, which means technically only the values added at 6, 8 are going to apply to it so basically just subtract off the prefix sum from psum[0...2]. This gives the values that applied to this node, which doesn't happen until these are connected, the query index when the parent link is created. 

```cpp
struct UnionFind {
    vector<int> parent, size, linkIndex;
    vector<vector<int>> psum, order;
    UnionFind(int n) {
        parent.resize(n);
        iota(parent.begin(),parent.end(),0);
        size.assign(n,1);
        linkIndex.assign(n, -1);
        order.assign(n, vector<int>(1, 0));
        psum.assign(n, vector<int>(1, 0));
    }

    int find(int i) {
        return i == parent[i] ? i : find(parent[i]);
    }

    void unite(int i, int j, int k) {
        i = find(i), j = find(j);
        if (i!=j) {
            if (size[j]>size[i]) {
                swap(i,j);
            }
            size[i] += size[j];
            parent[j] = i;
            linkIndex[j] = k;
            // i -> j
        }
    }

    void add(int u, int val, int i) {
        u = find(u);
        order[u].emplace_back(i);
        psum[u].emplace_back(psum[u].back() + val);
    }

    bool same(int i, int j) {
        return find(i) == find(j);
    }

    int valuation(int u, int i) {
        int ans = 0, lastEdge = 0;
        while (true) {
            int idx = upper_bound(order[u].begin(), order[u].end(), lastEdge) - order[u].begin();
            int suf = psum[u].back() - psum[u][idx - 1];
            ans += suf;
            if (u == parent[u]) break;
            lastEdge = linkIndex[u];
            u = parent[u];
        }
        return ans;
    }
};

int N, M;

void solve() {
    cin >> N >> M;
    UnionFind dsu(N);
    for (int i = 1; i <= M; ++i) {
        string s;
        cin >> s;
        int u;
        cin >> u;
        u--;
        if (s == "add") {
            int val;
            cin >> val;
            dsu.add(u, val, i);
        } else if (s == "join") {
            int v;
            cin >> v;
            v--;
            dsu.unite(u, v, i);
        } else {
            cout << dsu.valuation(u, i) << endl;
        }
    }
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## Cutting a Graph

### Solution 1: union find, offline query, reverse

**Category:** Offline DSU — process deletions in reverse as additions

DSU cannot delete edges, so the queries are read fully, then processed backwards. Cutting an edge going forward becomes adding it going backward, turning edge removals into `unite` operations. Connectivity answers are collected in reverse order and flipped back at the end. This "offline + reverse time" trick is the standard way to handle connectivity under edge deletions.

```cpp
struct UnionFind {
    vector<int> parents, size;
    UnionFind(int n) {
        parents.resize(n);
        iota(parents.begin(),parents.end(),0);
        size.assign(n,1);
    }

    int find(int i) {
        if (i==parents[i]) {
            return i;
        }
        return parents[i]=find(parents[i]);
    }

    void unite(int i, int j) {
        i = find(i), j = find(j);
        if (i!=j) {
            if (size[j]>size[i]) {
                swap(i,j);
            }
            size[i]+=size[j];
            parents[j]=i;
        }
    }

    bool same(int i, int j) {
        return find(i) == find(j);
    }
};

int N, M, K;

void solve() {
    cin >> N >> M >> K;
    for (int i = 0; i < M; ++i) {
        int u, v;
        cin >> u >> v;
    }
    UnionFind dsu(N);
    vector<tuple<string, int, int>> events;
    for (int i = 0; i < K; ++i) {
        string s;
        int u, v;
        cin >> s >> u >> v;
        u--, v--;
        events.emplace_back(s, u, v);
    }
    reverse(events.begin(), events.end());
    vector<string> ans;
    for (auto [s, u, v] : events) {
        if (s == "ask") {
            if (dsu.same(u, v)) {
                ans.emplace_back("YES");
            } else {
                ans.emplace_back("NO");
            }
        } else {
            dsu.unite(u, v);
        }
    }
    reverse(ans.begin(), ans.end());
    for (const string &s : ans) {
        cout << s << endl;
    }
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## Monkeys

### Solution 1: union find, disjoint sets, offline query, reverse, small to large merging

**Category:** Offline reverse DSU + explicit component member lists (small-to-large)

Extends the reverse-time technique by materializing the actual set of members in each component (`components[root]`). Merging appends the smaller list into the larger (small-to-large), keeping the total merge work bounded by O(n log n). Processing events backwards, whenever a component becomes connected to the "root" component (node 0) it stamps every one of its members with the answer time. Explicit member lists let it assign a per-node answer at the moment of connection.

```cpp
struct UnionFind {
    vector<int> parents, size;
    vector<vector<int>> components;
    UnionFind(int n) {
        parents.resize(n);
        iota(parents.begin(),parents.end(),0);
        size.assign(n,1);
        components.assign(n, vector<int>());
        for (int i = 0; i < n; ++i) {
            components[i].emplace_back(i);
        }
    }

    int find(int i) {
        return i == parents[i] ? i : find(parents[i]);
    }

    void unite(int i, int j) {
        i = find(i), j = find(j);
        if (i!=j) {
            if (size[j]>size[i]) {
                swap(i,j);
            }
            size[i]+=size[j];
            parents[j]=i;
            for (int v : components[j]) {
                components[i].emplace_back(v);
            }
        }
    }

    bool same(int i, int j) {
        return find(i) == find(j);
    }
};

int N, M;
vector<int> A[2];
vector<bool> mL, mR;

void solve() {
    cin >> N >> M;
    for (int i = 0; i < 2; ++i) {
        A[i].assign(N, -1);
    }
    UnionFind dsu(N);
    for (int i = 0; i < N; ++i) {
        cin >> A[0][i] >> A[1][i];
        if (A[0][i] != -1) A[0][i]--;
        if (A[1][i] != -1) A[1][i]--;
    }
    mL.assign(N, false);
    mR.assign(N, false);
    vector<pair<int, int>> events;
    for (int i = 0; i < M; ++i) {
        int p, h;
        cin >> p >> h;
        p--, h--;
        if (h == 0) {
            mL[p] = true;
        } else {
            mR[p] = true;
        }
        events.emplace_back(p, h);
    }
    for (int i = 0; i < N; ++i) {
        if (!mL[i] && A[0][i] != -1) dsu.unite(i, A[0][i]);
        if (!mR[i] && A[1][i] != -1) dsu.unite(i, A[1][i]);
    }
    vector<int> ans(N, -1);
    for (int i = M - 1; i >= 0; --i) {
        auto [p, h] = events[i];
        int w = dsu.find(0), u = dsu.find(p), v = dsu.find(A[h][p]);
        if (u == v) continue;
        if (u == w) {
            for (int x : dsu.components[v]) {
                ans[x] = i;
            }
        }
        else if (v == w) {
            for (int x : dsu.components[u]) {
                ans[x] = i;
            }
        }
        dsu.unite(u, v);
    }
    for (const int x : ans) {
        cout << x << endl;
    }
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

# Step 2

## A. People are leaving

### Solution 1: DSU with "max element in component" + next-pointer trick

**Category:** DSU as a "next alive element" structure (max augmentation)

People leave a queue and each query asks for the next remaining person at or after a position. When person `x` leaves, `x` is united with `x + 1`, so `find(x)` always points into a component whose maximum (`mx`) is the nearest still-present person. A boolean `last` handles the edge case where the final person has also left (answer `-1`). This is the classic "union to the neighbor on removal" pattern for next-available lookups.

```cpp
int N, M;

struct UnionFind {
    vector<int> parent, size, mx;
    UnionFind(int n) {
        parent.resize(n);
        iota(parent.begin(),parent.end(),0);
        size.assign(n,1);
        mx.resize(n);
        iota(mx.begin(),mx.end(),0);
    }

    int find(int i) {
        if (i == parent[i]) {
            return i;
        }
        return parent[i] = find(parent[i]);
    }

    void unite(int i, int j) {
        i = find(i), j = find(j);
        if (i != j) {
            if (size[j] > size[i]) {
                swap(i, j);
            }
            size[i] += size[j];
            parent[j] = i;
            mx[i] = max(mx[i], mx[j]);
        }
    }

    bool same(int i, int j) {
        return find(i) == find(j);
    }
};

void solve() {
    cin >> N >> M;
    UnionFind dsu(N);
    bool last = false;
    while (M--) {
        char c;
        int x;
        cin >> c >> x;
        x--;
        if (c == '-') {
            if (x == N - 1) {
                last = true;
                continue;
            }
            dsu.unite(x, x + 1);
        } else {
            int y = dsu.mx[dsu.find(x)];
            if (y == N - 1 && last) {
                cout << -1 << endl;
            } else {
                cout << y + 1 << endl;
            }
        }
    }
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## B. Parking

### Solution 1: DSU next-free-slot allocation with wraparound

**Category:** DSU as a "next free slot" allocator (max augmentation + circular fallback)

Each car prefers slot `x`; `find(x)`'s component max gives the next free slot at or after `x`. If that overflows past the last slot (`== N`), it wraps to slot 0 and takes its component's next free slot instead. After a slot `j` is taken it is united with `j + 1` so future lookups skip it. Same "union occupied slot to its successor" idea as problem A, extended with circular wraparound.

```cpp
int N;

struct UnionFind {
    vector<int> parent, size, mx;
    UnionFind(int n) {
        parent.resize(n);
        iota(parent.begin(),parent.end(),0);
        size.assign(n,1);
        mx.resize(n);
        iota(mx.begin(),mx.end(),0);
    }

    int find(int i) {
        if (i == parent[i]) {
            return i;
        }
        return parent[i] = find(parent[i]);
    }

    void unite(int i, int j) {
        i = find(i), j = find(j);
        if (i != j) {
            if (size[j] > size[i]) {
                swap(i, j);
            }
            size[i] += size[j];
            parent[j] = i;
            mx[i] = max(mx[i], mx[j]);
        }
    }

    bool same(int i, int j) {
        return find(i) == find(j);
    }
};

void solve() {
    cin >> N;
    bool last = false;
    UnionFind dsu(N + 1);
    for (int i = 0; i < N; ++i) {
        int x;
        cin >> x;
        x--;
        int j = dsu.mx[dsu.find(x)];
        if (j == N) {
            j = dsu.mx[dsu.find(0)];
            cout << j + 1 << " ";
        } else {
            cout << j + 1 << " ";
        }
        dsu.unite(j, j + 1);
    }
    cout << endl;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## C. Restructuring Company

### Solution 1: two DSUs — connectivity + a "next unmerged index" DSU for range union

**Category:** DSU + range-union amortization (auxiliary "next index" DSU)

Type 1 unites two people. Type 2 must unite an entire contiguous range `[x, y]`, which would be too slow done pairwise across many queries. A second DSU (`dsu1`) acts as a pointer structure that skips over already-merged indices: each step jumps to the next not-yet-merged index via its component max, unites it, and advances. Because every index is absorbed into the range at most once overall, all type-2 operations together cost near-linear time. Type 3 is a plain connectivity check on `dsu`.

```cpp
int N, Q;

struct UnionFind {
    vector<int> parent, size, mx;
    UnionFind(int n) {
        parent.resize(n);
        iota(parent.begin(),parent.end(),0);
        size.assign(n,1);
        mx.resize(n);
        iota(mx.begin(),mx.end(),0);
    }

    int find(int i) {
        if (i == parent[i]) {
            return i;
        }
        return parent[i] = find(parent[i]);
    }

    void unite(int i, int j) {
        i = find(i), j = find(j);
        if (i != j) {
            if (size[j] > size[i]) {
                swap(i, j);
            }
            size[i] += size[j];
            parent[j] = i;
            mx[i] = max(mx[i], mx[j]);
        }
    }

    bool same(int i, int j) {
        return find(i) == find(j);
    }
};

void solve() {
    cin >> N >> Q;
    UnionFind dsu(N), dsu1(N);
    while (Q--) {
        int t, x, y;
        cin >> t >> x >> y;
        x--, y--;
        if (t == 1) {
            dsu.unite(x, y);
        } else if (t == 2) {
            // merge from x to y
            for (int i = x + 1; i <= y;) {
                int j = dsu1.mx[dsu1.find(i)];
                dsu1.unite(x, j);
                dsu.unite(x, j);
                i = j + 1;
            }
        } else {
            if (dsu.same(x, y)) {
                cout << "YES" << endl;
            } else {
                cout << "NO" << endl;
            }
        }
    }
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## D. Bosses

### Solution 1: weighted DSU tracking distance-to-root

**Category:** Weighted / distance DSU (path-relative potential)

Each link "u reports to v" attaches `u`'s root under `v`'s root with an edge weight of 1, and `dist[i]` stores the accumulated distance from `i` up to the current root. During `find`, path compression rewrites the parent while adding the parent's distance into the child's, so distances stay correct after flattening. A query returns `dist[u]` (after a `find` to refresh it) — the chain length from `u` to the top boss.

```cpp
struct UnionFind {
    vector<int> parent, dist;
    UnionFind(int n) {
        parent.resize(n);
        iota(parent.begin(),parent.end(),0);
        dist.assign(n,0);
    }

    int find(int i) {
        if (i == parent[i]) {
            return i;
        }
        int oldParent = parent[i];
        int root = find(oldParent);
        dist[i] += dist[oldParent];
        return parent[i] = root;
    }

    // j -> i
    void unite(int i, int j) {
        i = find(i), j = find(j);
        if (i != j) {
            parent[j] = i;
            dist[j] = 1;
        }
    }

    bool same(int i, int j) {
        return find(i) == find(j);
    }
};

int N, M;
  
void solve() {
    cin >> N >> M;
    UnionFind dsu(N);
    while (M--) {
        int t, u;
        cin >> t >> u;
        u--;
        if (t == 1) {
            int v;
            cin >> v;
            v--;
            // u -> v
            dsu.unite(v, u);
        } else {
            dsu.find(u);
            int ans = dsu.dist[u];
            cout << ans << endl;
        }
    }
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## E. Spanning Tree

### Solution 1: Kruskal's minimum spanning tree

**Category:** Kruskal MST (sort edges + DSU)

Standard Kruskal: sort edges by weight ascending, then scan them adding an edge only if its endpoints are in different components (`!same`), accumulating the total weight. DSU provides the cycle check. Produces the minimum spanning tree weight.

```cpp
struct UnionFind {
    vector<int> parent, size;
    UnionFind(int n) {
        parent.resize(n);
        iota(parent.begin(),parent.end(),0);
        size.assign(n,1);
    }

    int find(int i) {
        if (i == parent[i]) {
            return i;
        }
        return parent[i] = find(parent[i]);
    }

    void unite(int i, int j) {
        i = find(i), j = find(j);
        if (i != j) {
            if (size[j] > size[i]) {
                swap(i, j);
            }
            size[i] += size[j];
            parent[j] = i;
        }
    }

    bool same(int i, int j) {
        return find(i) == find(j);
    }

};

int N, M;

void solve() {
    cin >> N >> M;
    vector<tuple<int, int, int>> edges;
    for (int i = 0; i < M; i++) {
        int u, v, w;
        cin >> u >> v >> w;
        u--, v--;
        edges.emplace_back(w, u, v);
    }
    sort(edges.begin(), edges.end());
    UnionFind dsu(N);
    int64 ans = 0;
    for (auto [w, u, v] : edges) {
        if (dsu.same(u, v)) continue;
        ans += w;
        dsu.unite(u, v);
    }
    cout << ans << endl;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## F. Dense Spanning Tree

### Solution 1: minimize spanning-tree weight range over a sliding window of sorted edges

**Category:** Minimum-range spanning tree (two-pointer over sorted edges + DSU)

To minimize `max_weight − min_weight` of a spanning tree, edges are sorted and every edge is tried as the minimum-weight edge `i`. From each start `i` a fresh DSU adds edges in increasing order until `N − 1` of them connect the graph; the first edge that completes the tree fixes the max, so the candidate range is `w − edges[i].weight`. The overall answer is the smallest such range. It's Kruskal restarted from each window start to find the tightest weight band that still spans.

```cpp
struct UnionFind {
    vector<int> parent, size;
    UnionFind(int n) {
        parent.resize(n);
        iota(parent.begin(),parent.end(),0);
        size.assign(n,1);
    }

    int find(int i) {
        if (i == parent[i]) {
            return i;
        }
        return parent[i] = find(parent[i]);
    }

    void unite(int i, int j) {
        i = find(i), j = find(j);
        if (i != j) {
            if (size[j] > size[i]) {
                swap(i, j);
            }
            size[i] += size[j];
            parent[j] = i;
        }
    }

    bool same(int i, int j) {
        return find(i) == find(j);
    }

};

const int INF = numeric_limits<int>::max();
int N, M;

void solve() {
    cin >> N >> M;
    vector<tuple<int, int, int>> edges;
    for (int i = 0; i < M; i++) {
        int u, v, w;
        cin >> u >> v >> w;
        u--, v--;
        edges.emplace_back(w, u, v);
    }
    sort(edges.begin(), edges.end());
    int ans = INF;
    for (int i = 0; i < M; ++i) {
        UnionFind dsu(N);
        int cnt = 0;
        for (int j = i; j < M; ++j) {
            auto [w, u, v] = edges[j];
            if (!dsu.same(u, v)) {
                dsu.unite(u, v);
                cnt++;
            }
            if (cnt == N - 1) {
                ans = min(ans, w - get<0>(edges[i]));
                break;
            };
        }
    }
    if (ans == INF) {
        cout << "NO" << endl;
        return;
    }
    cout << "YES" << endl;
    cout << ans << endl;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## G. No Refuel

### Solution 1: minimum bottleneck spanning tree (max edge on the MST)

**Category:** Minimum bottleneck spanning tree (Kruskal, report last added edge)

Run Kruskal by increasing weight; the maximum edge weight actually used to connect the whole graph is the bottleneck — the minimum possible value of the largest edge in any spanning tree. Since edges are added in sorted order, the last edge that performs a merge holds this value, so `ans` is simply overwritten with each merging edge's weight.

```cpp
struct UnionFind {
    vector<int> parent, size;
    UnionFind(int n) {
        parent.resize(n);
        iota(parent.begin(),parent.end(),0);
        size.assign(n,1);
    }

    int find(int i) {
        if (i == parent[i]) {
            return i;
        }
        return parent[i] = find(parent[i]);
    }

    void unite(int i, int j) {
        i = find(i), j = find(j);
        if (i != j) {
            if (size[j] > size[i]) {
                swap(i, j);
            }
            size[i] += size[j];
            parent[j] = i;
        }
    }

    bool same(int i, int j) {
        return find(i) == find(j);
    }

};

int N, M;

void solve() {
    cin >> N >> M;
    vector<tuple<int, int, int>> edges;
    for (int i = 0; i < M; i++) {
        int u, v, w;
        cin >> u >> v >> w;
        u--, v--;
        edges.emplace_back(w, u, v);
    }
    sort(edges.begin(), edges.end());
    UnionFind dsu(N);
    int64 ans = 0;
    for (auto [w, u, v] : edges) {
        if (dsu.same(u, v)) continue;
        ans = w;
        dsu.unite(u, v);
    }
    cout << ans << endl;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## H. Oil Business

### Solution 1: maximum spanning tree, then buy the cheapest non-tree edges within budget

**Category:** Maximum spanning tree + greedy selection of redundant edges

Edges are sorted by weight descending and a maximum spanning tree is built; any edge that would form a cycle (`same`) is redundant and set aside in `arr`. Those redundant edges are the ones that can be "sold/kept" freely, and taking them from cheapest upward while the running cost stays within budget `S` maximizes how many are selected. Outputs the count and 1-indexed original indices of the chosen edges.

```cpp
struct UnionFind
{
    vector<int> parent, size;
    UnionFind(int n)
    {
        parent.resize(n);
        iota(parent.begin(), parent.end(), 0);
        size.assign(n, 1);
    }

    int find(int i)
    {
        if (i == parent[i])
        {
            return i;
        }
        return parent[i] = find(parent[i]);
    }

    void unite(int i, int j)
    {
        i = find(i), j = find(j);
        if (i != j)
        {
            if (size[j] > size[i])
            {
                swap(i, j);
            }
            size[i] += size[j];
            parent[j] = i;
        }
    }

    bool same(int i, int j)
    {
        return find(i) == find(j);
    }
};

int N, M;
int64 S;

void solve()
{
    cin >> N >> M >> S;
    UnionFind dsu(N);
    vector<tuple<int, int, int, int>> edges;
    vector<int> weights(M);
    for (int i = 0; i < M; i++)
    {
        int u, v, w;
        cin >> u >> v >> w;
        u--, v--;
        edges.emplace_back(w, u, v, i);
        weights[i] = w;
    }
    sort(edges.rbegin(), edges.rend());
    vector<int> arr;
    for (auto [w, u, v, i] : edges) {
        if (dsu.same(u, v)) {
            arr.emplace_back(i);
        } else {
            dsu.unite(u, v);
        }
    }
    reverse(arr.begin(), arr.end());
    vector<int> ans;
    int64 cost = 0;
    for (int i : arr) {
        cost += weights[i];
        if (cost > S) break;
        ans.emplace_back(i);
    }
    cout << ans.size() << endl;
    for (int i : ans) {
        cout << i + 1 << ' ';
    }
    cout << endl;
}

signed main()
{
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## I. Bipartite Graph

### Solution 1: parity dsu, xor potential

**Category:** Parity / bipartite DSU (XOR potential to root)

only thing that matters is is it the same color or different color. 
DSU stores each vertex's color relative to its component root. 

parity[v] = parity from v to its current DSU root.
find(v) = computes and returns parity from v all the way to the component root.

`unite` connects two vertices with opposite colors, adjusting the merged root's parity by `parity_u ^ parity_v ^ 1`. A same-color query compares the two vertices' parities; equal parity means the same color. Queries are online — an accepted "YES" bumps a `shift` that is XOR/mod-encoded into subsequent query vertices, forcing the solution to answer without lookahead.

```cpp
int N, M;

struct UnionFind {
    vector<int> parent, size, parity;
    UnionFind(int n) {
        parent.resize(n);
        iota(parent.begin(),parent.end(),0);
        size.assign(n,1);
        parity.assign(n, 0);
    }

    pair<int, int> find(int i) {
        if (i == parent[i]) {
            return {i, 0};
        }
        auto [p, x] = find(parent[i]);
        parent[i] = p;
        parity[i] ^= x;
        return {parent[i], parity[i]};
    }

    void unite(int i, int j) {
        int parity_u, parity_v;
        tie(i, parity_u) = find(i);
        tie(j, parity_v) = find(j);
        if (i != j) {
            if (size[j] > size[i]) {
                swap(i, j);
            }
            size[i] += size[j];
            parent[j] = i;
            parity[j] ^= parity_u ^ parity_v ^ 1;
        }
    }

    bool same(int i, int j) {
        return find(i).first == find(j).first;
    }
};

void solve() {
    cin >> N >> M;
    UnionFind dsu(N);
    int shift = 0;
    for (int i = 0; i < M; ++i) {
        int t, a, b;
        cin >> t >> a >> b;
        int u = (a + shift) % N;
        int v = (b + shift) % N;
        if (t == 0) {
            dsu.unite(u, v);
        } else {
            auto [pu, parity_u] = dsu.find(u);
            auto [pv, parity_v] = dsu.find(v);
            assert(pu == pv);
            int ans = parity_u ^ parity_v;
            if (ans == 0) {
                cout << "YES" << endl;
                shift = (shift + 1) % N;
            } else {
                cout << "NO" << endl;
            }
        }
    }
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## J. First Non Bipartite Edge

### Solution 1: parity dsu, bipartie graph

**Category:** Parity / bipartite DSU (first edge that breaks 2-colorability)

It has to be 2-colorable, which we can check with parity dsu. If we add an edge and the two vertices are already connected, then we check if they have the same parity. If they do, then it is not bipartite.

```cpp
int N, M;

struct UnionFind {
    vector<int> parent, size, parity;
    UnionFind(int n) {
        parent.resize(n);
        iota(parent.begin(),parent.end(),0);
        size.assign(n,1);
        parity.assign(n, 0);
    }

    pair<int, int> find(int i) {
        if (i == parent[i]) {
            return {i, 0};
        }
        auto [p, x] = find(parent[i]);
        parent[i] = p;
        parity[i] ^= x;
        return {parent[i], parity[i]};
    }

    void unite(int i, int j) {
        int parity_u, parity_v;
        tie(i, parity_u) = find(i);
        tie(j, parity_v) = find(j);
        if (i != j) {
            if (size[j] > size[i]) {
                swap(i, j);
            }
            size[i] += size[j];
            parent[j] = i;
            parity[j] ^= parity_u ^ parity_v ^ 1;
        }
    }

    bool same(int i, int j) {
        return find(i).first == find(j).first;
    }
};

void solve() {
    cin >> N >> M;
    UnionFind dsu(N);
    int shift = 0;
    for (int i = 0; i < M; ++i) {
        int u, v;
        cin >> u >> v;
        u--; v--;
        if (dsu.same(u, v)) {
            auto [pu, parity_u] = dsu.find(u);
            auto [pv, parity_v] = dsu.find(v);
            if (parity_u == parity_v) {
                cout << i + 1 << endl;
                return;
            }
        }
        dsu.unite(u, v);
    }
    cout << -1 << endl;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}

```