# Advanced Graph Problems

## Nearest Shops

### Solution 1: bfs, undirected graph, multi source bfs, distance array

The main trick is to track two distances, the first best and second best, and make sure they are from a different source node.

```cpp
const int INF = numeric_limits<int>::max();
int N, M, K;
vector<int> A;
vector<vector<int>> adj;
 
void solve() {
    cin >> N >> M >> K;
    vector<bool> hasShop(N, false);
    for (int i = 0; i < K; ++i) {
        int x;
        cin >> x;
        x--;
        hasShop[x] = true;
    }
    adj.assign(N, vector<int>());
    for (int i = 0; i < M; ++i) {
        int u, v;
        cin >> u >> v;
        u--, v--;
        adj[u].emplace_back(v);
        adj[v].emplace_back(u);
    }
    vector<int> ans(N, -1);
    vector<int> d1(N, INF), d2(N, INF), s1(N, -1), s2(N, -1);
    queue<pair<int, int>> q;
    for (int i = 0; i < N; ++i) {
        if (!hasShop[i]) continue;
        q.emplace(i, i);
        d1[i] = 0;
        s1[i] = i;
    }
    int step = 0;
    while (!q.empty()) {
        int sz = q.size();
        for (int i = 0; i < sz; ++i) {
            auto [u, src] = q.front();
            q.pop();
            for (int v : adj[u]) {
                if (s1[v] != src && step + 1 < d1[v]) {
                    d1[v] = step + 1;
                    s1[v] = src;
                    q.emplace(v, src);
                } else if (s1[v] != src && s2[v] != src && step + 1 < d2[v]) {
                    d2[v] = step + 1;
                    s2[v] = src;
                    q.emplace(v, src);
                }
            }
        }
        step++;
    }
    for (int i = 0; i < N; ++i) {
        int ans = hasShop[i] ? d2[i] : d1[i];
        cout << (ans < INF ? ans : -1) << " ";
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

## Prüfer Code

### Solution 1: set, degree counting, undirected graph, tree

```cpp
int N;
vector<int> A, deg;

void solve() {
    cin >> N;
    deg.assign(N + 1, 1);
    A.resize(N - 2);
    for (int i = 0; i + 2 < N; ++i) {
        cin >> A[i];
        deg[A[i]]++;
    }
    set<int> leaves;
    for (int i = 1; i <= N; ++i) {
        if (deg[i] > 1) continue;
        leaves.emplace(i);
    }
    vector<pair<int, int>> edges;
    for (int u : A) {
        int v = *leaves.begin();
        leaves.erase(leaves.begin());
        edges.emplace_back(u, v);
        if (--deg[u] == 1) {
            leaves.emplace(u);
        }
    }
    edges.emplace_back(*leaves.begin(), N);
    for (auto &[u, v] : edges) {
        cout << u << " " << v << endl;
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

## Tree Traversals

### Solution 1:

```cpp
```

## Course Schedule II

### Solution 1:

```cpp
```

## Acyclic Graph Edges

### Solution 1:

There is a simple trick for this one, hint is total ordering of nodes can be constructed by sorting each node (u, v) in increasing order.

```cpp
```

## Strongly Connected Edges

### Solution 1:

Robbins theorem can be related to this problem.

undirected edge is a bridge if removing it disconnects the graph.

2-edge connected means graph is connected and has no bridges.

The solution is impossible if the graph is not 2-edge connected, otherwise we can orient the edges in any way and it will be strongly connected.

```cpp
```

## Even Outdegree Edges

### Solution 1:

```cpp
```

## Graph Girth

### Solution 1:

```cpp
```

## Fixed Length Walk Queries

### Solution 1: parity shortest path, bfs, undirected graph

```cpp
const int INF = (1LL << 31) - 1;
int N, M, Q;
vector<vector<int>> adj;
vector<vector<int>> dist[2];

void bfs(int src) {
    queue<int> q;
    dist[0][src][src] = 0;
    q.emplace(src);
    int p = 0;
    while (!q.empty()) {
        int sz = q.size();
        for (int i = 0; i < sz; i++) {
            int u = q.front();
            q.pop();
            for (int v : adj[u]) {
                if (dist[p ^ 1][src][v] != INF) continue;
                dist[p ^ 1][src][v] = dist[p][src][u] + 1;
                q.emplace(v);
            }
        }
        p ^= 1;
    }
}

void solve() {
    cin >> N >> M >> Q;
    adj.assign(N, vector<int>());
    for (int i = 0; i < M; ++i) {
        int u, v;
        cin >> u >> v;
        --u, --v;
        adj[u].emplace_back(v);
        adj[v].emplace_back(u);
    }
    for (int i = 0; i < 2; i++) {
        dist[i].assign(N, vector<int>(N, INF));
    }
    for (int i = 0; i < N; i++) {
        bfs(i);
    }
    while (Q--) {
        int u, v, x;
        cin >> u >> v >> x;
        --u, --v;
        if (dist[x % 2][u][v] <= x) {
            cout << "YES" << endl;
        } else {
            cout << "NO" << endl;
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

## Transfer Speeds Sum

### Solution 1: offline dsu, sorting, reverse order

Take the largest weight edges to smallest and unite the nodes and track how much this weight contributes to the sum based on the size of the two connected components.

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

struct Edge {
    int u, v, w;
    Edge(int u, int v, int w) : u(u), v(v), w(w) {};
    bool operator<(const Edge& other) const {
        return w < other.w;
    }
    friend ostream& operator<<(ostream &os, const Edge &e) {
        return os << "(" << e.u << "," << e.v << "," << e.w << ")";
    }
};

int N;

void solve() {
    cin >> N;
    vector<Edge> edges;
    for (int i = 0; i < N - 1; ++i) {
        int u, v, w;
        cin >> u >> v >> w;
        u--, v--;
        edges.emplace_back(u, v, w);
    }
    sort(edges.rbegin(), edges.rend());
    UnionFind dsu(N);
    int64 ans = 0;
    for (const auto &[u, v, w] : edges) {
        int ru = dsu.find(u), rv = dsu.find(v);
        int64 val = 1LL * dsu.size[ru] * dsu.size[rv] * w;
        ans += val;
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

## MST Edge Check

### Solution 1: minimum spanning tree, union find, weighted undirected graph, map

The key to solving this problem is to realize the cut property of MSTs. 

The core idea relies on the cut property of MSTs:

For any cut (a partition of the vertices into two disjoint sets), the minimum weight edge crossing the cut must be part of some MST.

This algorithm leverages that fact efficiently by grouping edges with the same weight and checking whether they connect different components before they are merged in the union-find structure.

```cpp
int N, M;

struct Edge {
    int u, v, i;
    Edge() {}
    Edge(int u, int v, int i) : u(u), v(v), i(i) {}
};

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

    bool same(int i, int j) {
        i = find(i), j = find(j);
        if (i!=j) {
            if (size[j]>size[i]) {
                swap(i,j);
            }
            size[i]+=size[j];
            parents[j]=i;
            return false;
        }
        return true;
    }
};

void solve() {
    cin >> N >> M;
    UnionFind dsu(N);
    map<int, vector<Edge>> edgesGroup;
    for (int i = 0; i < M; i++) {
        int u, v, w;
        cin >> u >> v >> w;
        u--; v--;
        edgesGroup[w].emplace_back(u, v, i);
    }
    vector<bool> ans(M, false);
    for (auto [w, edges] : edgesGroup) {
        for (const Edge &edge : edges) {
            if (dsu.find(edge.u) != dsu.find(edge.v)) {
                ans[edge.i] = true;
            }
        }
        for (const Edge &edge : edges) {
            dsu.same(edge.u, edge.v);
        }
    }
    for (bool x : ans) {
        if (x) cout << "YES" << endl;
        else cout << "NO" << endl;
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

## MST Edge Set Check

### Solution 1:

```cpp
```

## MST Edge Cost

### Solution 1: binary lifting, max path query on edges of tree, lca, kruskal's algorithm, union find, weighted undirectd graph

```cpp
const int INF = numeric_limits<int>::max();
int N, M;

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

    bool same(int i, int j) {
        i = find(i), j = find(j);
        if (i!=j) {
            if (size[j]>size[i]) {
                swap(i,j);
            }
            size[i]+=size[j];
            parents[j]=i;
            return false;
        }
        return true;
    }
};

struct Tree {
    int N, LOG;
    vector<vector<pair<int,int>>> adj;
    vector<int> depth, parent, dist;
    vector<vector<int>> up, st;

    Tree(int n) : N(n) {
        LOG = 20;
        adj.assign(N, vector<pair<int, int>>());
        depth.assign(N, 0);
        parent.assign(N, -1);
        dist.assign(N, 0);
        up.assign(LOG, vector<int>(N, -1));
        st.assign(LOG, vector<int>(N, -INF));

    }
    void addEdge(int u, int v, int w = 1) {
        adj[u].emplace_back(v, w);
        adj[v].emplace_back(u, w);
    }
    void preprocess(int root = 0) {
        dfs(root);
        buildLiftingTable();
    }
    int query(int u, int v) const {
        if (depth[u] < depth[v]) swap(u, v);
        int ans = -INF;
        // Bring u up to the same depth as v
        int k = depth[u] - depth[v];
        for (int i = 0; i < LOG && u != -1; i++) {
            if ((k >> i) & 1) {
                ans = max(ans, st[i][u]);
                u = up[i][u];
            }
        }
        if (u == v) {
            return ans;
        }
        // Binary lift both
        for (int i = LOG - 1; i >= 0; i--) {
            if (up[i][u] != up[i][v]) {
                ans = max(ans, st[i][u]);
                ans = max(ans, st[i][v]);
                u = up[i][u];
                v = up[i][v];
            }
        }
        ans = max(ans, st[0][u]);
        ans = max(ans, st[0][v]);
        return ans;
    }
private:
    void dfs(int u, int p = -1) {
        parent[u] = p;
        up[0][u] = p;
        if (p == -1) st[0][u] = 0;
        for (auto &[v, w] : adj[u]) {
            if (v == p) {
                st[0][u] = w;
                continue;
            }
            depth[v] = depth[u] + 1;
            dist[v] = dist[u] + w;
            dfs(v, u);
        }
    }
    void buildLiftingTable() {
        for (int i = 1; i < LOG; i++) {
            for (int j = 0; j < N; j++) {
                if (up[i - 1][j] == -1) continue;
                up[i][j] = up[i - 1][up[i - 1][j]];
                st[i][j] = max(st[i - 1][j], st[i - 1][up[i - 1][j]]);
            }
        }
    }
};

struct Edge {
    int u, v, w, i;
    Edge() {}
    Edge(int u, int v, int w, int i) : u(u), v(v), w(w), i(i) {}
    bool operator<(const Edge &other) const {
        return w < other.w;
    }
};

void solve() {
    cin >> N >> M;
    vector<Edge> edges;
    for (int i = 0; i < M; i++) {
        int u, v, w;
        cin >> u >> v >> w;
        u--; v--;
        edges.emplace_back(u, v, w, i);
    }
    sort(edges.begin(), edges.end());
    Tree tree(N);
    UnionFind dsu(N);
    int64 minCost = 0;
    for (const Edge &edge : edges) {
        if (!dsu.same(edge.u, edge.v)) {
            minCost += edge.w;
            tree.addEdge(edge.u, edge.v, edge.w);
        }
    }
    tree.preprocess();
    vector<int64> ans(M);
    for (const Edge &edge : edges) {
        int maxEdge = tree.query(edge.u, edge.v);
        ans[edge.i] = minCost + edge.w - maxEdge;
    }
    for (int64 x : ans) {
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

## Network Breakdown

### Solution 1: offline dsu, sorting, reverse order, undirected graph

The general pattern it it is hard to compute number of components when you are removing edges.  But it is easy to track number of components as you add edges.  So this process of removing edges, is the same thing as adding edges in reverse order.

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

int N, M, K;

void solve() {
    cin >> N >> M >> K;
    vector<pair<int, int>> edges;
    for (int i = 0; i < M; ++i) {
        int u, v;
        cin >> u >> v;
        u--, v--;
        if (u > v) {
            swap(u, v);
        }
        edges.emplace_back(u, v);
    }
    vector<pair<int, int>> queries;
    set<pair<int, int>> queriesSet;
    for (int i = 0; i < K; ++i) {
        int u, v;
        cin >> u >> v;
        u--, v--;
        if (u > v) {
            swap(u, v);
        }
        queries.emplace_back(u, v);
        queriesSet.emplace(u, v);
    }
    UnionFind dsu(N);
    int cnt = N;
    for (auto &[u, v] : edges) {
        if (queriesSet.find({u, v}) != queriesSet.end()) continue;
        if (!dsu.same(u, v)) {
            dsu.unite(u, v);
            cnt--;
        }
    }
    vector<int> ans(K);
    for (int i = K - 1; i >= 0; --i) {
        ans[i] = cnt;
        auto &[u, v] = queries[i];
        if (!dsu.same(u, v)) {
            dsu.unite(u, v);
            cnt--;
        }
    }
    for (int x : ans) {
        cout << x << " ";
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

## Tree Coin Collecting I

### Solution 1: binary lifting, bfs, dfs, undirected graph, lca, minimum value on path query, distance on path query

```cpp
const int INF = (1LL << 31) - 1;
int N, Q;

struct Tree {
    int N, LOG;
    vector<vector<pair<int,int>>> adj;
    vector<int> depth, parent, dist, coins;
    vector<vector<int>> up, st;

    Tree(int n) : N(n) {
        LOG = 20;
        adj.assign(N, vector<pair<int, int>>());
        depth.assign(N, 0);
        parent.assign(N, -1);
        dist.assign(N, 0);
        coins.assign(N, INF);
        up.assign(LOG, vector<int>(N, -1));
        st.assign(LOG, vector<int>(N, INF));

    }
    void addEdge(int u, int v, int w = 1) {
        adj[u].emplace_back(v, w);
        adj[v].emplace_back(u, w);
    }
    void preprocess(int root = 0) {
        processCoins();
        dfs(root);
        buildLiftingTable();
    }
    int kthAncestor(int u, int k) const {
        for (int i = 0; i < LOG && u != -1; i++) {
            if ((k >> i) & 1) {
                u = up[i][u];
            }
        }
        return u;
    }
    int lca(int u, int v) const {
        if (depth[u] < depth[v]) swap(u, v);
        // Bring u up to the same depth as v
        u = kthAncestor(u, depth[u] - depth[v]);
        if (u == v) return u;
        // Binary lift both
        for (int i = LOG - 1; i >= 0; i--) {
            if (up[i][u] != up[i][v]) {
                u = up[i][u];
                v = up[i][v];
            }
        }
        // Now parents are equal
        return parent[u];
    }
    int query(int u, int v) const {
        if (depth[u] < depth[v]) swap(u, v);
        int ans = INF;
        // Bring u up to the same depth as v
        int k = depth[u] - depth[v];
        for (int i = 0; i < LOG && u != -1; i++) {
            if ((k >> i) & 1) {
                ans = min(ans, st[i][u]);
                u = up[i][u];
            }
        }
        if (u == v) {
            ans = min(ans, st[0][u]);
            return ans;
        }
        // Binary lift both
        for (int i = LOG - 1; i >= 0; i--) {
            if (up[i][u] != up[i][v]) {
                ans = min(ans, st[i][u]);
                ans = min(ans, st[i][v]);
                u = up[i][u];
                v = up[i][v];
            }
        }
        ans = min(ans, st[1][u]);
        ans = min(ans, st[1][v]);
        return ans;
    }
    int distance(int u, int v) const {
        int a = lca(u, v);
        return dist[u] + dist[v] - 2 * dist[a];
    }
private:
    void processCoins() {
        queue<pair<int, int>> q;
        for (int i = 0; i < N; i++) {
            if (!coins[i]) q.emplace(i, 0);
        }
        while (!q.empty()) {
            auto [u, d] = q.front();
            q.pop();
            for (auto [v, w] : adj[u]) {
                if (coins[v] != INF) continue;
                coins[v] = d + w;
                q.emplace(v, d + w);
            }
        }
    }
    void dfs(int u, int p = -1) {
        parent[u] = p;
        up[0][u] = p;
        st[0][u] = coins[u];
        for (auto &[v, w] : adj[u]) {
            if (v == p) continue;
            depth[v] = depth[u] + 1;
            dist[v] = dist[u] + w;
            dfs(v, u);
        }
    }
    void buildLiftingTable() {
        for (int i = 1; i < LOG; i++) {
            for (int j = 0; j < N; j++) {
                if (up[i - 1][j] == -1) continue;
                up[i][j] = up[i - 1][up[i - 1][j]];
                st[i][j] = min(st[i - 1][j], st[i - 1][up[i - 1][j]]);
            }
        }
    }
};

void solve() {
    cin >> N >> Q;
    Tree tree(N);
    for (int i = 0; i < N; i++) {
        int x;
        cin >> x;
        if (x == 1) {
            tree.coins[i] = 0;
        }
    }
    for (int i = 0; i < N - 1; i++) {
        int u, v;
        cin >> u >> v;
        u--; v--;
        tree.addEdge(u, v);
    }
    tree.preprocess();
    while (Q--) {
        int u, v;
        cin >> u >> v;
        u--; v--;
        int minCoinDistance = tree.query(u, v);
        int dist = tree.distance(u, v);
        int ans = dist + 2 * minCoinDistance;
        cout << ans << endl;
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

## Tree Coin Collecting II

### Solution 1:

```cpp
```

## Tree Isomorphism I

### Solution 1:

```cpp
```

## Tree Isomorphism II

### Solution 1:

```cpp
```

## Flight Route Requests

### Solution 1:

```cpp
```

## Critical Cities

### Solution 1:

```cpp
```

## Visiting Cities

### Solution 1:

This is a crazy hard problem, involving multiple dijkstra and counting paths. 

```cpp
```

## Graph Coloring

### Solution 1:

```cpp
```

## Bus Companies

### Solution 1: Dijkstra, directed graph, shortest path, bipartite graph

The key idea is that each company or “hub” lets you travel between any pair of cities it connects to. If you draw this, you get a star-shaped graph: the company node in the center, connected to k cities. The trick is realizing that once you’ve paid the cost to access the hub, you can move freely (or cheaply) between any of the cities in that star.

To model this, use a directed graph:
- From each city → hub, add an edge with weight equal to the company’s ticket cost (you pay once to “enter” the hub).
- From the hub → each city, add an edge with weight 0 (you can now go to any connected city for free).

Why does this work with Dijkstra?

Whenever you see a structure where:
(a) A service covers a group of nodes,
(b) There’s a fixed cost to enter the service, and
(c) Travel within that group is free or uniformly cheap,
you can model it by adding a node for the service, connecting it to the group with directed edges as above. Then, standard shortest-path algorithms like Dijkstra will work perfectly on the augmented graph.

```cpp
const int64 INF = numeric_limits<int64>::max();
int N, M;
vector<int64> costs;
vector<int64> dist;
vector<vector<pair<int, int64>>> adj;

void solve() {
    cin >> N >> M;
    costs.resize(M);
    dist.assign(N + M, INF);
    dist[0] = 0;
    adj.assign(N + M, vector<pair<int, int64>>());
    for (int i = 0; i < M; i++) {
        cin >> costs[i];
    }
    for (int i = 0; i < M; i++) {
        int k;
        cin >> k;
        int company = N + i;
        for (int j = 0; j < k; j++) {
            int city;
            cin >> city;
            city--;
            adj[city].emplace_back(company, costs[i]);
            adj[company].emplace_back(city, 0);
        }
    }
    priority_queue<pair<int64, int>, vector<pair<int64, int>>, greater<pair<int64, int>>> minheap;
    minheap.emplace(0, 0); // start city 0
    while (!minheap.empty()) {
        auto [c, u] = minheap.top();
        minheap.pop();
        for (auto [v, w] : adj[u]) {
            if (c + w < dist[v]) {
                dist[v] = c + w;
                minheap.emplace(c + w, v);
            }
        }
    }
    for (int i = 0; i < N; i++) {
        cout << dist[i] << " ";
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

## Split into Two Paths

### Solution 1:

```cpp
```

## Network Renovation

### Solution 1:

Need to add edges so that the graph is 2-edge connected

```cpp
```

## Forbidden Cities

### Solution 1:

Finding which nodes are cut vertices or articulation points
Determining if c is in the simple path from a to b.

If it is a cut vertex and c is in the simple path, the answer is NO, otherwise it is YES

```cpp

```

## Creating Offices

### Solution 1:

```cpp
```

## New Flight Routes

### Solution 1: directed graph, strongly connected components, condensattion dag graph, pairing sources and sinks to add minimum edges, kosaraju's algorithm

```cpp
vector<int> order;
vector<bool> vis, seen;
vector<int> comp, rep;
vector<vector<int>> adj, tadj;
vector<int> outdeg, indeg;
vector<vector<int>> dag;

// similar to topological ordering of nodes for graph
void dfs1(int u) {
	if (vis[u]) return;
	vis[u] = true;
	for (int v : adj[u]) {
		dfs1(v);
	}
	order.push_back(u);
}

// assigning components to nodes with transpose graph
void dfs2(int u, int c) {
	if (comp[u] != -1) return;
	comp[u] = c;
	for (int v : tadj[u]) {
		dfs2(v, c);
	}
}

int dfs(int u) {
    if (seen[u]) return -1;
    vector<pair<int, int>> st = {{u, 0}};
    seen[u] = true;
    while (!st.empty()) {
        auto &[v, i] = st.back();

        if (outdeg[v] == 0)
            return v;

        if (i == (int)dag[v].size()) {
            st.pop_back();
        } else {
            int w = dag[v][i++];

            if (!seen[w]) {
                seen[w] = true;
                st.push_back({w, 0});
            }
        }
    }

    return -1;
}

void solve() {
    int N, M;
    cin >> N >> M;
    adj.assign(N, vector<int>());
    tadj.assign(N, vector<int>());
    vector<pair<int, int>> edges;
    for (int i = 0; i < M; ++i) {
        int u, v;
        cin >> u >> v;
        --u, --v;
        adj[u].emplace_back(v);
        tadj[v].emplace_back(u);
        edges.emplace_back(u, v);
    }
    order.clear();
    vis.assign(N, false);
    comp.assign(N, -1);
    rep.clear();
    for (int i = 0; i < N; ++i) {
        if (!vis[i]) dfs1(i);
    }
	reverse(order.begin(), order.end());
	int cur_comp = 0;
	for (int i : order) {
		if (comp[i] == -1) {
            rep.emplace_back(i);
			dfs2(i, cur_comp++);
		}
	}
    if (cur_comp == 1) {
        cout << 0 << endl;
        return;
    }
    dag.assign(cur_comp, vector<int>());
    indeg.assign(cur_comp, 0);
    outdeg.assign(cur_comp, 0);
    for (auto &[a, b]: edges) {
        int u = comp[a], v = comp[b];
        if (u == v) continue;
        dag[u].emplace_back(v);
        outdeg[u]++;
        indeg[v]++;
    }
    seen.assign(cur_comp, false);
    vector<int> sources, sinks;
    vector<int> unmatchedSources;
    for (int u = 0; u < cur_comp; ++u) {
        if (indeg[u] == 0) {
            int t = dfs(u);
            if (t == -1) {
                unmatchedSources.emplace_back(u);
            } else {
                sources.emplace_back(u);
                sinks.emplace_back(t);
            }
        }
    }
    int paired = sources.size();
    for (int u : unmatchedSources) {
        sources.emplace_back(u);
    }
    for (int u = 0; u < cur_comp; ++u) {
        if (outdeg[u] == 0 && !seen[u]) {
            sinks.emplace_back(u);
        }
    }
    int S = sources.size();
    int T = sinks.size();
    int common = min(S, T);
    vector<pair<int, int>> added;
    for (int i = 0; i < paired; ++i) {
        int j = (i + 1) % paired;
        added.emplace_back(sinks[i], sources[j]);
    }
    for (int i = paired; i < common; ++i) {
        added.emplace_back(sinks[i], sources[i]);
    }
    for (int i = common; i < S; ++i) {
        added.emplace_back(sinks[0], sources[i]);
    }
    for (int i = common; i < T; ++i) {
        added.emplace_back(sinks[i], sources[0]);
    }
    int ans = added.size();
    cout << ans << endl;
    for (auto &[u, v] : added) {
        cout << rep[u] + 1 << " " << rep[v] + 1 << endl;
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
