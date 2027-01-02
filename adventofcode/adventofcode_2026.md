# Advent of Code 2026

## Table of contents

| Day | Puzzle | Algorithmic concepts |
| --- | --- | --- |
| 1 | [Dusty Shed](#day-1) | Frequency counting, sorting |
| 2 | [Fulminating Farmland](#day-2) | Cyclic indexing, simulation, counting |
| 3 | [Foggy Forest](#day-3) | Grid enumeration, vector rotation |
| 4 | [Perilous Pier](#day-4) | String periodicity, wildcards, modular indexing |
| 5 | [Rhythmic Factory](#day-5) | Operation simulation, DFS, reachability |
| 6 | [Obscured Airfield](#day-6) | Multi-source BFS, Manhattan distances, grid symmetries |
| 7 | [Lava Flows](#day-7) | Dependency graphs, DFS, sparse Gaussian elimination |
| 8 | [Word Pass](#day-8) | String simulation, triangular numbers, index mapping |
| 9 | [Peaceful Parlor](#day-9) | Bitmasks, constraint propagation, backtracking |
| 10 | [Icy Expanse](#day-10) | Grid BFS, product states, A* search |
| 11 | [Sprawling Warehouse](#day-11) | Instruction simulation, inverse transformations, interval merging |
| 12 | [Unfathomable Workshop](#day-12) | Recursive graph compression, memoization, Dijkstra’s algorithm |

[Official Advent of Code 2026 puzzles](https://adventofcode.com/2026)

## Day 1

### Part 1

**Tags** · frequency counting, sorting

Count the occurrences of each ID, sort the observed IDs by decreasing frequency, and multiply the first three IDs.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;
using int64 = long long;

const int MAXN = 1'000;
int freq[MAXN];

void solve() {
    int x;
    while (cin >> x) {
        freq[x]++;
    }
    vector<pair<int, int>> values;
    for (int i = 0; i < MAXN; ++i) {
        if (freq[i] == 0) continue;
        values.emplace_back(freq[i], i);
    }
    sort(values.rbegin(), values.rend());
    int64 ans = 1LL * values[0].second * values[1].second * values[2].second;
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

### Part 2

**Tags** · frequency counting, sorting

Sort the observed IDs by increasing frequency and multiply the three least frequent IDs. IDs that never occur are skipped.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;
using int64 = long long;

const int MAXN = 1'000;
int freq[MAXN];

void solve() {
    int x;
    while (cin >> x) {
        freq[x]++;
    }
    vector<pair<int, int>> values;
    for (int i = 0; i < MAXN; ++i) {
        if (freq[i] == 0) continue;
        values.emplace_back(freq[i], i);
    }
    sort(values.begin(), values.end());
    int64 ans = 1LL * values[0].second * values[1].second * values[2].second;
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

## Day 2

### Part 1

**Tags** · simulation, modular indexing

Follow the robot’s instructions in order. For each requested color, move forward at least one step and use modular indexing to find its next occurrence in the six-color cycle.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

string colors = "roygbv";

void solve() {
    string line;
    cin >> line;
    int N = colors.size();
    int pos = 0;
    for (char c : line) {
        pos++;
        while (colors[pos % N] != c) {
            pos++;
        }
    }
    cout << pos << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

### Part 2

**Tags** · frequency counting, greedy ordering, modular indexing

Count requests for each color and visit them in groups in reverse cycle order, starting with red. Repeated requests for the same color take a full lap, and the reverse order favors long forward jumps when the color changes.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

string colors = "roygbv", order = "rvbgyo";
map<char, int> counts;

void solve() {
    string line;
    cin >> line;
    for (char c : line) {
        counts[c]++;
    }
    int N = colors.size();
    int pos = 0;
    for (char c : order) {
        while (counts[c]--) {
            pos++;
            while (colors[pos % N] != c) {
                pos++;
            }
        }
    }
    cout << pos << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

## Day 3

### Part 1

**Tags** · grid enumeration, axis-aligned geometry

Treat each pair of trees in the same row as the top edge of a square. Their horizontal separation gives the row offset for the two bottom corners.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

const char TREE = '#', EMPTY = '.';
vector<vector<char>> grid;
int R, C;

bool in_bounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

void solve() {
    string line;
    while (cin >> line) {
        grid.emplace_back(vector<char>(line.begin(), line.end()));
    }
    R = grid.size(), C = grid[0].size();
    int ans = 0;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] == EMPTY) continue;
            for (int nc = c + 1; nc < C; ++nc) {
                if (grid[r][nc] == EMPTY) continue;
                int dr = nc - c;
                int nr = r + dr;
                if (!in_bounds(nr, nc)) continue;
                if (grid[nr][c] == EMPTY || grid[nr][nc] == EMPTY) continue;
                ++ans;
            }
        }
    }
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

### Part 2

**Tags** · grid enumeration, vector rotation

Choose two trees as a side running right and optionally down. Rotate the side vector by 90 degrees to locate the other two corners, then check that both are in bounds and contain trees.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

const char TREE = '#', EMPTY = '.';
vector<vector<char>> grid;
int R, C;

bool in_bounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

void solve() {
    string line;
    while (cin >> line) {
        grid.emplace_back(vector<char>(line.begin(), line.end()));
    }
    R = grid.size(), C = grid[0].size();
    int ans = 0;
    for (int r1 = 0; r1 < R; ++r1) {
        for (int c1 = 0; c1 < C; ++c1) {
            if (grid[r1][c1] == EMPTY) continue;
            for (int r2 = r1; r2 < R; ++r2) {
                for (int c2 = c1 + 1; c2 < C; ++c2) { 
                    if (grid[r2][c2] == EMPTY) continue;
                    int dr = r2 - r1;
                    int dc = c2 - c1;
                    int nr1 = r1 + dc;
                    int nc1 = c1 - dr;
                    int nr2 = r2 + dc;
                    int nc2 = c2 - dr;
                    if (!in_bounds(nr1, nc1) || !in_bounds(nr2, nc2)) continue;
                    if (grid[nr1][nc1] == EMPTY || grid[nr2][nc2] == EMPTY) continue;
                    ++ans;
                }
            }
        }
    }
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

## Day 4

### Part 1

**Tags** · string periodicity, wildcards, modular indexing

Try period lengths in increasing order for each barcode. A period works when all known characters in each index residue class agree. Sum the shortest valid periods.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

bool satisfies(const string &s, int i) {
    vector<char> prv(i, '?');
    int N = s.size();
    for (int j = 0; j < N; ++j) {
        int idx = j % i;
        if (s[j] == '?') continue;
        if (prv[idx] != '?' && prv[idx] != s[j]) return false;
        prv[idx] = s[j];
    }
    return true;
}

int calc(const string &s) {
    int N = s.size();
    for (int i = 1; i < N; ++i) {
        if (satisfies(s, i)) {
            return i;
        }
    }
    return N;
}

void solve() {
    int ans = 0;
    string s;
    while (cin >> s) {
        int cand = calc(s);
        ans += cand;
    }
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

### Part 2

**Tags** · concatenation, string periodicity, wildcards

Concatenate the barcode rows and run the same period check once on the whole string, so a repeating pattern can continue across row boundaries.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

bool satisfies(const string &s, int i) {
    vector<char> prv(i, '?');
    int N = s.size();
    for (int j = 0; j < N; ++j) {
        int idx = j % i;
        if (s[j] == '?') continue;
        if (prv[idx] != '?' && prv[idx] != s[j]) return false;
        prv[idx] = s[j];
    }
    return true;
}

int calc(const string &s) {
    int N = s.size();
    for (int i = 1; i < N; ++i) {
        if (satisfies(s, i)) {
            return i;
        }
    }
    return N;
}

void solve() {
    int ans = 0;
    string s, t;
    while (cin >> t) {
        s.insert(s.end(), t.begin(), t.end());
    }
    ans = calc(s);
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

## Day 5

### Part 1

**Tags** · operation simulation, backtracking, deduplication

Starting at zero, simulate every sequence of one to three microwave button presses. Sort and deduplicate the results before summing them.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;
using int64 = long long;

int N;
vector<int64> numbers;
vector<string> operations;
int64 cur;

int64 convertToOct(int64 value) {
    string res = "";
    while (value > 0) {
        res += (value % 8) + '0';
        value /= 8;
    }
    reverse(res.begin(), res.end());
    return !res.empty() ? stoll(res) : 0;
}

int64 operate(int64 value, string op) {
    if (op == "bksp") {
        value /= 10;
        return value;
    }
    if (op == "oct") {
        return convertToOct(value);
    }
    if (op[0] == '/') {
        int64 divisor = stoll(op.substr(1));
        return value / divisor;
    }
    if (op[0] == '*') {
        int64 multiplier = stoll(op.substr(1));
        return value * multiplier;
    }
    if (op.find("->") != string::npos) {
        int pos = op.find("->");
        int64 source = stoll(op.substr(0, pos));
        int64 target = stoll(op.substr(pos + 2));
        string cand = to_string(value);
        for (int i = 0; i < cand.size(); ++i) {
            if (cand[i] - '0' == source) {
                cand[i] = '0' + target;
            }
        }
        return stoll(cand); 
    }
    int64 addend = stoll(op);
    return value * 10 + addend;
}

void dfs(int cnt) {
    if (cnt > 0) {
        numbers.emplace_back(cur);
    }
    if (cnt == 3) return;
    for (int i = 0; i < N; i++) {
        // Example operation on cur
        int64 prv = cur;
        cur = operate(cur, operations[i]);
        dfs(cnt + 1);
        cur = prv; // Backtrack
    }
}

void solve() {
    string token;
    while (getline(cin, token, '[')) {
        if (getline(cin, token, ']')) {
            operations.emplace_back(token);
        }
    }
    N = operations.size();
    cur = 0;
    dfs(0);
    sort(numbers.begin(), numbers.end());
    numbers.erase(unique(numbers.begin(), numbers.end()), numbers.end());
    int64 ans = accumulate(numbers.begin(), numbers.end(), 0ll);
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

### Part 2

**Tags** · implicit graph, DFS, reachability

Treat each display value as a state and each button press as an edge. Explore from zero with DFS, skipping results above 9999 and marking each reached value once before summing.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;


const int THRESHOLD = 9999;
int N;
vector<string> operations;
int cur;
bool vis[THRESHOLD + 1];

int convertToOct(int value) {
    string res = "";
    while (value > 0) {
        res += (value % 8) + '0';
        value /= 8;
    }
    reverse(res.begin(), res.end());
    return !res.empty() ? stoll(res) : 0;
}

int operate(int value, string op) {
    if (op == "bksp") {
        value /= 10;
        return value;
    }
    if (op == "oct") {
        return convertToOct(value);
    }
    if (op[0] == '/') {
        int divisor = stoi(op.substr(1));
        return value / divisor;
    }
    if (op[0] == '*') {
        int multiplier = stoi(op.substr(1));
        return value * multiplier;
    }
    if (op.find("->") != string::npos) {
        int pos = op.find("->");
        int source = stoi(op.substr(0, pos));
        int target = stoi(op.substr(pos + 2));
        string cand = to_string(value);
        for (int i = 0; i < cand.size(); ++i) {
            if (cand[i] - '0' == source) {
                cand[i] = '0' + target;
            }
        }
        return stoi(cand); 
    }
    int addend = stoi(op);
    return value * 10 + addend;
}

void dfs() {
    if (vis[cur]) return;
    vis[cur] = true;
    for (int i = 0; i < N; i++) {
        // Example operation on cur
        int prv = cur;
        cur = operate(cur, operations[i]);
        if (cur > THRESHOLD) {
            cur = prv;
            continue;
        }
        dfs();
        cur = prv; // Backtrack
    }
}

void solve() {
    string token;
    while (getline(cin, token, '[')) {
        if (getline(cin, token, ']')) {
            operations.emplace_back(token);
        }
    }
    N = operations.size();
    cur = 0;
    dfs();
    int ans = 0;
    for (int i = 0; i <= THRESHOLD; ++i) {
        if (vis[i]) ans += i;
    }
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

## Day 6

### Part 1

**Tags** · graph degrees, multi-source BFS

Build the undirected grid graph and start BFS at every vertex whose degree differs from four. The last vertex reached lies farthest from the boundary.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

int N;

vector<vector<int>> adj;
vector<int> nodes, deg;
vector<bool> vis;

int get_index(int val) {
    return lower_bound(nodes.begin(), nodes.end(), val) - nodes.begin();
}

void solve() {
    string line;
    vector<pair<int, int>> edges;
    while (getline(cin, line)) {
        int pos = line.find('-');
        string left = line.substr(0, pos);
        string right = line.substr(pos + 1);
        int u = stoi(left);
        istringstream iss(right);
        string token;
        nodes.emplace_back(u);
        while (getline(iss, token, ',')) {
            int v = stoi(token);
            edges.emplace_back(u, v);
            nodes.emplace_back(v);
        }
    }
    sort(nodes.begin(), nodes.end());
    nodes.erase(unique(nodes.begin(), nodes.end()), nodes.end());
    N = nodes.size();
    adj.assign(N, vector<int>());
    deg.assign(N, 0);
    vis.assign(N, false);
    for (auto [ui, vi] : edges) {
        int u = get_index(ui), v = get_index(vi);
        adj[u].emplace_back(v);
        adj[v].emplace_back(u);
        deg[u]++;
        deg[v]++;
    }
    queue<int> q;
    for (int i = 0; i < N; ++i) {
        if (deg[i] != 4) {
            q.emplace(i); // on the edge of the grid
            vis[i] = true;
        }
    }
    int idx = -1;
    while (!q.empty()) {
        int sz = q.size();
        while (sz--) {
            int u = q.front();
            q.pop();
            idx = u;
            for (int v : adj[u]) {
                if (!vis[v]) {
                    vis[v] = true;
                    q.emplace(v);
                }
            }
        }
    }
    int ans = nodes[idx];
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

### Part 2

**Tags** · BFS, Manhattan distances, rotations and reflections

Use BFS to find two adjacent degree-two corners and recover local coordinates from the distances to them. Try the eight grid orientations and align them with the three known light positions to locate light 2026.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

int N, L;
vector<vector<int>> adj;
vector<int> nodes, deg;

struct Cell {
    int x, y;
    Cell(int x = 0, int y = 0) : x(x), y(y) {}
};

int get_index(int val) {
    return lower_bound(nodes.begin(), nodes.end(), val) - nodes.begin();
}

int bfs(int src) {
    queue<int> q;
    q.emplace(src);
    vector<bool> vis(N, false);
    vis[src] = true;
    L = 0;
    while (!q.empty()) {
        int sz = q.size();
        while (sz--) {
            int u = q.front();
            q.pop();
            if (u != src && deg[u] == 2) {
                return u;
            }
            for (int v : adj[u]) {
                if (!vis[v]) {
                    vis[v] = true;
                    q.emplace(v);
                }
            }
        }
        L++;
    }
    return src; 
}

int get_distance(int u, int v) {
    queue<int> q;
    q.emplace(u);
    vector<bool> vis(N, false);
    vis[u] = true;
    int dist = 0;
    while (!q.empty()) {
        int sz = q.size();
        while (sz--) {
            int u = q.front();
            q.pop();
            if (u == v) return dist;
            for (int w : adj[u]) {
                if (!vis[w]) {
                    vis[w] = true;
                    q.emplace(w);
                }
            }
        }
        dist++;
    }
    return -1; // if v is not reachable from u
}

pair<int, int> get_local_coordinates(int corner1, int corner2, int idx) {
    int dist1 = get_distance(corner1, idx);
    int dist2 = get_distance(corner2, idx);
    int x = (L + dist1 - dist2) / 2, y = (-L + dist1 + dist2) / 2;
    return {x, y};
}

vector<pair<int, int>> transformations(int x, int y) {
    return {{x, y}, {x, -y}, {-x, y}, {-x, -y}, {y, x}, {y, -x}, {-y, x}, {-y, -x}};
}

void solve() {
    string line;
    vector<pair<int, int>> edges;
    while (getline(cin, line)) {
        int pos = line.find('-');
        string left = line.substr(0, pos);
        string right = line.substr(pos + 1);
        int u = stoi(left);
        istringstream iss(right);
        string token;
        nodes.emplace_back(u);
        while (getline(iss, token, ',')) {
            int v = stoi(token);
            edges.emplace_back(u, v);
            nodes.emplace_back(v);
        }
    }
    sort(nodes.begin(), nodes.end());
    nodes.erase(unique(nodes.begin(), nodes.end()), nodes.end());
    N = nodes.size();
    adj.assign(N, vector<int>());
    deg.assign(N, 0);
    for (auto [ui, vi] : edges) {
        int u = get_index(ui), v = get_index(vi);
        adj[u].emplace_back(v);
        adj[v].emplace_back(u);
        deg[u]++, deg[v]++;
    }
    int corner1 = -1, corner2 = -1;
    for (int i = 0; i < N; ++i) {
        if (deg[i] == 2) {
            corner1 = i;
            corner2 = bfs(i);
            break;
        }
    }
    int idx = get_index(1);
    auto [x1, y1] = get_local_coordinates(corner1, corner2, idx);
    idx = get_index(2);
    auto [x2, y2] = get_local_coordinates(corner1, corner2, idx);
    idx = get_index(3);
    auto [x3, y3] = get_local_coordinates(corner1, corner2, idx);
    idx = get_index(2026);
    auto [x, y] = get_local_coordinates(corner1, corner2, idx);
    Cell cell1(47, 30), cell2(29, 59), cell3(56, 35);
    vector<pair<int, int>> t1 = transformations(x1, y1), t2 = transformations(x2, y2), t3 = transformations(x3, y3);
    vector<pair<int, int>> target = transformations(x, y);
    for (int i = 0; i < 8; ++i) {
        auto [rx1, ry1] = t1[i];
        auto [rx2, ry2] = t2[i];
        auto [rx3, ry3] = t3[i];
        auto [rtx, rty] = target[i];
        int tx = cell1.x - rx1, ty = cell1.y - ry1;
        bool point_2 = (rx2 + tx == cell2.x && ry2 + ty == cell2.y);
        if (!point_2) continue;
        bool point_3 = (rx3 + tx == cell3.x && ry3 + ty == cell3.y);
        if (!point_3) continue;
        int target_x = rtx + tx, target_y = rty + ty;
        cout << target_x << "," << target_y << endl;
        return;
    }
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

## Day 7

### Part 1

**Tags** · regex parsing, dependency graph, DFS

Parse absolute positions, relative offsets, and midpoints. Starting at `SHOVEL`, visit each dependency before evaluating the location that refers to it.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

regex absolute(R"((\S+) is at ([+-]?\d+),([+-]?\d+))");
regex relative(R"((\S+) is ([+-]?\d+),([+-]?\d+) from (\S+))");
regex between(R"((\S+) is between (\S+) and (\S+))");

struct Node {
    string name;
    int x = 0, y = 0;

    Node(string name, int x = 0, int y = 0) : name(name), x(x), y(y) {}

    virtual ~Node() = default;
};

struct RelativeNode : Node {
    int dx, dy;
    string from;

    RelativeNode(string name, int dx, int dy, string from) : Node(name), dx(dx), dy(dy), from(from) {}
};

struct BetweenNode : Node {
    string a, b;

    BetweenNode(string name, string a, string b) : Node(name), a(a), b(b) {}
};

int N;
map<string, unique_ptr<Node>> nodes;
vector<string> names;
vector<vector<int>> adj;
vector<bool> vis;

int get_index(const string &name) {
    return lower_bound(names.begin(), names.end(), name) - names.begin();
}

string get_name(int index) {
    return names[index];
}

void dfs(int u) {
    if (vis[u]) return;
    vis[u] = true;
    for (int v : adj[u]) {
        dfs(v);
    }
    Node *node = nodes[get_name(u)].get();
    if (auto *r = dynamic_cast<RelativeNode *>(node)) {
        Node *from_node = nodes[r->from].get();
        r->x = from_node->x + r->dx;
        r->y = from_node->y + r->dy;
    } else if (auto *b = dynamic_cast<BetweenNode *>(node)) {
        Node *a_node = nodes[b->a].get();
        Node *b_node = nodes[b->b].get();
        b->x = (a_node->x + b_node->x) / 2;
        b->y = (a_node->y + b_node->y) / 2;
    }
}

void solve() {
    string line;
    smatch m;
    while (getline(cin, line)) {
        if (regex_match(line, m, absolute)) {
            string name = m[1].str();
            int x = stoi(m[2].str());
            int y = stoi(m[3].str());
            nodes[name] = make_unique<Node>(name, x, y);
            names.emplace_back(name);
        }
        else if (regex_match(line, m, relative)) {
            string name = m[1].str();
            int dx = stoi(m[2].str());
            int dy = stoi(m[3].str());
            string from = m[4].str();
            nodes[name] = make_unique<RelativeNode>(name, dx, dy, from); // RelativeNode
            names.emplace_back(name);
        }
        else if (regex_match(line, m, between)) {
            string name = m[1].str();
            string a = m[2].str();
            string b = m[3].str();
            nodes[name] = make_unique<BetweenNode>(name, a, b); // BetweenNode
            names.emplace_back(name);
        }
    }
    sort(names.begin(), names.end());
    names.erase(unique(names.begin(), names.end()), names.end());
    N = names.size();
    adj.assign(N, vector<int>());
    vis.assign(N, false);
    for (const auto &[name, node] : nodes) {
        if (auto *r = dynamic_cast<RelativeNode *>(node.get())) {
            int u = get_index(r->name);
            int v = get_index(r->from);
            adj[u].emplace_back(v);
        }
        else if (auto *b = dynamic_cast<BetweenNode *>(node.get())) {
            int u = get_index(b->name);
            int v = get_index(b->a);
            int w = get_index(b->b);
            adj[u].emplace_back(v);
            adj[u].emplace_back(w);
        }
    }
    int src = get_index("SHOVEL");
    dfs(src);
    cout << nodes[get_name(src)]->x << "," << nodes[get_name(src)]->y << "\n";
}   

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

### Part 2

**Tags** · linear equations, sparse Gaussian elimination, exact arithmetic

Write each location rule as a linear equation with paired right-hand sides for the two coordinates. Eliminate other variables before the target using integer row operations, then express the target coordinates as reduced fractions.

<!-- Original source has no final newline. -->

```cpp
#include <bits/stdc++.h>
using namespace std;

using int64 = long long;
using int128 = __int128_t; // GCC/Clang extension for safe intermediate products

struct Equation {
    map<int, int64> terms;
    int64 x = 0, y = 0;
};

int128 gcd128(int128 a, int128 b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        int128 r = a % b;
        a = b;
        b = r;
    }
    return a;
}

int64 narrow(int128 n) {
    // Keep values in a symmetric 64-bit range so products and their
    // differences always fit in signed 128-bit intermediate arithmetic.
    constexpr int64 limit = numeric_limits<int64>::max();
    if (n < -int128(limit) || n > int128(limit)) {
        throw overflow_error("Coefficient exceeds the supported integer range");
    }
    return static_cast<int64>(n);
}

void addTerm(Equation &eq, int v, int64 coefficient) {
    auto &a = eq.terms[v];
    a = narrow(int128(a) + coefficient);
    if (a == 0) eq.terms.erase(v);
}

// Eliminate pivot from row using base, with no fractional arithmetic.
// If row contains a*P and base contains b*P, compute:
//        (b/g)*row - (a/g)*base, where g = gcd(a,b).
void eliminate(Equation &row, const Equation &base, int pivot) {
    int64 a = row.terms.at(pivot);
    int64 b = base.terms.at(pivot);
    int64 g = static_cast<int64>(gcd128(a, b));
    int64 u = b / g;
    int64 v = a / g;

    map<int, int128> terms;
    for (const auto &[id, c] : row.terms) {
        terms[id] = int128(u) * c;
    }
    for (const auto &[id, c] : base.terms) {
        terms[id] -= int128(v) * c;
    }

    int128 x = int128(u) * row.x - int128(v) * base.x;
    int128 y = int128(u) * row.y - int128(v) * base.y;

    // Divide out the common factor to reduce coefficient growth.
    int128 d = gcd128(x, y);
    for (const auto &[id, c] : terms) {
        d = gcd128(d, c);
        if (d == 1) break;
    }
    if (d == 0) d = 1;

    row.terms.clear();
    for (const auto &[id, c] : terms) {
        if (c != 0) row.terms[id] = narrow(c / d);
    }
    row.x = narrow(x / d);
    row.y = narrow(y / d);
}

pair<int64, int64> parsePoint(const string &s) {
    size_t comma = s.find(',');
    return {
        narrow(stoll(s.substr(0, comma))),
        narrow(stoll(s.substr(comma + 1)))
    };
}

string fraction(int64 a, int64 b) {
    int64 d = static_cast<int64>(gcd128(a, b));
    a /= d;
    b /= d;
    if (b < 0) {
        a = -a;
        b = -b;
    }
    if (b == 1) return to_string(a);
    return to_string(a) + "/" + to_string(b);
}

int main(int argc, char **argv) try {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    string target = argc > 1 ? argv[1] : "X";
    unordered_map<string, int> ids;
    vector<Equation> equations;

    auto getId = [&](const string &name) -> int {
        auto it = ids.find(name);
        if (it != ids.end()) return it->second;
        int id = static_cast<int>(ids.size());
        ids[name] = id;
        return id;
    };

    string line;
    while (getline(cin, line)) {
        istringstream in(line);
        string name, is, type;
        if (!(in >> name >> is >> type)) continue;

        int u = getId(name);
        Equation eq;

        if (type == "at") {
            string coords;
            in >> coords;
            tie(eq.x, eq.y) = parsePoint(coords);
            addTerm(eq, u, 1);
        } else if (type == "between") {
            string a, andWord, b;
            in >> a >> andWord >> b;
            addTerm(eq, u, 2);
            addTerm(eq, getId(a), -1);
            addTerm(eq, getId(b), -1);
        } else {
            string from, a;
            in >> from >> a;
            tie(eq.x, eq.y) = parsePoint(type);
            addTerm(eq, u, 1);
            addTerm(eq, getId(a), -1);
        }
        equations.push_back(move(eq));
    }

    if (!ids.count(target)) {
        cout << "Unknown location " << target << '\n';
        return 0;
    }

    int t = ids.at(target);
    vector<optional<Equation>> basis(ids.size());

    // Sparse Gaussian elimination directly on the original equations.
    // Always choose other variables before the target.
    for (Equation &original : equations) {
        Equation row = move(original);
        bool stored = false;

        while (!row.terms.empty()) {
            auto it = row.terms.begin();
            if (it->first == t && row.terms.size() > 1) ++it;
            int pivot = it->first;

            if (basis[pivot].has_value()) {
                eliminate(row, *basis[pivot], pivot);
            } else {
                basis[pivot] = move(row);
                stored = true;
                break;
            }
        }

        if (!stored && (row.x != 0 || row.y != 0)) {
            throw runtime_error("Inconsistent system");
        }
    }

    if (!basis[t].has_value()) {
        cout << target << " is not uniquely determined.\n";
        return 0;
    }

    // Since t is ordered last, its pivot equation contains only t.
    const Equation &eq = *basis[t];
    int64 a = eq.terms.at(t);
    cout << fraction(eq.x, a) << ',' << fraction(eq.y, a) << '\n';
} catch (const exception &e) {
    cerr << e.what() << '\n';
    return 1;
}
```

## Day 8

### Part 1

**Tags** · string simulation, substring extraction

At zero-based index `pos`, take a block of `pos + 1` characters starting there, reverse it, and append it. Repeat until the string covers the requested range, then extract the substring using a zero-based start.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

void solve() {
    string line, seed;
    int password_start, password_length;
    cin >> line >> seed;
    cin >> line >> line >> password_start;
    cin >> line >> line >> password_length;
    int password_end = password_start + password_length;
    password_start--;
    int pos = 0;
    while (static_cast<int>(seed.size()) < password_end) {
        string s = seed.substr(pos, pos + 1);
        reverse(s.begin(), s.end());
        seed += s;
        pos++;
    }
    cout << seed.substr(password_start, password_length) << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

### Part 2

**Tags** · triangular numbers, reverse index mapping

For each requested position after the large offset, use triangular numbers to find which appended block contains it. Map the position back through that reversed block until it reaches the original seed.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;
using int64 = long long;

const int64 OFFSET = 100'000'000'000'000;

void solve() {
    string line, seed;
    int64 password_start, password_length;
    cin >> line >> seed;
    cin >> line >> line >> password_start;
    cin >> line >> line >> password_length;
    password_start += OFFSET - 1;
    int64 password_end = password_start + password_length;
    string ans;
    int N = seed.size();
    for (int64 i = password_start; i < password_end; ++i) {
        int64 p = i;
        while (p >= N) {
            int64 n = floor((sqrtl(1.0L + 8.0L * (p - N)) - 1) / 2);
            while (p >= N + (n + 1) * (n + 2) / 2) {
                n++;
            }
            while (p < N + n * (n + 1) / 2) {
                n--;
            }
            int64 B = N + n * (n + 1) / 2;
            p = 2 * n - (p - B);
        }
        ans += seed[p];
    }
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

## Day 9

### Part 1

**Tags** · grid simulation, bitmasks, work queue

Use four-bit masks to track required and possible connections around each empty tile. Place a trace when the selected mask identifies a valid shape, revisit neighboring empty tiles, and sum the position-weighted print times.

```cpp
#include <bits/stdc++.h>
#define endl '\n'
using namespace std;
using int64 = long long;

const char OBSTRUCTION = '#', EMPTY = '.';

// Print time in microseconds per character.
map<char, int> print_time = {
    {'|', 2},
    {'-', 3},
    {'F', 5},
    {'7', 7},
    {'L', 11},
    {'J', 13},
};

// Mask bits from high to low: left, right, above, below.
map<int, char> masks = {
    {0b0011, '|'},
    {0b1100, '-'},
    {0b0101, 'F'},
    {0b1001, '7'},
    {0b0110, 'L'},
    {0b1010, 'J'},
};

vector<vector<char>> grid;
int R, C;

bool in_bounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        grid.emplace_back(vector<char>(line.begin(), line.end()));
    }

    R = grid.size();
    C = grid[0].size();

    queue<pair<int, int>> q;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] == EMPTY) {
                q.emplace(r, c);
            }
        }
    }

    while (!q.empty()) {
        vector<pair<int, int>> candidates;

        while (!q.empty()) {
            auto [r, c] = q.front();
            q.pop();
            if (grid[r][c] != EMPTY) continue;

            vector<pair<int, int>> opened;
            int required = 0;
            int possible = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (abs(dr) + abs(dc) != 1) continue;

                    int nr = r + dr, nc = c + dc;
                    if (!in_bounds(nr, nc) || grid[nr][nc] == OBSTRUCTION) continue;

                    const char cell = grid[nr][nc];
                    int bit = 0;
                    if (dr == -1) bit = 0b0010;
                    if (dr == 1)  bit = 0b0001;
                    if (dc == -1) bit = 0b1000;
                    if (dc == 1)  bit = 0b0100;

                    if (cell == EMPTY) {
                        possible |= bit;
                        opened.emplace_back(nr, nc);
                        continue;
                    }

                    if ((dr == -1 && (cell == '|' || cell == '7' || cell == 'F')) ||
                        (dr == 1  && (cell == '|' || cell == 'L' || cell == 'J')) ||
                        (dc == -1 && (cell == '-' || cell == 'F' || cell == 'L')) ||
                        (dc == 1  && (cell == '-' || cell == '7' || cell == 'J'))) {
                        required |= bit;
                        possible |= bit;
                        cerr << "(" << r << ", " << c << ") from (" << nr << ", " << nc
                             << ") " << cell << " required = 0b" << bitset<4>(required) << '\n';
                    }
                }
            }

            const int mask = masks.count(required) ? required : possible;
            if (masks.count(mask)) {
                grid[r][c] = masks[mask];
                candidates.insert(candidates.end(), opened.begin(), opened.end());
            }
        }

        sort(candidates.begin(), candidates.end());
        candidates.erase(unique(candidates.begin(), candidates.end()), candidates.end());

        for (auto [r, c] : candidates) {
            q.emplace(r, c);
        }
    }
    int64 ans = 0;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] == EMPTY || grid[r][c] == OBSTRUCTION) continue;
            int64 pos_factor = r + 1 + 1000 * c;
            ans += 1LL * print_time[grid[r][c]] * pos_factor;
        }
    }
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

### Part 2

**Tags** · constraint propagation, backtracking, cycle detection

Propagate required and forbidden edges so every open cell has degree two. Track partial path endpoints to prevent premature loops, and backtrack on undecided edges until a single loop covers all open cells.

```cpp
#include <bits/stdc++.h>
#define endl '\n'
using namespace std;
using int64 = long long;

const char OBSTRUCTION = '#', EMPTY = '.';

// Print time in microseconds per character.
map<char, int> print_time = {
    {'|', 2},
    {'-', 3},
    {'F', 5},
    {'7', 7},
    {'L', 11},
    {'J', 13},
};

// Mask bits from high to low: left, right, above, below.
map<int, char> masks = {
    {0b0011, '|'},
    {0b1100, '-'},
    {0b0101, 'F'},
    {0b1001, '7'},
    {0b0110, 'L'},
    {0b1010, 'J'},
};

vector<vector<char>> grid;
int R, C;

bool in_bounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

// Bit indices: below, above, right, left. Opposite directions differ by 1.
constexpr int dr[] = {1, -1, 0, 0};
constexpr int dc[] = {0, 0, 1, -1};

int pipe_mask(char cell) {
    for (const auto &[mask, ch] : masks) {
        if (cell == ch) return mask;
    }
    return 0;
}

// Every partial path has two endpoints. Store the other endpoint and
// the number of cells in the path at each end.
struct Search {
    int total = 0;
    vector<int> required, possible, other, length;
    vector<int> pending;
    int step[4];

    Search() : required(R * C), possible(R * C), other(R * C), length(R * C, 1),
               step{C, -C, 1, -1} {
        iota(other.begin(), other.end(), 0);
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                if (grid[r][c] == OBSTRUCTION) continue;
                ++total;
                int u = r * C + c;
                possible[u] = grid[r][c] == EMPTY ? 15 : pipe_mask(grid[r][c]);
                for (int i = 0; i < 4; ++i) {
                    int nr = r + dr[i], nc = c + dc[i];
                    const char neighbor = in_bounds(nr, nc) ? grid[nr][nc] : OBSTRUCTION;
                    const int opposite_bit = 1 << (i ^ 1);
                    const bool connects_back = (pipe_mask(neighbor) & opposite_bit) != 0;
                    const bool can_connect = neighbor == EMPTY || connects_back;
                    if (!can_connect) {
                        possible[u] &= ~(1 << i);
                    }
                }
                pending.emplace_back(u);
            }
        }
    }

    void exclude(int u, int i) {
        int v = u + step[i];
        possible[u] &= ~(1 << i);
        possible[v] &= ~(1 << (i ^ 1));
        pending.emplace_back(u);
        pending.emplace_back(v);
    }

    bool connect(int u, int i) {
        int v = u + step[i];
        if (__builtin_popcount(required[v]) == 2) return false;
        int a = other[u], b = other[v];
        if (a == v && length[u] < total) return false;
        required[u] |= 1 << i;
        required[v] |= 1 << (i ^ 1);
        pending.emplace_back(u);
        pending.emplace_back(v);
        if (a == v) return true;
        int size = length[u] + length[v];
        other[a] = b;
        other[b] = a;
        length[a] = length[b] = size;
        // Adjacent endpoints cannot close a loop while cells remain outside.
        if (size < total) {
            for (int j = 0; j < 4; ++j) {
                if (a + step[j] == b && ((possible[a] & ~required[a]) & (1 << j))) {
                    exclude(a, j);
                }
            }
        }
        return true;
    }

    bool run() {
        // Each cell needs exactly two edges. Propagate one decision at a time.
        while (!pending.empty()) {
            int u = pending.back();
            pending.pop_back();
            int need = __builtin_popcount(required[u]);
            int options = __builtin_popcount(possible[u]);
            if (need > 2 || options < 2 || (required[u] & ~possible[u])) return false;
            int undecided = possible[u] & ~required[u];
            if (!undecided) continue;
            int i = __builtin_ctz(undecided);
            if (need == 2) exclude(u, i);
            else if (options == 2 && !connect(u, i)) return false;
        }

        // Only branch when no more edges are forced.
        for (int u = 0; u < R * C; ++u) {
            int undecided = possible[u] & ~required[u];
            if (!undecided) continue;
            int i = __builtin_ctz(undecided);
            Search branch = *this;
            if (branch.connect(u, i) && branch.run()) return true;
            exclude(u, i);
            return run();
        }
        if (!total) return false;
        for (int u = 0; u < R * C; ++u) {
            if (required[u]) grid[u / C][u % C] = masks.at(required[u]);
        }
        return true;
    }
};

void solve() {
    string line;
    while (getline(cin, line)) {
        grid.emplace_back(vector<char>(line.begin(), line.end()));
    }

    R = grid.size();
    C = grid[0].size();

    if (!Search().run()) {
        cerr << "No single loop found\n";
        return;
    }
    int64 ans = 0;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] == EMPTY || grid[r][c] == OBSTRUCTION) continue;
            int64 pos_factor = r + 1 + 1000 * c;
            ans += 1LL * print_time[grid[r][c]] * pos_factor;
        }
    }
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

## Day 10

### Part 1

**Tags** · grid BFS, shortest paths

Run an independent BFS from each robot to its shelter. Sum the distances within each region and multiply those regional sums.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;
using int64 = long long;

const char ROBOT = '@', CRYSTALS = '#', SHELTER = 'S';
vector<vector<char>> grid;
int R, C;

bool in_bounds(int i, int j) {
    return i >= 0 && i < R && j >= 0 && j < C;
}

int bfs(int si, int sj) {
    queue<pair<int, int>> q;
    q.emplace(si, sj);
    vector<vector<bool>> vis(R, vector<bool>(C, false));
    vis[si][sj] = true;
    int step = 0;

    while (!q.empty()) {
        int sz = q.size();
        while (sz--) {
            auto [i, j] = q.front();
            q.pop();
            if (grid[i][j] == SHELTER) return step;

            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (abs(dr) + abs(dc) != 1) continue;
                    int ni = i + dr, nj = j + dc;
                    if (in_bounds(ni, nj) && !vis[ni][nj] && grid[ni][nj] != CRYSTALS) {
                        vis[ni][nj] = true;
                        q.emplace(ni, nj);
                    }
                }
            }
        }
        step++;
    }
    return step;
}

int solve() {
    string line;
    grid.clear();
    while (getline(cin, line)) {
        if (line.empty()) break;
        vector<char> row(line.begin(), line.end());
        grid.emplace_back(row);
    }
    if (!grid.size()) return 1;
    vector<pair<int, int>> robots;
    R = grid.size();
    C = grid[0].size();
    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < C; ++j) {
            if (grid[i][j] == ROBOT) {
                robots.emplace_back(i, j);
            }
        }
    }
    int ans = 0;
    for (const auto &[i, j] : robots) {
        int cand = bfs(i, j);
        ans += cand;
    }

    return ans;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    int64 res = 1;
    while (true) {
        int cand = solve();
        if (cand == 1) break;
        res *= cand;
    }
    cout << res << endl;
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

### Part 2

**Tags** · reverse BFS, product states, A* search

Precompute how each broadcast moves every robot and run reverse BFS for each pair of robots. Search the joint position state with A*, using the largest exact pair distance as a lower bound on the remaining broadcasts.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;
using int64 = long long;
using uint128 = unsigned __int128;

const char ROBOT = '@', CRYSTALS = '#', SHELTER = 'S';
const int INF = 1e9;
vector<vector<char>> grid;
int R, C, K;

constexpr int dr[] = {1, -1, 0, 0};
constexpr int dc[] = {0, 0, 1, -1};

bool in_bounds(int i, int j) {
    return i >= 0 && i < R && j >= 0 && j < C;
}

// Every robot lives in its own disconnected maze, so positions get compact
// ids within that maze. owner[i][j] is the robot whose maze contains (i, j).
vector<vector<int>> owner, pos_id;
vector<int> sz, start_pos, shelter;
// nxt[robot][pos][dir] is where the robot ends up, pred is the reverse.
vector<vector<array<int, 4>>> nxt;
vector<vector<array<vector<int>, 4>>> pred;
// pair_dist[i][j][a * sz[j] + b] is the fewest broadcasts that put robots
// i and j in their shelters from positions a and b, ignoring other robots.
vector<vector<vector<int>>> pair_dist;
// Bit packing: robot i uses width[i] bits starting at offset[i].
vector<int> width, offset;

struct Hash {
    static uint64_t splitmix64(uint64_t x) {
        x += 0x9e3779b97f4a7c15;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9;
        x = (x ^ (x >> 27)) * 0x94d049bb133111eb;
        return x ^ (x >> 31);
    }
    size_t operator()(uint128 x) const {
        return splitmix64(uint64_t(x) ^ splitmix64(uint64_t(x >> 64)));
    }
};

void build_maze(int robot, int si, int sj) {
    vector<pair<int, int>> cells;
    queue<pair<int, int>> q;
    q.emplace(si, sj);
    owner[si][sj] = robot;
    while (!q.empty()) {
        auto [i, j] = q.front();
        q.pop();
        pos_id[i][j] = cells.size();
        cells.emplace_back(i, j);
        for (int d = 0; d < 4; ++d) {
            int ni = i + dr[d], nj = j + dc[d];
            if (in_bounds(ni, nj) && owner[ni][nj] == -1 && grid[ni][nj] != CRYSTALS) {
                owner[ni][nj] = robot;
                q.emplace(ni, nj);
            }
        }
    }
    int n = cells.size();
    sz.emplace_back(n);
    start_pos.emplace_back(pos_id[si][sj]);
    int shelters = 0;
    for (const auto &[i, j] : cells) {
        if (grid[i][j] == SHELTER) {
            shelter.emplace_back(pos_id[i][j]);
            shelters++;
        }
    }
    assert(shelters == 1);
    // A blocked move leaves the robot where it is.
    nxt.emplace_back(n);
    pred.emplace_back(n);
    for (const auto &[i, j] : cells) {
        int u = pos_id[i][j];
        for (int d = 0; d < 4; ++d) {
            int ni = i + dr[d], nj = j + dc[d];
            int v = in_bounds(ni, nj) && grid[ni][nj] != CRYSTALS ? pos_id[ni][nj] : u;
            nxt[robot][u][d] = v;
            pred[robot][v][d].emplace_back(u);
        }
    }
}

// Backward BFS from (shelter[a], shelter[b]). Moves are not reversible, so
// expand through predecessors under the same broadcast direction.
vector<int> pair_bfs(int a, int b) {
    int n = sz[b];
    vector<int> dist(sz[a] * n, INF);
    queue<int> q;
    int goal = shelter[a] * n + shelter[b];
    dist[goal] = 0;
    q.emplace(goal);
    while (!q.empty()) {
        int u = q.front();
        q.pop();
        int pa = u / n, pb = u % n;
        for (int d = 0; d < 4; ++d) {
            for (int x : pred[a][pa][d]) {
                for (int y : pred[b][pb][d]) {
                    int v = x * n + y;
                    if (dist[v] != INF) continue;
                    dist[v] = dist[u] + 1;
                    q.emplace(v);
                }
            }
        }
    }
    return dist;
}

uint128 encode(const vector<int> &state) {
    uint128 key = 0;
    for (int i = 0; i < K; ++i) {
        key |= uint128(state[i]) << offset[i];
    }
    return key;
}

void decode(uint128 key, vector<int> &state) {
    for (int i = 0; i < K; ++i) {
        state[i] = int(key >> offset[i]) & ((1 << width[i]) - 1);
    }
}

// Max over pairs of the exact pair distance, admissible and consistent since
// any sequence that shelters every robot also shelters every pair.
int heuristic(const vector<int> &state) {
    int h = 0;
    for (int i = 0; i < K; ++i) {
        for (int j = i + 1; j < K; ++j) {
            h = max(h, pair_dist[i][j][state[i] * sz[j] + state[j]]);
        }
    }
    return h;
}

int astar() {
    vector<int> state(start_pos), ns(K);
    uint128 key = encode(state), goal = encode(shelter);
    int h = heuristic(state);
    if (h >= INF) return -1;
    unordered_map<uint128, int, Hash> best;
    // Lowest f first, ties go to the larger g.
    priority_queue<tuple<int, int, uint128>, vector<tuple<int, int, uint128>>, greater<tuple<int, int, uint128>>> pq;
    best[key] = 0;
    pq.emplace(h, 0, key);
    while (!pq.empty()) {
        auto [f, neg_g, u] = pq.top();
        pq.pop();
        int g = -neg_g;
        if (best[u] != g) continue;
        if (u == goal) return g;
        decode(u, state);
        for (int d = 0; d < 4; ++d) {
            for (int i = 0; i < K; ++i) {
                ns[i] = nxt[i][state[i]][d];
            }
            uint128 v = encode(ns);
            if (v == u) continue;
            auto it = best.find(v);
            if (it != best.end() && it->second <= g + 1) continue;
            h = heuristic(ns);
            if (h >= INF) continue;
            best[v] = g + 1;
            pq.emplace(g + 1 + h, -(g + 1), v);
        }
    }
    return -1;
}

bool read_region() {
    string line;
    grid.clear();
    while (getline(cin, line)) {
        if (line.empty()) break;
        vector<char> row(line.begin(), line.end());
        grid.emplace_back(row);
    }
    return !grid.empty();
}

int min_broadcasts() {
    R = grid.size();
    C = grid[0].size();
    owner.assign(R, vector<int>(C, -1));
    pos_id.assign(R, vector<int>(C, -1));
    sz.clear();
    start_pos.clear();
    shelter.clear();
    nxt.clear();
    pred.clear();
    K = 0;
    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < C; ++j) {
            if (grid[i][j] == ROBOT) {
                // Two robots sharing a maze would break the compact ids.
                assert(owner[i][j] == -1);
                build_maze(K++, i, j);
            }
        }
    }
    width.assign(K, 1);
    offset.assign(K, 0);
    for (int i = 0; i < K; ++i) {
        while ((1 << width[i]) < sz[i]) width[i]++;
        if (i > 0) offset[i] = offset[i - 1] + width[i - 1];
    }
    assert(offset[K - 1] + width[K - 1] <= 128);
    pair_dist.assign(K, vector<vector<int>>(K));
    for (int i = 0; i < K; ++i) {
        for (int j = i + 1; j < K; ++j) {
            pair_dist[i][j] = pair_bfs(i, j);
        }
    }
    return astar();
}

void solve() {
    int64 res = 1;
    while (read_region()) {
        res *= min_broadcasts();
    }
    cout << res << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

## Day 11

### Part 1

**Tags** · instruction parsing, simulation

Start the accumulator at 2026. Evaluate each instruction’s optional guard against the current value, then apply either addition or the subtraction that puts the constant first.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;
using int64 = long long;

struct Instruction {
    char op;
    int64 x;
    char cmp = '=';
    int64 y = 0;
};

void solve() {
    string line;
    vector<Instruction> instructions;
    while (getline(cin, line)) {
        istringstream iss(line);
        Instruction ins;
        string tmp, operand;
        iss >> tmp >> tmp >> operand;
        if (operand == "acc") {
            iss >> ins.op >> ins.x;
        } else {
            ins.x = stoll(operand);
            iss >> ins.op >> tmp;
        }
        // Read optional condition
        if (iss >> tmp) {
            iss >> tmp >> ins.cmp >> ins.y;
        }
        instructions.emplace_back(ins);
    }
    int64 acc = 2026;
    for (const auto &ins : instructions) {
        bool condition = true;
        if (ins.cmp == '<') condition = acc < ins.y;
        else if (ins.cmp == '>') condition = acc > ins.y;
        if (!condition) continue;
        if (ins.op == '+') acc += ins.x;
        else acc = (ins.x - acc);
    }
    cout << acc << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

### Part 2

**Tags** · inverse transformations, interval merging

Start with the final value 2026 and process the instructions backward. For each interval, recover possible inputs from both the executed and skipped branches, apply their respective guards, then merge the resulting intervals and count their integers.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;
using int64 = long long;

struct Instruction {
    char op;
    int64 x;
    char cmp = '=';
    int64 y = 0;
};

void solve() {
    string line;
    vector<Instruction> instructions;
    while (getline(cin, line)) {
        istringstream iss(line);
        Instruction ins;
        string tmp, operand;
        iss >> tmp >> tmp >> operand;
        if (operand == "acc") {
            iss >> ins.op >> ins.x;
        } else {
            ins.x = stoll(operand);
            iss >> ins.op >> tmp;
        }
        // Read optional condition
        if (iss >> tmp) {
            iss >> tmp >> ins.cmp >> ins.y;
        }
        instructions.emplace_back(ins);
    }
    vector<pair<int64, int64>> ans = {{2026, 2026}};
    reverse(instructions.begin(), instructions.end());
    vector<pair<int64, int64>> candidates;
    for (const auto &ins : instructions) {
        candidates.clear();
        for (auto &[l, r] : ans) {
            int64 a = l, b = r;
            if (ins.op == '+') {
                a = l - ins.x;
                b = r - ins.x;
            } else {
                a = ins.x - r;
                b = ins.x - l;
            }
            // Executed branch
            if (ins.cmp == '<') {
                b = min(b, ins.y - 1);
            } else if (ins.cmp == '>') {
                a = max(a, ins.y + 1);
            }
            if (a <= b) {
                candidates.emplace_back(a, b);
            }
            // skipped branch
            if (ins.cmp == '<') {
                l = max(l, ins.y);
            } else if (ins.cmp == '>') {
                r = min(r, ins.y);
            } else {
                continue;
            }
            if (l <= r) {
                candidates.emplace_back(l, r);
            }
        }
        sort(candidates.begin(), candidates.end());
        ans.clear();
        for (auto &[l, r] : candidates) {
            if (ans.empty() || l > ans.back().second + 1) {
                ans.emplace_back(l, r);
            } else {
                ans.back().second = max(ans.back().second, r);
            }
        }
    }
    int64 len = 0;
    for (auto &[l, r] : ans) {
        len += r - l + 1;
    }
    cout << len << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```

## Day 12

### Part 1

**Tags** · recursive graph compression, memoization, Dijkstra’s algorithm

Memoize each room type and depth as a weighted graph of boundary cells. Stitch neighboring child graphs together and use Dijkstra’s algorithm to collapse the interior back to boundary distances. Take the cheapest crossing from the left edge to the right edge of the fully expanded room.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;
using int64 = long long;
using Graph = map<pair<int64, int64>, vector<tuple<int64, int64, int64>>>;

const int64 INF = numeric_limits<int64>::max();
map<char, vector<string>> rooms, patterns;
map<pair<char, int>, Graph> memo;
int64 widths[10];

int dr[4] = {-1, 1, 0, 0};
int dc[4] = {0, 0, -1, 1};

Graph mundane(char room) {
    int N = rooms[room].size();
    Graph adj;
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) {
            if (rooms[room][r][c] == '.') {
                for (int d = 0; d < 4; ++d) {
                    int nr = r + dr[d], nc = c + dc[d];
                    if (nr >= 0 && nr < N && nc >= 0 && nc < N && rooms[room][nr][nc] == '.') {
                        adj[{r, c}].emplace_back(nr, nc, 1);
                    }
                }
            }
        }
    }
    return adj;
}


map<pair<int64, int64>, int64> dijkstra(const Graph &adj, pair<int64, int64> start) {
    map<pair<int64, int64>, int64> dist_map;
    priority_queue<tuple<int64, int64, int64>, vector<tuple<int64, int64, int64>>, greater<tuple<int64, int64, int64>>> minheap;
    dist_map[start] = 0;
    minheap.emplace(0, start.first, start.second);
    while (!minheap.empty()) {
        auto [d, r, c] = minheap.top();
        minheap.pop();
        if (d > dist_map[{r, c}]) continue;
        for (auto &[nr, nc, w] : adj.at({r, c})) {
            if (!dist_map.count({nr, nc}) || dist_map[{r, c}] + w < dist_map[{nr, nc}]) {
                dist_map[{nr, nc}] = dist_map[{r, c}] + w;
                minheap.emplace(dist_map[{nr, nc}], nr, nc);
            }
        }
    }
    return dist_map;
}

// compress
Graph compress(const Graph &adj, int64 N) {
    vector<pair<int64, int64>> boundaries;
    for (const auto &[pos, edges] : adj) {
        int64 r = pos.first, c = pos.second;
        if (r == 0 || r == N - 1 || c == 0 || c == N - 1) {
            boundaries.emplace_back(r, c);
        }
    }
    Graph compressed;
    // run dijkstra to calculate distance between all boundary nodes
    int boundary_count = boundaries.size();
    for (int i = 0; i < boundary_count; ++i) {
        map<pair<int64, int64>, int64> dist = dijkstra(adj, boundaries[i]);
        for (int j = i + 1; j < boundary_count; ++j) {
            int64 nr = boundaries[j].first, nc = boundaries[j].second;
            if (dist.count({nr, nc}) && dist[{nr, nc}] < INF) {
                compressed[boundaries[i]].emplace_back(nr, nc, dist[{nr, nc}]);
                compressed[boundaries[j]].emplace_back(boundaries[i].first, boundaries[i].second, dist[{nr, nc}]);
            }
        }
    }
    return compressed;
}

const Graph& dfs(char room, int depth);

Graph combine(char room, int depth) {
    const auto &pattern = patterns[room];
    int N = pattern.size();
    int64 W = widths[depth - 1]; // to be calculated
    Graph adj;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            const Graph& child = dfs(pattern[i][j], depth - 1);
            for (const auto &[pos, edges] : child) {
                const auto &[r, c] = pos;
                int64 offset_r = i * W + r;
                int64 offset_c = j * W + c;
                for (const auto &[nr, nc, w] : edges) {
                    int64 offset_nr = i * W + nr;
                    int64 offset_nc = j * W + nc;
                    adj[{offset_r, offset_c}].emplace_back(offset_nr, offset_nc, w);
                }
            }
        }
    }
    // stitch together
    Graph stitched = adj;
    for (const auto &[pos, edges] : adj) {
        auto [r, c] = pos;
        // connect upward
        if (adj.count({r - 1, c})) {
            stitched[{r, c}].emplace_back(r - 1, c, 1);
            stitched[{r - 1, c}].emplace_back(r, c, 1);
        }
        // connect leftward
        if (adj.count({r, c - 1})) {
            stitched[{r, c}].emplace_back(r, c - 1, 1);
            stitched[{r, c - 1}].emplace_back(r, c, 1);
        }
    }
    return stitched;
}

const Graph& dfs(char room, int depth) {
    auto state = make_pair(room, depth);
    if (memo.count(state)) {
        return memo[state];
    }
    // I need a graph
    Graph adj;
    if (depth == 0) {
        adj = mundane(room);
    } else {
        adj = combine(room, depth);
    }
    adj = compress(adj, widths[depth]);
    return memo[state] = adj;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        char c;
        sscanf(line.c_str(), "Room \"%c\":", &c);
        getline(cin, line);
        vector<string> pattern_lines;
        while (getline(cin, line) && !line.empty()) {
            pattern_lines.emplace_back(line);
        }
        patterns[c] = pattern_lines;
        vector<string> room_lines;
        while (getline(cin, line) && !line.empty()) {
            room_lines.emplace_back(line);
        }
        getline(cin, line); // Skip the empty line after the room
        rooms[c] = room_lines;
    }
    // width is different at depth 0 it is size, at depth 1 it is 19 * 19? 
    int N = patterns['T'].size();
    widths[0] = N;
    for (int i = 1; i < 10; ++i) {
        widths[i] = widths[i - 1] * N;
    }
    const Graph &adj = dfs('T', 9);
    int64 ans = INF;
    for (const auto &[pos, edges] : adj) {
        if (pos.second != 0) continue;
        for (const auto &[nr, nc, w] : edges) {
            if (nc != widths[9] - 1) continue;
            ans = min(ans, w);
        }
    }
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    const auto start = chrono::steady_clock::now();
    solve();
    const auto end = chrono::steady_clock::now();
    const double elapsed_ms = chrono::duration<double, milli>(end - start).count();
    cerr << "Runtime: " << fixed << setprecision(3) << elapsed_ms << " ms\n";
    return 0;
}
```
