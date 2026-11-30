# Advent of Code 2025

## Day 1

### Part 1: modular arithmetic, circular indexing, 

```cpp
const int MOD = 100;

void solve() {
    int ans = 0;
    int pos = 50;
    string line;
    while (getline(cin, line)) {
        int step = stoi(line.substr(1));
        int r = step % MOD;
        pos = pos + (line[0] == 'R' ? r : -r);
        if (pos < 0) pos += MOD;
        pos %= MOD;
        if (pos == 0) ans++;
    }
    debug(ans, "\n");
}
```

### Part 2: modular arithmetic, remainders

1. step / MOD is the number of full circles you make so they visit 0. 
1. r is number of extra clicks that do not form a full circle. 
1. rotating left, you must check that you started above 0, pos > 0, and then you ended at or below 0, npos <= 0

```cpp
const int MOD = 100;

void solve() {
    int ans = 0;
    int pos = 50;
    string line;
    while (getline(cin, line)) {
        int step = stoi(line.substr(1));
        ans += step / MOD;
        int r = step % MOD;
        if (pos == 0 && line[0] == 'L') ans--; // edge case
        pos += (line[0] == 'R' ? r : -r);
        if (pos <= 0 || pos >= MOD) ans++;
        if (pos < 0) pos += MOD;
        if (pos >= MOD) pos -= MOD;
    }
    debug(ans, "\n");
}
```

## Day 2

### Part 1: two pointer, string processing

```cpp
vector<pair<int64, int64>> process(const string& s) {
    vector<pair<int64, int64>> ans;
    istringstream iss(s);
    string x;
    while (getline(iss, x, ',')) {
        int idx = x.find('-');
        int64 l = stoll(x.substr(0, idx)), r = stoll(x.substr(idx + 1));
        ans.emplace_back(l, r);
    }
    return ans;
}

bool isSatisfied(int64 x) {
    string cand = to_string(x);
    int N = cand.size();
    if (N & 1) return false;
    for (int l = 0, r = N / 2; l < N / 2; ++l, ++r) {
        if (cand[l] != cand[r]) return false;
    }
    return true;
}

void solve() {
    string line;
    cin >> line;
    vector<pair<int64, int64>> A = process(line);
    int64 ans = 0;
    for (const auto &[x, y] : A) {
        for (int64 i = x; i <= y; ++i) {
            if (isSatisfied(i)) {
                ans += i;
            }
        }
    }
    debug(ans, "\n");
}
```

### Part 2: split into blocks, check each position in all blocks are equal

I test every segment length i that divides the total number of digits. For each such i, imagine splitting the number into N / i blocks of length i. Then verify that each digit in a given position inside a block is the same across all blocks. If that holds for every position inside the block, the whole number is just a repetition of that block.

```cpp
vector<pair<int64, int64>> process(const string& s) {
    vector<pair<int64, int64>> ans;
    istringstream iss(s);
    string x;
    while (getline(iss, x, ',')) {
        int idx = x.find('-');
        int64 l = stoll(x.substr(0, idx)), r = stoll(x.substr(idx + 1));
        ans.emplace_back(l, r);
    }
    return ans;
}

bool isSatisfied(int64 x) {
    string cand = to_string(x);
    int N = cand.size();
    for (int i = 1; i < N; ++i) {
        if (N % i != 0) continue;
        // try size i
        bool isRepeating = true;
        for (int j = 0; j < i; ++j) {
            // take current dig
            char dig = cand[j];
            for (int k = j; k < N; k += i) {
                if (dig != cand[k]) {
                    isRepeating = false;
                    break;
                }
            }
            if (!isRepeating) break;
        }
        if (isRepeating) return true;
    }
    return false;
}

void solve() {
    string line;
    cin >> line;
    vector<pair<int64, int64>> A = process(line);
    int64 ans = 0;
    for (const auto &[x, y] : A) {
        for (int64 i = x; i <= y; ++i) {
            if (isSatisfied(i)) {
                ans += i;
            }
        }
    }
    debug(ans, "\n");
}
```

## Day 3

### Part 1: sliding window, greedy

```cpp
pair<int, int> findDigit(const string& s) {
    int dig = -1, idx = -1, N = s.size();
    for (int i = 0; i < N; ++i) {
        int cand = s[i] - '0';
        if (cand > dig) {
            dig = cand;
            idx = i;
        }
    }
    return {dig, idx};
}
int64 findValue(const string& s) {
    int N = s.size();
    auto [d1, i] = findDigit(s.substr(0, N - 1));
    auto [d2, j] = findDigit(s.substr(i + 1));
    return d1 * 10 + d2;
}

vector<string> banks;

void solve() {
    string line;
    while (getline(cin, line)) {
        banks.emplace_back(line);
    }
    int64 ans = 0;
    for (const string &s : banks) {
        ans += findValue(s);
    }
    debug(ans, "\n");
}
```

### Part 2: sliding window, greedy

```cpp
pair<int, int> findDigit(const string& s, int si, int ei) {
    int dig = -1, idx = -1, N = s.size();
    for (int i = si; i <= ei; ++i) {
        int cand = s[i] - '0';
        if (cand > dig) {
            dig = cand;
            idx = i;
        }
    }
    return {dig, idx};
}
int64 findValue(const string& s) {
    int N = s.size();
    int64 ans = 0;
    for (int i = N - 12, j = 0; i < N; ++i) {
        auto [d, k] = findDigit(s, j, i);
        ans = 10LL * ans + d;
        j = k + 1;
    }
    return ans;
}

void solve() {
    string line;
    int64 ans = 0;
    while (getline(cin, line)) {
        ans += findValue(line);
    }
    debug(ans, "\n");
}
```

## Day 4

### Part 1: grid, counting 8 neighbors

```cpp
const char EMPTY = '.', PAPER = '@';
vector<vector<char>> grid;
int N;
bool inBounds(int r, int c) {
    return r >= 0 && r < N && c >= 0 && c < N;
}
bool isAccessible(int r, int c) {
    int cnt = 0;
    for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
            if (abs(dr) + abs(dc) == 0) continue;
            int nr = r + dr, nc = c + dc;
            if (!inBounds(nr, nc)) continue;
            if (grid[nr][nc] == PAPER) cnt++;
        }
    }
    return cnt < 4;
}
void solve() {
    grid.clear();
    string line;
    while (getline(cin, line)) {
        // best way to convert a string into a vector<char>
        grid.emplace_back(vector<char>(line.begin(), line.end()));
    }
    N = grid.size();
    int ans = 0;
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) {
            if (grid[r][c] != PAPER) continue;
            if (isAccessible(r, c)) ans++;
        }
    }
    debug(ans, "\n");
}
```

### Part 2: queue, bfs, flood fill neighbors, grid

```cpp
const char EMPTY = '.', PAPER = '@';
vector<vector<char>> grid;
vector<vector<int>> C;
int N;
bool inBounds(int r, int c) {
    return r >= 0 && r < N && c >= 0 && c < N;
}
vector<pair<int ,int>> neighbors(int r, int c) {
    vector<pair<int, int>> ans;
    for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
            if (abs(dr) + abs(dc) == 0) continue;
            int nr = r + dr, nc = c + dc;
            if (!inBounds(nr, nc)) continue;
            ans.emplace_back(nr, nc);
        }
    }
    return ans;
}
int countNeighbors(int r, int c) {
    int cnt = 0;
    for (auto [nr, nc] : neighbors(r, c)) {
        if (grid[nr][nc] == PAPER) cnt++;
    }
    return cnt;
}
void solve() {
    grid.clear();
    C.clear();
    string line;
    while (getline(cin, line)) {
        grid.emplace_back(vector<char>(line.begin(), line.end()));
    }
    N = grid.size();
    C.assign(N, vector<int>(N, 0));
    queue<pair<int, int>> q;
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) {
            if (grid[r][c] == EMPTY) continue;
            C[r][c] = countNeighbors(r, c);
            if (C[r][c] < 4) q.emplace(r, c);
        }
    }
    int ans = 0;
    while (!q.empty()) {
        auto [r, c] = q.front();
        q.pop();
        ans++;
        for (auto [nr, nc] : neighbors(r, c)) {
            if (C[nr][nc]-- == 4) q.emplace(nr, nc);
        }
    }
    debug(ans, "\n");
}
```

## Day 5

### Part 1: point in interval, array, regex

```cpp
regex freshRegex(R"((\d+)-(\d+))");
vector<pair<int64, int64>> R;
vector<int64> arr;

bool inBounds(int64 l, int64 r, int64 x) {
    return x >= l && x <= r;
}
bool isFresh(int64 x) {
    for (auto [l, r] : R) {
        if (inBounds(l, r, x)) return true;
    }
    return false;
}
void solve() {
    R.clear(); arr.clear();
    string line;
    while (getline(cin, line)) {
        if (line.empty()) continue;
        smatch match;
        if (regex_match(line, match, freshRegex)) {
            int64 left = stoll(match[1]), right = stoll(match[2]);
            R.emplace_back(left, right);
        } else {
            arr.emplace_back(stoll(line));
        }
    }
    int ans = 0;
    for (int64 x : arr) {
        if (isFresh(x)) ans++;
    }
    debug(ans, "\n");
}
```

### Part 2: 1d intersection, overlapping, merge intervals, accumulate

```cpp
regex freshRegex(R"((\d+)-(\d+))");
vector<pair<int64, int64>> arr;

bool intersects(int64 s1, int64 e1, int64 s2, int64 e2) {
    int64 s = max(s1, s2), e = min(e1, e2);
    return e >= s;
}
void solve() {
    arr.clear();
    string line;
    while (getline(cin, line)) {
        if (line.empty()) break;
        smatch match;
        if (regex_match(line, match, freshRegex)) {
            int64 left = stoll(match[1]), right = stoll(match[2]);
            arr.emplace_back(left, right);
        }
    }
    sort(arr.begin(), arr.end());
    vector<pair<int64, int64>> merged;
    for (auto [l, r] : arr) {
        if (merged.empty()) {
            merged.emplace_back(l, r);
            continue;
        }
        auto [pl, pr] = merged.back();
        if (intersects(pl, pr, l, r)) {
            merged.pop_back();
            merged.emplace_back(min(pl, l), max(pr, r));
        } else {
            merged.emplace_back(l, r);
        }
    }
    int64 ans = accumulate(merged.begin(), merged.end(), 0LL, [](int64 accum, const pair<int64, int64> x) {
        return accum + x.second - x.first + 1;
    });
    debug(ans, "\n");
}
```

## Day 6

### Part 1: string, arithmetic

```cpp
const string ADDITION = "+", MULTIPLICATION = "*";
vector<vector<string>> grid;
vector<string> getRow(const string& s) {
    vector<string> res;
    istringstream iss(s);
    string col;
    while (iss >> col) {
        res.emplace_back(col);
    }
    return res;
}
void solve() {
    grid.clear();
    string line;
    while (getline(cin, line)) {
        vector<string> row = getRow(line);
        grid.emplace_back(row);
    }
    int R = grid.size(), C = grid[0].size();
    int64 ans = 0;
    for (int c = 0; c < C; ++c) {
        string op = grid[R - 1][c];
        int64 val = op == ADDITION ? 0 : 1;
        for (int r = 0; r + 1 < R; ++r) {
            if (op == ADDITION) val += stoll(grid[r][c]);
            else val *= stoll(grid[r][c]);
        }
        ans += val;
    }
    debug(ans, "\n");
}
```

### Part 2: string, map, grid, arithmetic

```cpp
const char ADDITION = '+', MULTIPLICATION = '*';
int getDigit(char c) {
    return c - '0';
}
vector<char> getOperations(const string& s) {
    vector<char> res;
    for (const char c : s) {
        if (c == ADDITION || c == MULTIPLICATION) res.emplace_back(c);
    }
    return res;
}
void solve() {
    vector<char> operations;
    map<int, int64> colVal;
    string line;
    while (getline(cin, line)) {
        for (int i = 0; i < line.size(); ++i) {
            if (isdigit(line[i])) colVal[i] = colVal[i] * 10 + getDigit(line[i]);
        }
        operations = getOperations(line); // works but you know
    }
    int N = operations.size();
    vector<vector<int64>> A;
    int64 ans = 0;
    for (int i = 0, j = 0; i < N; ++j, ++i) {
        vector<int64> row;
        while (colVal.find(j) != colVal.end()) {
            row.emplace_back(colVal[j++]);
        }
        A.emplace_back(row);
    }
    assert(A.size() == N);
    for (int i = 0; i < N; ++i) {
        int64 val = operations[i] == ADDITION ? 0 : 1;
        for (int64 x : A[i]) {
            if (operations[i] == ADDITION) val += x;
            else val *= x;
        }
        ans += val;
    }
    debug(ans, "\n");
}
```

## Day 7

### Part 1: bfs, queue, grid

```cpp
const char VISITED = '#', SPLITTER = '^';

void solve() {
    vector<string> grid;
    string line;
    while (getline(cin, line)) {
        grid.emplace_back(line);
    }
    int R = grid.size(), C = grid[0].size();
    queue<pair<int, int>> q;
    for (int c = 0; c < C; ++c) {
        if (grid[0][c] == 'S') {
            q.emplace(0, c);
            break;
        }
    }
    int ans = 0;
    while (!q.empty()) {
        int sz = q.size();
        for (int i = 0; i < sz; ++i) {
            auto [r, c] = q.front();
            q.pop();
            int nr = r + 1;
            if (nr == R) continue;
            if (grid[nr][c] == SPLITTER) {
                ans++;
                for (int dc = -1; dc <= 1; ++dc) {
                    if (abs(dc) != 1) continue;
                    int nc = c + dc;
                    if (nc < 0 || nc >= C) continue;
                    if (grid[nr][nc] == VISITED) continue;
                    grid[nr][nc] = VISITED;
                    q.emplace(nr, nc);
                }
            } else if (grid[nr][c] != VISITED) {
                grid[nr][c] = VISITED;
                q.emplace(nr, c);
            }
        }
    }
    debug(ans, "\n");
}
```

### Part 2: dynamic programming, counting, bfs, queue, grid

```cpp
const char VISITED = '#', SPLITTER = '^';

void solve() {
    vector<string> grid;
    string line;
    while (getline(cin, line)) {
        grid.emplace_back(line);
    }
    int R = grid.size(), C = grid[0].size();
    queue<pair<int, int>> q;
    vector<vector<int64>> dp(R, vector<int64>(C, 0));
    for (int c = 0; c < C; ++c) {
        if (grid[0][c] == 'S') {
            q.emplace(0, c);
            dp[0][c]++;
            break;
        }
    }
    while (!q.empty()) {
        int sz = q.size();
        for (int i = 0; i < sz; ++i) {
            auto [r, c] = q.front();
            q.pop();
            int nr = r + 1;
            if (nr == R) continue;
            if (grid[nr][c] == SPLITTER) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (abs(dc) != 1) continue;
                    int nc = c + dc;
                    if (nc < 0 || nc >= C) continue;
                    dp[nr][nc] += dp[r][c];
                    if (grid[nr][nc] == VISITED) continue;
                    grid[nr][nc] = VISITED;
                    q.emplace(nr, nc);
                }
            } else {
                dp[nr][c] += dp[r][c];
                if (grid[nr][c] == VISITED) continue;
                grid[nr][c] = VISITED;
                q.emplace(nr, c);
            }
        }
    }
    int64 ans = 0;
    for (int i = 0; i < C; ++i) {
        ans += dp[R - 1][i];
    }
    debug(ans, "\n");
}
```

## Day 8

### Part 1: euclidean distance, sorting, dfs, undirected graph

1. calculate the euclidean distance between all the points O(N^2)
1. sort that to begin connecting points based on shortest distance

```cpp
struct Point {
    int x, y, z;
    Point() {}
    Point(int x, int y, int z) : x(x), y(y), z(z) {}

    friend ostream& operator<<(ostream& os, const Point& p) {
        return os << "(" << p.x << ", " << p.y << ", " << p.z << ")";
    };
};

Point getPoint(const string& s) {
    string line;
    istringstream iss(s);
    vector<int> coords;
    while (getline(iss, line, ',')) {
        coords.emplace_back(stoi(line));
    }
    return Point(coords[0], coords[1], coords[2]);
}

int64 distance(const Point& a, const Point& b) {
    return 1LL * (a.x - b.x) * (a.x - b.x) +
           1LL * (a.y - b.y) * (a.y - b.y) +
           1LL * (a.z - b.z) * (a.z - b.z);
}

const int NUM_ITERATIONS = 1000;
int N;
vector<Point> points;
vector<vector<int>> adj;
vector<bool> vis;

int dfs(int u, int p = -1) {
    if (vis[u]) return 0;
    vis[u] = true;
    int ans = 1;
    for (int v : adj[u]) {
        if (v == p) continue;
        ans += dfs(v, u);
    }
    return ans;
}

void solve() {
    string line;
    points.clear();
    while (getline(cin, line)) {
        points.emplace_back(getPoint(line));
    }
    N = points.size();
    vector<tuple<int64, int, int>> dists;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            dists.emplace_back(distance(points[i], points[j]), i, j);
        }
    }
    sort(dists.begin(), dists.end());
    adj.assign(N, vector<int>());
    for (int i = 0; i < NUM_ITERATIONS; ++i) {
        auto &[d, u, v] = dists[i];
        adj[u].emplace_back(v);
        adj[v].emplace_back(u);
    }
    vector<int> comps;
    vis.assign(N, false);
    for (int i = 0; i < N; ++i) {
        if (vis[i]) continue;
        int cnt = dfs(i);
        comps.emplace_back(cnt);
    }
    sort(comps.rbegin(), comps.rend());
    int64 ans = 1LL * comps[0] * comps[1] * comps[2];
    debug(ans, "\n");
}
```

### Part 2: union find, euclidean distance, sorting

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

struct Point {
    int x, y, z;
    Point() {}
    Point(int x, int y, int z) : x(x), y(y), z(z) {}

    friend ostream& operator<<(ostream& os, const Point& p) {
        return os << "(" << p.x << ", " << p.y << ", " << p.z << ")";
    };
};

Point getPoint(const string& s) {
    string line;
    istringstream iss(s);
    vector<int> coords;
    while (getline(iss, line, ',')) {
        coords.emplace_back(stoi(line));
    }
    return Point(coords[0], coords[1], coords[2]);
}

int64 distance(const Point& a, const Point& b) {
    return 1LL * (a.x - b.x) * (a.x - b.x) +
           1LL * (a.y - b.y) * (a.y - b.y) +
           1LL * (a.z - b.z) * (a.z - b.z);
}

const int NUM_ITERATIONS = 1000;
int N;
vector<Point> points;
vector<vector<int>> adj;

void solve() {
    string line;
    points.clear();
    while (getline(cin, line)) {
        points.emplace_back(getPoint(line));
    }
    N = points.size();
    vector<tuple<int64, int, int>> dists;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            dists.emplace_back(distance(points[i], points[j]), i, j);
        }
    }
    sort(dists.begin(), dists.end());
    UnionFind dsu(N);

    adj.assign(N, vector<int>());
    for (int i = 0; i < dists.size(); ++i) {
        auto &[d, u, v] = dists[i];
        if (dsu.same(u, v)) continue;
        dsu.unite(u, v);
        if (dsu.size[dsu.find(u)] == N) {
            int64 ans = 1LL * points[u].x * points[v].x;
            debug(ans, "\n");
            break;
        }
    }
}
```

## Day 9

### Part 1: points, rectangle area

```cpp
vector<pair<int, int>> points;

regex pointRegex(R"((\d+),(\d+))");

void solve() {
    points.clear();
    string line;
    while (getline(cin, line)) {
        smatch match;
        if (regex_match(line, match, pointRegex)) {
            int64 x = stoi(match[1]), y = stoi(match[2]);
            points.emplace_back(x, y);
        }
    }
    int N = points.size();
    int64 ans = 0;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            auto [x1, y1] = points[i];
            auto [x2, y2] = points[j];
            int xd = abs(x2 - x1) + 1, yd = abs(y2 - y1) + 1;
            ans = max(ans, 1LL * xd * yd);
        }
    }
    debug(ans, "\n");
}
```

### Part 2: coordinate compression, flood fill, 2D prefix sums, rectangle enumeration

```cpp
#include <bits/stdc++.h>
using namespace std;
using int64 = long long;

const int RED = 2, GREEN = 3, EXTERIOR = 1;
int R, C;
vector<pair<int, int>> points;
vector<int> X, Y;
vector<vector<int>> grid;

regex pointRegex(R"((\d+),(\d+))");

// how to get value from X or Y given the index
// X[i] gives the i-th unique x-coordinate
// Y[i] gives the i-th unique y-coordinate


int query(const vector<vector<int>> &ps, int r1, int c1, int r2, int c2) {
    if (r1 > r2 || c1 > c2) return 0;
    return ps[r2 + 1][c2 + 1] - ps[r1][c2 + 1] - ps[r2 + 1][c1] + ps[r1][c1];
}

bool inbounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

void solve() {
    points.clear();
    string line;
    while (getline(cin, line)) {
        smatch match;
        if (regex_match(line, match, pointRegex)) {
            int64 x = stoi(match[1]), y = stoi(match[2]);
            points.emplace_back(x, y);
            X.emplace_back(x);
            X.emplace_back(x + 1);
            Y.emplace_back(y);
            Y.emplace_back(y + 1);
        }
    }
    int N = points.size();
    int64 ans = 0;
    X.emplace_back(*min_element(X.begin(), X.end()) - 1);
    Y.emplace_back(*min_element(Y.begin(), Y.end()) - 1);
    sort(X.begin(), X.end());
    sort(Y.begin(), Y.end());
    X.erase(unique(X.begin(), X.end()), X.end());
    Y.erase(unique(Y.begin(), Y.end()), Y.end());
    R = X.size(), C = Y.size();
    grid.assign(R, vector<int>(C, 0));
    for (int i = 0; i < N; ++i) {
        auto [x, y] = points[i];
        int r = lower_bound(X.begin(), X.end(), x) - X.begin();
        int c = lower_bound(Y.begin(), Y.end(), y) - Y.begin();
        auto [nx, ny] = points[(i + 1) % N];
        int pr = lower_bound(X.begin(), X.end(), nx) - X.begin();
        int pc = lower_bound(Y.begin(), Y.end(), ny) - Y.begin();
        // connect the previous point to the current point
        for (int rr = min(pr, r); rr <= max(pr, r); ++rr) {
            for (int cc = min(pc, c); cc <= max(pc, c); ++cc) {
                grid[rr][cc] = GREEN;
            }
        }
    }
    for (auto [x, y] : points) {
        int r = lower_bound(X.begin(), X.end(), x) - X.begin();
        int c = lower_bound(Y.begin(), Y.end(), y) - Y.begin();
        grid[r][c] = RED;
    }
    queue<pair<int, int>> q;
    q.emplace(0, 0);
    grid[0][0] = EXTERIOR;
    while (!q.empty()) {
        auto [r, c] = q.front();
        q.pop();
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                if (abs(dr) + abs(dc) != 1) continue;
                int nr = r + dr, nc = c + dc;
                if (!inbounds(nr, nc)) continue;
                if (grid[nr][nc] != 0) continue;
                grid[nr][nc] = EXTERIOR;
                q.emplace(nr, nc);
            }
        }
    }
    vector<vector<int>> ps(R + 1, vector<int>(C + 1, 0));
    for (int r = 1; r <= R; r++) {
        for (int c = 1; c <= C; c++) {
            ps[r][c] = ps[r - 1][c] + ps[r][c - 1] - ps[r - 1][c - 1] + (grid[r - 1][c - 1] == EXTERIOR);
        }
    }
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            auto [x1, y1] = points[i];
            auto [x2, y2] = points[j];
            int r1 = lower_bound(X.begin(), X.end(), x1) - X.begin();
            int c1 = lower_bound(Y.begin(), Y.end(), y1) - Y.begin();
            int r2 = lower_bound(X.begin(), X.end(), x2) - X.begin();
            int c2 = lower_bound(Y.begin(), Y.end(), y2) - Y.begin();
            int rmin = min(r1, r2), rmax = max(r1, r2);
            int cmin = min(c1, c2), cmax = max(c1, c2);
            int exteriorCount = query(ps, rmin, cmin, rmax, cmax);
            if (exteriorCount > 0) continue;
            int64 cand = (1LL + abs(x1 - x2)) * (1LL + abs(y1 - y2));
            ans = max(ans, cand);
        }
    }
    cout << ans << "\n";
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

### Part 1: breadth-first search, bitmask, shortest path

```cpp
#include <bits/stdc++.h>
using namespace std;

const int INF = numeric_limits<int>::max();
struct Machine {
    int size, lightMask;
    vector<vector<int>> buttons;
    vector<int> joltage;
    Machine() : size(0), lightMask(0) {}
};

vector<int> parse_numbers(string text) {
    replace(text.begin(), text.end(), ',', ' ');
    stringstream ss(text);

    vector<int> numbers;
    int value;
    while (ss >> value) {
        numbers.emplace_back(value);
    }
    return numbers;
}

int bfs(const Machine &machine) {
    int N = machine.size;
    int endMask = 1 << N;
    vector<bool> vis(endMask, false);
    queue<int> q;
    q.emplace(0);
    vis[0] = true;
    int step = 0;
    while (!q.empty()) {
        int sz = q.size();
        while (sz--) {
            int mask = q.front();
            q.pop();
            if (mask == machine.lightMask) {
                return step;
            }
            for (const auto &button : machine.buttons) {
                int newMask = mask;
                for (int i : button) {
                    newMask ^= (1 << i);
                }
                if (!vis[newMask]) {
                    vis[newMask] = true;
                    q.emplace(newMask);
                }
            }
        }
        step++;
    }
    return -1;
}

void solve() {
    vector<Machine> machines;
    string line;
    while (getline(cin, line)) {
        Machine machine;
        int left = line.find('[');
        int right = line.find(']');
        string lights = line.substr(left + 1, right - left - 1);
        int n = lights.size();
        for (int i = 0; i < n; i++) {
            if (lights[i] == '#') {
                machine.lightMask |= (1 << i);
            }
        }
        machine.size = n;
        int pos = right + 1;
        while ((left = line.find('(', pos)) != string::npos) {
            right = line.find(')', left);
            machine.buttons.emplace_back(parse_numbers(line.substr(left + 1, right - left - 1)));
            pos = right + 1;
        }
        left = line.find('{');
        right = line.find('}', left);
        machine.joltage = parse_numbers(line.substr(left + 1, right - left - 1));
        machines.emplace_back(machine);
    }
    int ans = 0;
    for (const auto &machine : machines) {
        ans += bfs(machine);
    }
    cout << ans << '\n';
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

### Part 2: integer linear programming, SCIP

Requires the SCIP headers and library. Each button has a nonnegative integer press count; equality constraints enforce the target joltage, and the objective minimizes the total number of presses.

```cpp
#include <bits/stdc++.h>
#include <scip/scip.h>
#include <scip/scipdefplugins.h>
#include <scip/cons_linear.h>
using namespace std;

const int INF = numeric_limits<int>::max();
struct Machine {
    int size, lightMask;
    vector<vector<int>> buttons;
    vector<int> joltage;
    Machine() : size(0), lightMask(0) {}
};

vector<int> parse_numbers(string text) {
    replace(text.begin(), text.end(), ',', ' ');
    stringstream ss(text);

    vector<int> numbers;
    int value;
    while (ss >> value) {
        numbers.emplace_back(value);
    }
    return numbers;
}

int calc(const Machine &machine) {
    int N = machine.joltage.size();
    int B = machine.buttons.size();

    SCIP* scip = nullptr;

    // Initialize SCIP.
    SCIP_CALL_ABORT(SCIPcreate(&scip));
    SCIP_CALL_ABORT(SCIPincludeDefaultPlugins(scip));
    SCIP_CALL_ABORT(SCIPcreateProbBasic(scip, "Factory"));

    // Disable solver logging.
    SCIP_CALL_ABORT(SCIPsetIntParam(
        scip, "display/verblevel", 0
    ));

    // Minimize the objective function.
    SCIP_CALL_ABORT(SCIPsetObjsense(
        scip, SCIP_OBJSENSE_MINIMIZE
    ));

    // Create integer decision variables.
    vector<SCIP_VAR*> x(B, nullptr);

    for (int j = 0; j < B; j++) {
        SCIP_CALL_ABORT(SCIPcreateVarBasic(
            scip,
            &x[j],
            ("x" + to_string(j)).c_str(),
            0.0,                  // Lower bound
            SCIPinfinity(scip),   // Upper bound
            1.0,                  // Objective coefficient
            SCIP_VARTYPE_INTEGER
        ));

        SCIP_CALL_ABORT(SCIPaddVar(scip, x[j]));
    }

    // Create one equality constraint per counter.
    for (int i = 0; i < N; i++) {
        SCIP_CONS* cons = nullptr;

        SCIP_CALL_ABORT(SCIPcreateConsBasicLinear(
            scip,
            &cons,
            ("counter_" + to_string(i)).c_str(),
            0,
            nullptr,
            nullptr,
            machine.joltage[i],   // Left-hand side
            machine.joltage[i]    // Right-hand side
        ));

        // Add buttons that increment this counter.
        for (int j = 0; j < B; j++) {
            for (int k : machine.buttons[j]) {
                if (k == i) {
                    SCIP_CALL_ABORT(SCIPaddCoefLinear(
                        scip, cons, x[j], 1.0
                    ));
                }
            }
        }

        SCIP_CALL_ABORT(SCIPaddCons(scip, cons));
        SCIP_CALL_ABORT(SCIPreleaseCons(scip, &cons));
    }

    // Solve the optimization problem.
    SCIP_CALL_ABORT(SCIPsolve(scip));

    SCIP_SOL* sol = SCIPgetBestSol(scip);
    int result = -1;

    if (SCIPgetStatus(scip) == SCIP_STATUS_OPTIMAL
        && sol != nullptr) {
        result = llround(SCIPgetSolOrigObj(scip, sol));
    }

    // Release variables.
    for (int j = 0; j < B; j++) {
        SCIP_CALL_ABORT(SCIPreleaseVar(scip, &x[j]));
    }

    // Free SCIP.
    SCIP_CALL_ABORT(SCIPfree(&scip));

    return result;
}

void solve() {
    vector<Machine> machines;
    string line;
    while (getline(cin, line)) {
        Machine machine;
        int left = line.find('[');
        int right = line.find(']');
        string lights = line.substr(left + 1, right - left - 1);
        int n = lights.size();
        for (int i = 0; i < n; i++) {
            if (lights[i] == '#') {
                machine.lightMask |= (1 << i);
            }
        }
        machine.size = n;
        int pos = right + 1;
        while ((left = line.find('(', pos)) != string::npos) {
            right = line.find(')', left);
            machine.buttons.emplace_back(parse_numbers(line.substr(left + 1, right - left - 1)));
            pos = right + 1;
        }
        left = line.find('{');
        right = line.find('}', left);
        machine.joltage = parse_numbers(line.substr(left + 1, right - left - 1));
        machines.emplace_back(machine);
    }
    int ans = 0;
    for (const auto &machine : machines) {
        ans += calc(machine);
    }
    cout << ans << '\n';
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

### Part 1: DAG, bfs, topological sort, counting paths

```cpp
vector<string> parse(const string& s) {
    vector<string> ans;
    string token;
    istringstream iss(s);
    while (iss >> token) {
        ans.emplace_back(token);
    }
    return ans;
}

const string SOURCE = "you", DEST = "out";
map<string, vector<string>> adj;
map<string, int> ind;
regex reg(R"(^([a-z]{3}):((?: [a-z]{3})+)$)");

void bfs(const string& src, int mode ) {
    map<string, int64> dp;
    dp[src] = 1;
    queue<string> q;
    q.emplace(src);
    while (!q.empty()) {
        string u = q.front();
        q.pop();
        if (u == DEST) {
            debug(dp[u], "\n");
            return;
        }
        for (const string& v : adj[u]) {
            if (mode == 1) dp[v] += dp[u];
            ind[v]--;
            if (ind[v] == 0 && v != SOURCE) {
                q.emplace(v);
            }
        }
    }
}

void solve() {
    adj.clear();
    ind.clear();
    string line;
    while (getline(cin, line)) {
        smatch match;
        if (regex_match(line, match, reg)) {
            string src = match[1];
            string rest = match[2].str().substr(1);
            vector<string> dests = parse(rest);
            for (const string& dest : dests) {
                adj[src].emplace_back(dest);
                ind[dest]++;
            }
        }
    }
    for (const auto &[node, _] : adj) {
        if (ind.find(node) == ind.end()) {
            bfs(node, 0);
            break;
        }
    }
    bfs(SOURCE, 1);
}
```

### Part 2: dynamic programming, bfs, topological sort, DAG

```cpp
vector<string> parse(const string& s) {
    vector<string> ans;
    string token;
    istringstream iss(s);
    while (iss >> token) {
        ans.emplace_back(token);
    }
    return ans;
}

const string SOURCE = "svr", DEST = "out";
map<string, vector<string>> adj;
map<string, int> ind;
regex reg(R"(^([a-z]{3}):((?: [a-z]{3})+)$)");

int64 bfs(const string& src ) {
    map<string, int64> dp[3];
    dp[0][src] = 1;
    queue<string> q;
    q.emplace(src);
    while (!q.empty()) {
        string u = q.front();
        q.pop();
        for (const string& v : adj[u]) {
            for (int i = 0; i < 3; ++i) {
                dp[i][v] += dp[i][u];
            }
            if (v == "fft") {
                dp[1][v] += dp[0][u];
            } else if (v == "dac") {
                dp[2][v] += dp[1][u];
            }
            ind[v]--;
            if (ind[v] == 0) {
                q.emplace(v);
            }
        }
    }
    return dp[2][DEST];
}

void solve() {
    adj.clear();
    ind.clear();
    string line;
    while (getline(cin, line)) {
        smatch match;
        if (regex_match(line, match, reg)) {
            string src = match[1];
            string rest = match[2].str().substr(1);
            vector<string> dests = parse(rest);
            for (const string& dest : dests) {
                adj[src].emplace_back(dest);
                ind[dest]++;
            }
        }
    }
    int64 ans = bfs(SOURCE);
    debug(ans, "\n");
}
```

## Day 12

### Part 1: area check, counting

This implementation counts regions whose area is at least nine times the total number of presents; it does not search for a packing.

```cpp
#include <bits/stdc++.h>
using namespace std;


struct Region {
    int width, height;
    vector<int> counts;
};

vector<vector<string>> shapes;
vector<Region> regions;

void solve() {
    string line;
    int id = -1;

    while (getline(cin, line)) {
        if (line.find('x') != string::npos) {
            // Region definition: 12x5: 1 0 1 0 2 2
            Region region;
            char x, colon;

            stringstream ss(line);
            ss >> region.width >> x >> region.height >> colon;

            int count;
            while (ss >> count) {
                region.counts.emplace_back(count);
            }

            regions.emplace_back(region);
        } else if (line.back() == ':') {
            // Shape identifier: 0:
            id = stoi(line);
            shapes.resize(max<int>(shapes.size(), id + 1));
        } else {
            // Shape row: ##.
            shapes[id].emplace_back(line);
        }
    }
    int ans = 0;
    for (const auto &region : regions) {
        int total_area = region.width * region.height;
        int sum_counts = accumulate(region.counts.begin(), region.counts.end(), 0);
        if (9 * sum_counts > total_area) {
            continue;
        }
        ans++;
    }
    cout << ans << "\n";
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


