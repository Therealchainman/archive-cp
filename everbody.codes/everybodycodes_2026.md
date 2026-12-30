# Everybody Codes 2026

## Table of contents

### Melody Made of Code [ No. 3 ]

| Quest | Puzzle | Algorithmic concepts |
| --- | --- | --- |
| 1 | [Scales, Bags and a Bit of a Mess](#quest-1) | Regex parsing, binary encoding, sorting |
| 2 | [How Quack Echoes Back](#quest-2) | Sparse infinite grid, simulation, flood fill |
| 3 | [Plug and Play](#quest-3) | Binary trees, DFS, in-order traversal |

### The Lord of the Wings

| Quest | Puzzle | Algorithmic concepts |
| --- | --- | --- |
| 1 | [The Coneservation](#quest-1-1) | Integer square roots, math |
| 2 | [The Axeperiment](#quest-2-1) | Topological sort, Kahn's algorithm |
| 3 | [The ISOlation](#quest-3-1) | Mixed-radix numbers, brute force |
| 4 | [The Rankening](#quest-4) | Sorting, competition ranking |
| 5 | [The Cartograffity](#quest-5) | Flood fill, cellular automata |
| 6 | [The Nullspiracy](#quest-6) | Graph reachability, DFS |
| 7 | [The Explouding](#quest-7) | Path-counting DP, simulation |
| 8 | [The Entgineering](#quest-8) | Line of sight, ray casting, simulation |
| 9 | [The Sulphurprise](#quest-9) | Event-driven simulation, priority queue |
| 10 | [The Phantasmagorithm](#quest-10) | Simulation, cycle detection |
| 11 | [The Portalignment](#quest-11) | All-pairs BFS, brute force |
| 12 | [The Castastrophe](#quest-12) | Connected components, bipartite matching, Kőnig's theorem |
| 13 | [The Tickursion](#quest-13) | Modular arithmetic, relative motion |
| 14 | [The Shardorithm](#quest-14) | Minimum spanning tree, Kruskal, union-find |
| 15 | [The Explavigation](#quest-15) | State-space BFS, min-plus matrix exponentiation |
| 16 | [The Sortcery](#quest-16) | Run-length encoding, two pointers, simulation |
| 17 | [The Lavairynth](#quest-17) | BFS, flood fill, perimeter |
| 18 | [The Keyometry](#quest-18) | Monotonic stack, trapping rain water |
| 19 | [The Glasscraft](#quest-19) | Bitmasks, permutations, greedy |
| 20 | [The Matchmatics](#quest-20) | Seven-segment display, brute force, base 11 |

### The Digital Atelier [ No. 4 ]

| Quest | Puzzle | Algorithmic concepts |
| --- | --- | --- |
| 1 | [The Recamán Drapery](#quest-1-2) | Recamán's sequence, linear probing, non-crossing arcs |
| 2 | [Sir Sierpiński's Sparkballs](#quest-2-2) | Chaos game, BFS closure, boundary cells |
| 3 | [Hitomezashi Sashiko Floorplan](#quest-3-2) | Hitomezashi parity, bipartite two-coloring, prefix XOR, separable counting |

# Melody Made of Code [ No. 3 ]

# Quest 1

## Part 1

### Solution 1: regex, string manipulation, greedy

```cpp
regex pattern(R"((\d+):([rR]+)\s+([gG]+)\s+([bB]+))");

bool isGreater(const string& s, const string& t) {
    int N = s.size();
    assert(s.size() == t.size());
    for (int i = 0; i < N; ++i) {
        if (isupper(s[i]) && islower(t[i])) return true;
        if (islower(s[i]) && isupper(t[i])) return false;
    }
    return false;
}

void solve() {
    string line;
    int ans = 0;
    while (getline(cin, line)) {
        smatch match;
        if (regex_match(line, match, pattern)) {
            int id = stoi(match[1]);
            string red = match[2], green = match[3], blue = match[4];
            if (isGreater(green, red) && isGreater(green, blue)) ans += id;
        }
    }
    cout << ans << endl;
}

```

## Part 2

### Solution 1: evaluating binary values, sorting, reverse

```cpp
regex pattern(R"((\d+):([rR]+)\s+([gG]+)\s+([bB]+)\s+([sS]+))");

struct Scale {
    int id, colorVal, shineVal;
    Scale(int id, int colorVal, int shineVal) : id(id), colorVal(colorVal), shineVal(shineVal) {}
    bool operator<(const Scale& other) const {
        if (shineVal != other.shineVal) return shineVal > other.shineVal;
        return colorVal < other.colorVal;
    }
};

int eval(string s) {
    int res = 0, N = s.size();
    reverse(s.begin(), s.end());
    for (int i = 0; i < N; ++i) {
        if (isupper(s[i])) res += (1 << i);
    }
    return res;
}

void solve() {
    string line;
    int ans = 0, best = 0;
    vector<Scale> scales;
    while (getline(cin, line)) {
        smatch match;
        if (regex_match(line, match, pattern)) {
            int id = stoi(match[1]);
            string red = match[2], green = match[3], blue = match[4], shine = match[5];
            int shineVal = eval(shine);
            int val = eval(red) + eval(green) + eval(blue);
            scales.emplace_back(id, val, shineVal);
        }
    }
    sort(scales.begin(), scales.end());
    cout << scales[0].id << endl;
}
```

## Part 3

### Solution 1: evaluating binary values, counting, map

```cpp
regex pattern(R"((\d+):([rR]+)\s+([gG]+)\s+([bB]+)\s+([sS]+))");

int eval(string s) {
    int res = 0, N = s.size();
    reverse(s.begin(), s.end());
    for (int i = 0; i < N; ++i) {
        if (isupper(s[i])) res += (1 << i);
    }
    return res;
}

string getColor(const string& red, const string& green, const string& blue) {
    int r = eval(red), g = eval(green), b = eval(blue);
    if (r > g && r > b) return "red";
    if (g > r && g > b) return "green";
    if (b > r && b > g) return "blue";
    return "none";
}

string getShine(const string& shine) {
    int s = eval(shine);
    if (s <= 30) return "matte";
    if (s >= 33) return "shiney";
    return "none";
}

const vector<string> colorKeys = {"red-matte", "red-shiny", "green-matte", "green-shiny", "blue-matte", "blue-shiny"};

void solve() {
    string line;
    int ans = 0, best = 0;
    map<string, int> colorCount, colorScore;
    while (getline(cin, line)) {
        smatch match;
        if (regex_match(line, match, pattern)) {
            int id = stoi(match[1]);
            string red = match[2], green = match[3], blue = match[4], shine = match[5];
            string color = getColor(red, green, blue);
            string shineType = getShine(shine);
            string key = color + "-" + shineType;
            colorCount[key]++;
            colorScore[key] += id;
        }
    }
    for (const string& key : colorKeys) {
        if (colorCount[key] > best) {
            best = colorCount[key];
            ans = colorScore[key];
        }
    }
    cout << ans << endl;
}
```

# Quest 2

## Part 1

### Solution 1: grid, simulation, cyclic direction order

Walk from `@` trying directions in the fixed cycle up, right, down, left. The direction index carries over between moves, so each move starts trying from the direction after the last one used. Skip cells that are outside the grid or already visited, and count steps until the walker stands on `#`.

```cpp
vector<string> grid;
int R, C;

int dr[4] = {-1, 0, 1, 0};
int dc[4] = {0, 1, 0, -1};

bool in_bounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

int bfs(int sr, int sc) {
    int r = sr, c = sc;
    vector<vector<bool>> vis(R, vector<bool>(C, false));
    vis[sr][sc] = true;
    int steps = 0, d = -1;
    while (true) {
        if (grid[r][c] == '#') {
            return steps;
        }
        bool moved = false;
        for (int i = 0; i < 4; ++i) {
            d++;
            d %= 4;
            int nr = r + dr[d], nc = c + dc[d];
            if (in_bounds(nr, nc) && !vis[nr][nc]) {
                vis[nr][nc] = true;
                r = nr, c = nc;
                moved = true;
                break;
            }
        }
        if (!moved) break;
        ++steps;
    }
    return -1;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        grid.emplace_back(line);
    }
    R = grid.size(), C = grid[0].size();
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] == '@') {
                int ans = bfs(r, c);
                cout << ans << endl;
                return;
            }
        }
    }
}
```

## Part 2

### Solution 1: sparse grid, infinite grid, simulation, flood fill, enclosed regions

The walk is no longer limited to the input, so the grid is infinite. Store occupied cells sparsely in a `set<pair<int, int>>` instead of an array. The `#` cell counts as occupied from the start. After each move, flood fill from each empty neighbor of the walker. If the fill reaches the edge of the bounding box of the walker's path, that region is open. Otherwise it is enclosed and every cell in it is marked occupied. The answer is the step count when all four neighbors of `#` are occupied.

```cpp
const int INF = numeric_limits<int>::max();
vector<string> grid;
int R, C, max_r, max_c, min_r, min_c;

int dr[4] = {-1, 0, 1, 0};
int dc[4] = {0, 1, 0, -1};

bool is_surrounded(int r, int c, const set<pair<int, int>>& vis) {
    for (int i = 0; i < 4; ++i) {
        int nr = r + dr[i], nc = c + dc[i];
        if (!vis.count({nr, nc})) {
            return false;
        }
    }
    return true;
}

void fill_enclosed(int r, int c, set<pair<int, int>> &vis) {
    for (int i = 0; i < 4; ++i) {
        set<pair<int, int>> seen;
        stack<pair<int, int>> stk;
        int nr = r + dr[i], nc = c + dc[i];
        if (!vis.count({nr, nc})) {
            stk.emplace(nr, nc);
            seen.emplace(nr, nc);
        }
        bool outside = false;
        while (!stk.empty()) {
            auto [cr, cc] = stk.top();
            stk.pop();
            if (cr <= min_r || cr >= max_r || cc <= min_c || cc >= max_c) {
                outside = true;
                break;
            }
            for (int i = 0; i < 4; ++i) {
                int nr = cr + dr[i], nc = cc + dc[i];
                if (!seen.count({nr, nc}) && !vis.count({nr, nc})) {
                    seen.emplace(nr, nc);
                    stk.emplace(nr, nc);
                }
            }
        }
        if (!outside) {
            for (const auto& p : seen) {
                vis.emplace(p);
            }
        }
    }
}

int propagate(int sr, int sc) {
    int r = sr, c = sc;
    set<pair<int, int>> vis;
    vis.emplace(sr, sc);
    int steps = 0, d = -1;
    int tr = -1, tc = -1;
    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < C; ++j) {
            if (grid[i][j] == '#') {
                tr = i, tc = j;
                break;
            }
        }
        if (tr != -1) break;
    }
    vis.emplace(tr, tc);
    min_r = min_c = INF;
    max_r = max_c = -INF;
    while (true) {
        min_r = min(min_r, r);
        min_c = min(min_c, c);
        max_r = max(max_r, r);
        max_c = max(max_c, c);
        fill_enclosed(r, c, vis);
        if (is_surrounded(tr, tc, vis)) {
            return steps;
        }
        bool moved = false;
        for (int i = 0; i < 4; ++i) {
            d++;
            d %= 4;
            int nr = r + dr[d], nc = c + dc[d];
            if (!vis.count({nr, nc})) {
                vis.emplace(nr, nc);
                r = nr, c = nc;
                moved = true;
                break;
            }
        }
        if (!moved) break;
        ++steps;
    }
    return -1;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        grid.emplace_back(line);
    }
    R = grid.size(), C = grid[0].size();
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] == '@') {
                int ans = propagate(r, c);
                cout << ans << endl;
                return;
            }
        }
    }
}
```

## Part 3

### Solution 1: sparse grid, infinite grid, simulation, flood fill, multiple targets

Same sparse flood-fill simulation, with three changes. Every `#` starts occupied, and pockets already enclosed by them are filled before the walk. The bounding box starts as the box around the targets. The direction cycle repeats each direction three times (`d / 3` over 12 slots). The walk ends when every target has all four neighbors occupied.

```cpp
const int INF = numeric_limits<int>::max();
vector<string> grid;
int R, C, max_r, max_c, min_r, min_c;

int dr[4] = {-1, 0, 1, 0};
int dc[4] = {0, 1, 0, -1};

bool is_surrounded(const vector<pair<int, int>>& targets, const set<pair<int, int>>& vis) {
    for (const auto& [r, c] : targets) {
        for (int i = 0; i < 4; ++i) {
            int nr = r + dr[i], nc = c + dc[i];
            if (!vis.count({nr, nc})) {
                return false;
            }
        }
    }
    return true;
}

void fill_enclosed(int r, int c, set<pair<int, int>> &vis) {
    for (int i = 0; i < 4; ++i) {
        set<pair<int, int>> seen;
        stack<pair<int, int>> stk;
        int nr = r + dr[i], nc = c + dc[i];
        if (!vis.count({nr, nc})) {
            stk.emplace(nr, nc);
            seen.emplace(nr, nc);
        }
        bool outside = false;
        while (!stk.empty()) {
            auto [cr, cc] = stk.top();
            stk.pop();
            if (cr <= min_r || cr >= max_r || cc <= min_c || cc >= max_c) {
                outside = true;
                break;
            }
            for (int i = 0; i < 4; ++i) {
                int nr = cr + dr[i], nc = cc + dc[i];
                if (!seen.count({nr, nc}) && !vis.count({nr, nc})) {
                    seen.emplace(nr, nc);
                    stk.emplace(nr, nc);
                }
            }
        }
        if (!outside) {
            for (const auto& p : seen) {
                vis.emplace(p);
            }
        }
    }
}

int propagate(int sr, int sc) {
    int r = sr, c = sc;
    set<pair<int, int>> vis;
    vis.emplace(sr, sc);
    int steps = 0, d = -1;
    vector<pair<int, int>> targets;
    min_r = min_c = INF;
    max_r = max_c = -INF;
    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < C; ++j) {
            if (grid[i][j] == '#') {
                targets.emplace_back(i, j);
                vis.emplace(i, j);
                min_r = min(min_r, i);
                min_c = min(min_c, j);
                max_r = max(max_r, i);
                max_c = max(max_c, j);
            }
        }
    }
    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < C; ++j) {
            if (grid[i][j] == '#') {
                fill_enclosed(i, j, vis);
            }
        }
    }
    while (true) {
        min_r = min(min_r, r);
        min_c = min(min_c, c);
        max_r = max(max_r, r);
        max_c = max(max_c, c);
        fill_enclosed(r, c, vis);
        if (is_surrounded(targets, vis)) {
            return steps;
        }
        bool moved = false;
        for (int i = 0; i < 12; ++i) {
            d++;
            d %= 12;
            int nr = r + dr[d / 3], nc = c + dc[d / 3];
            if (!vis.count({nr, nc})) {
                vis.emplace(nr, nc);
                r = nr, c = nc;
                moved = true;
                break;
            }
        }
        if (!moved) break;
        ++steps;
    }
    return -1;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        grid.emplace_back(line);
    }
    R = grid.size(), C = grid[0].size();
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] == '@') {
                int ans = propagate(r, c);
                cout << ans << endl;
                return;
            }
        }
    }
}
```

# Quest 3

## Part 1

### Solution 1: binary tree, dfs, in-order traversal

Build the tree in input order: the first node is the root, and each later node goes into the first free socket whose name exactly matches its plug. The search tries the left subtree first, then the node's own left socket, then the right subtree, then the node's own right socket. Then do an in-order traversal and sum `id * position`.

```cpp
int ans;
struct Node {
    int id;
    string plug, leftSocket, rightSocket, data;

    Node* left = nullptr;
    Node* right = nullptr;

    Node(int id, const string& plug, const string& leftSocket,
         const string& rightSocket, const string& data)
        : id(id), plug(plug), leftSocket(leftSocket),
          rightSocket(rightSocket), data(data) {}
};

bool dfs(Node* node, Node* new_node) {
    if (!node) return false;

    if (dfs(node->left, new_node)) {
        return true;
    } else if (!node->left && node->leftSocket == new_node->plug) {
        node->left = new_node;
        return true;
    }
    if (dfs(node->right, new_node)) {
        return true;
    } else if (!node->right && node->rightSocket == new_node->plug) {
        node->right = new_node;
        return true;
    }
    return false;
}

void dfs1(Node* node, int &counter) {
    if (!node) return;
    dfs1(node->left, counter);
    counter++;
    ans += node->id * counter;
    dfs1(node->right, counter);
}

void solve() {
    string line;
    Node* root = nullptr;
    while (getline(cin, line)) {
        int id;
        char plugBuf[64], leftBuf[64], rightBuf[64], dataBuf[64];
        sscanf(line.c_str(), "id=%d, plug=%63[^,], leftSocket=%63[^,], rightSocket=%63[^,], data=%63s",&id, plugBuf, leftBuf, rightBuf, dataBuf);
        string plug = plugBuf, leftSocket = leftBuf, rightSocket = rightBuf, data = dataBuf;
        Node* node = new Node(id, plug, leftSocket, rightSocket, data);
        if (!root) root = node;
        else dfs(root, node);
    }
    ans = 0;
    int counter = 0;
    dfs1(root, counter);
    cout << ans << endl;
}
```

## Part 2

### Solution 1: binary tree, dfs, partial matching, in-order traversal

Same tree building and in-order checksum, but each connector is now a color and a shape. A plug fits a socket when either the color or the shape matches, which is what `Connector::operator==` checks.

```cpp
struct Color {
    string name;
    Color(const string& name) : name(name) {}
};
struct Shape {
    string name;
    Shape(const string& name) : name(name) {}
};
struct Connector {
    Color color;
    Shape shape;
    Connector(const Color& color, const Shape& shape) : color(color), shape(shape) {}
    bool operator==(const Connector& other) const {
        return color.name == other.color.name || shape.name == other.shape.name;
    }
};

int ans;
struct Node {
    int id;
    Connector plug, leftSocket, rightSocket;
    string data;

    Node* left = nullptr;
    Node* right = nullptr;

    Node(int id, const Connector& plug, const Connector& leftSocket,
         const Connector& rightSocket, const string& data)
        : id(id), plug(plug), leftSocket(leftSocket),
          rightSocket(rightSocket), data(data) {}
};

bool dfs(Node* node, Node* new_node) {
    if (!node) return false;

    if (dfs(node->left, new_node)) {
        return true;
    } else if (!node->left && node->leftSocket == new_node->plug) {
        node->left = new_node;
        return true;
    }
    if (dfs(node->right, new_node)) {
        return true;
    } else if (!node->right && node->rightSocket == new_node->plug) {
        node->right = new_node;
        return true;
    }
    return false;
}

void dfs1(Node* node, int &counter) {
    if (!node) return;
    dfs1(node->left, counter);
    counter++;
    ans += node->id * counter;
    dfs1(node->right, counter);
}

void solve() {
    string line;
    Node* root = nullptr;
    while (getline(cin, line)) {
        int id;
        char plugColorBuf[64], plugShapeBuf[64];
        char leftColorBuf[64], leftShapeBuf[64];
        char rightColorBuf[64], rightShapeBuf[64];
        char dataBuf[64];
        if (sscanf(line.c_str(), "id=%d, plug=%63s %63[^,], leftSocket=%63s %63[^,], rightSocket=%63s %63[^,], data=%63s",
                   &id, plugColorBuf, plugShapeBuf, leftColorBuf, leftShapeBuf, rightColorBuf, rightShapeBuf, dataBuf) != 8) continue;
        Color plugColor(plugColorBuf), leftColor(leftColorBuf), rightColor(rightColorBuf);
        Shape plugShape(plugShapeBuf), leftShape(leftShapeBuf), rightShape(rightShapeBuf);
        Connector plug(plugColor, plugShape), leftSocket(leftColor, leftShape), rightSocket(rightColor, rightShape);
        string data = dataBuf;
        Node* node = new Node(id, plug, leftSocket, rightSocket, data);
        if (!root) root = node;
        else dfs(root, node);
    }
    ans = 0;
    int counter = 0;
    dfs1(root, counter);
    cout << ans << endl;
}
```

## Part 3

### Solution 1: binary tree, dfs, node replacement, in-order traversal

A socket and a plug now form a bond: strong if both color and shape match, weak if one matches, none otherwise. Walking the tree, each socket is checked before its subtree. If the incoming node bonds better than the current child (an empty socket or a weak bond beaten by a strong one), swap them. The displaced subtree becomes the new incoming node and keeps searching from that point. Restart from the root until nothing is left to place, then compute the same in-order checksum.

```cpp
enum class Bond {
    None,
    Weak,
    Strong
};

struct Color {
    string name;
    Color(const string& name) : name(name) {}
};
struct Shape {
    string name;
    Shape(const string& name) : name(name) {}
};
struct Connector {
    Color color;
    Shape shape;
    Connector(const Color& color, const Shape& shape) : color(color), shape(shape) {}
    Bond bond(const Connector& other) const {
        bool sameColor = color.name == other.color.name;
        bool sameShape = shape.name == other.shape.name;

        if (sameColor && sameShape)
            return Bond::Strong;

        if (sameColor || sameShape)
            return Bond::Weak;

        return Bond::None;
    }
};

int ans;
struct Node {
    int id;
    Connector plug, leftSocket, rightSocket;
    string data;

    Node* left = nullptr;
    Node* right = nullptr;

    Node(int id, const Connector& plug, const Connector& leftSocket,
         const Connector& rightSocket, const string& data)
        : id(id), plug(plug), leftSocket(leftSocket),
          rightSocket(rightSocket), data(data) {}
};

bool can_replace(Bond incoming, Bond existing) {
    return (incoming != Bond::None && existing == Bond::None) ||
           (incoming == Bond::Strong && existing == Bond::Weak);
}

bool visit_socket(Node*& child, const Connector& socket, Node*& incoming) {
    if (!incoming) return false;

    Bond new_bond = socket.bond(incoming->plug);

    Bond existing_bond = child ? socket.bond(child->plug) : Bond::None;

    if (can_replace(new_bond, existing_bond)) {
        swap(child, incoming);
        return true;
    }
    return false;
}

void dfs(Node* node, Node*& incoming) {
    if (!node || !incoming) return;

    if (!visit_socket(node->left, node->leftSocket, incoming)) {
        dfs(node->left, incoming);
    }

    if (!visit_socket(node->right, node->rightSocket, incoming)) {
        dfs(node->right, incoming);
    }
}

void dfs1(Node* node, int &counter) {
    if (!node) return;
    dfs1(node->left, counter);
    counter++;
    ans += node->id * counter;
    dfs1(node->right, counter);
}

void solve() {
    string line;
    Node* root = nullptr;
    while (getline(cin, line)) {
        int id;
        char plugColorBuf[64], plugShapeBuf[64];
        char leftColorBuf[64], leftShapeBuf[64];
        char rightColorBuf[64], rightShapeBuf[64];
        char dataBuf[64];
        if (sscanf(line.c_str(), "id=%d, plug=%63s %63[^,], leftSocket=%63s %63[^,], rightSocket=%63s %63[^,], data=%63s",
                   &id, plugColorBuf, plugShapeBuf, leftColorBuf, leftShapeBuf, rightColorBuf, rightShapeBuf, dataBuf) != 8) continue;
        Color plugColor(plugColorBuf), leftColor(leftColorBuf), rightColor(rightColorBuf);
        Shape plugShape(plugShapeBuf), leftShape(leftShapeBuf), rightShape(rightShapeBuf);
        Connector plug(plugColor, plugShape), leftSocket(leftColor, leftShape), rightSocket(rightColor, rightShape);
        string data = dataBuf;
        Node* node = new Node(id, plug, leftSocket, rightSocket, data);
        if (!root) {
            root = node;
        } else {
            while (node) {
                dfs(root, node);
            }
        }
    }
    ans = 0;
    int counter = 0;
    dfs1(root, counter);
    cout << ans << endl;
}
```

# The Lord of the Wings

# Quest 1

## Part 1

### Solution 1: math, integer square root

Round each cone count up to the next perfect square: `side = ceil(sqrt(count))`, and add `side² - count`.

```rust
use std::error::Error;
use std::fs;

fn needed(count: u64) -> u128 {
    let count = u128::from(count);
    let mut side = count.isqrt().max(1);

    if side * side < count {
        side += 1;
    }

    side * side - count
}

fn main() -> Result<(), Box<dyn Error>> {
    // Read the file into a string. Run from the problems directory.
    let input = fs::read_to_string("inputs/input.txt")?;

    // Split the comma-separated values and parse them into integers.
    let counts: Vec<u64> = input
        .trim()
        .split(',')
        .map(|value| value.trim().parse::<u64>())
        .collect::<Result<_, _>>()?;

    let total: u128 = counts.into_iter().map(needed).sum();
    println!("{total}");

    Ok(())
}
```

## Part 2

### Solution 1: math, rounding

A hollow square frame with side `s ≥ 3` holds `4s - 4` cones. Round each count up to a multiple of four, with a minimum of eight, and add the difference.

```rust
use std::error::Error;
use std::fs;

fn needed(count: u64) -> u128 {
    let count = u128::from(count);
    // Frames need 4 * side - 4 cones, with side >= 3.
    // Round up to a multiple of four, with a minimum of eight.
    let frame_count = ((count + 3) / 4 * 4).max(8);
    frame_count - count
}

fn main() -> Result<(), Box<dyn Error>> {
    // Read the file into a string. Run from the problems directory.
    let input = fs::read_to_string("inputs/input.txt")?;

    // Split the comma-separated values and parse them into integers.
    let counts: Vec<u64> = input
        .trim()
        .split(',')
        .map(|value| value.trim().parse::<u64>())
        .collect::<Result<_, _>>()?;

    let total: u128 = counts.into_iter().map(needed).sum();
    println!("{total}");

    Ok(())
}
```

## Part 3

### Solution 1: math, integer square root, parity

The formation is a square with an odd side of at least 3 and an empty centre. Find the smallest such side with `side² ≥ count + 1`, and add `side² - 1 - count`.

```rust
use std::error::Error;
use std::fs;

fn needed(count: u64) -> u128 {
    let count = u128::from(count);
    // Include the empty centre when finding the required square's size.
    let area = count + 1;
    let mut side = area.isqrt();
    if side * side < area {
        side += 1;
    }

    // A valid formation has an odd side length of at least three.
    side = side.max(3);
    if side % 2 == 0 {
        side += 1;
    }

    side * side - 1 - count
}

fn main() -> Result<(), Box<dyn Error>> {
    // Read the file into a string. Run from the problems directory.
    let input = fs::read_to_string("inputs/input.txt")?;

    // Split the comma-separated values and parse them into integers.
    let counts: Vec<u64> = input
        .trim()
        .split(',')
        .map(|value| value.trim().parse::<u64>())
        .collect::<Result<_, _>>()?;

    let total: u128 = counts.into_iter().map(needed).sum();
    println!("{total}");

    Ok(())
}
```

# Quest 2

## Part 1

### Solution 1: parsing, counting, sorting

Each comparison `a>b` or `a<b` gives the harder alloy a win. Sort the alloys by wins, most first, join their identifiers into a number, and add up the numbers over all lines.

```rust
use std::collections::HashMap;
use std::error::Error;
use std::fs;

fn group_number(line: &str) -> Result<u128, Box<dyn Error>> {
    let mut wins: HashMap<&str, usize> = HashMap::new();

    for comparison in line.split_whitespace() {
        let (harder, softer) =
            if let Some((left, right)) = comparison.split_once('>') {
                (left, right)
            } else if let Some((left, right)) = comparison.split_once('<') {
                (right, left)
            } else {
                return Err(format!("Invalid comparison: {comparison}").into());
            };

        *wins.entry(harder).or_insert(0) += 1;

        // Include alloys that never win any comparison.
        wins.entry(softer).or_insert(0);
    }

    let mut alloys: Vec<_> = wins.into_iter().collect();

    // Most wins first: hardest to softest.
    alloys.sort_unstable_by(|a, b| b.1.cmp(&a.1));

    let number: String = alloys
        .into_iter()
        .map(|(identifier, _)| identifier)
        .collect();

    Ok(number.parse()?)
}

fn main() -> Result<(), Box<dyn Error>> {
    let input = fs::read_to_string("inputs/input.txt")?;
    let mut checksum: u128 = 0;

    for line in input.lines().filter(|line| !line.trim().is_empty()) {
        checksum += group_number(line)?;
    }

    println!("{checksum}");
    Ok(())
}
```

## Part 2

### Solution 1: topological sort, kahn's algorithm, dag

Each comparison is an edge from the harder alloy to the softer one. Kahn's algorithm produces the order. It reports an error if two alloys are ready at once, because the order would not be unique, or if a cycle remains.

```rust
use std::collections::HashMap;
use std::error::Error;
use std::fs;

fn group_number(line: &str) -> Result<u128, Box<dyn Error>> {
    let mut softer_alloys: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut harder_counts: HashMap<&str, usize> = HashMap::new();

    for comparison in line.split_whitespace() {
        let (harder, softer) =
            if let Some((left, right)) = comparison.split_once('>') {
                (left, right)
            } else if let Some((left, right)) = comparison.split_once('<') {
                (right, left)
            } else {
                return Err(format!("Invalid comparison: {comparison}").into());
            };

        // Each edge points from a harder alloy to a softer alloy.
        softer_alloys.entry(harder).or_default().push(softer);
        harder_counts.entry(harder).or_insert(0);
        *harder_counts.entry(softer).or_insert(0) += 1;
    }

    // An alloy with no harder predecessors must come next.
    let mut ready: Vec<_> = harder_counts
        .iter()
        .filter_map(|(&alloy, &count)| (count == 0).then_some(alloy))
        .collect();
    let mut number = String::new();
    let mut ordered_count = 0;

    while !ready.is_empty() {
        if ready.len() > 1 {
            return Err("Comparisons do not determine a unique order".into());
        }

        let alloy = ready.pop().unwrap();
        number.push_str(alloy);
        ordered_count += 1;

        if let Some(softer) = softer_alloys.get(alloy) {
            for &next in softer {
                let count = harder_counts.get_mut(next).unwrap();
                *count -= 1;
                if *count == 0 {
                    ready.push(next);
                }
            }
        }
    }

    if ordered_count != harder_counts.len() {
        return Err("Comparisons contain a cycle".into());
    }

    Ok(number.parse()?)
}

fn main() -> Result<(), Box<dyn Error>> {
    let input = fs::read_to_string("inputs/input.txt")?;
    let mut checksum: u128 = 0;

    for line in input.lines().filter(|line| !line.trim().is_empty()) {
        checksum += group_number(line)?;
    }

    println!("{checksum}");
    Ok(())
}
```

## Part 3

### Solution 1: topological sort, kahn's algorithm, dag

The same Kahn's algorithm as part 2 solves part 3.

```rust
use std::collections::HashMap;
use std::error::Error;
use std::fs;

fn group_number(line: &str) -> Result<u128, Box<dyn Error>> {
    let mut softer_alloys: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut harder_counts: HashMap<&str, usize> = HashMap::new();

    for comparison in line.split_whitespace() {
        let (harder, softer) =
            if let Some((left, right)) = comparison.split_once('>') {
                (left, right)
            } else if let Some((left, right)) = comparison.split_once('<') {
                (right, left)
            } else {
                return Err(format!("Invalid comparison: {comparison}").into());
            };

        // Each edge points from a harder alloy to a softer alloy.
        softer_alloys.entry(harder).or_default().push(softer);
        harder_counts.entry(harder).or_insert(0);
        *harder_counts.entry(softer).or_insert(0) += 1;
    }

    // An alloy with no harder predecessors must come next.
    let mut ready: Vec<_> = harder_counts
        .iter()
        .filter_map(|(&alloy, &count)| (count == 0).then_some(alloy))
        .collect();
    let mut number = String::new();
    let mut ordered_count = 0;

    while !ready.is_empty() {
        if ready.len() > 1 {
            return Err("Comparisons do not determine a unique order".into());
        }

        let alloy = ready.pop().unwrap();
        number.push_str(alloy);
        ordered_count += 1;

        if let Some(softer) = softer_alloys.get(alloy) {
            for &next in softer {
                let count = harder_counts.get_mut(next).unwrap();
                *count -= 1;
                if *count == 0 {
                    ready.push(next);
                }
            }
        }
    }

    if ordered_count != harder_counts.len() {
        return Err("Comparisons contain a cycle".into());
    }

    Ok(number.parse()?)
}

fn main() -> Result<(), Box<dyn Error>> {
    let input = fs::read_to_string("inputs/input.txt")?;
    let mut checksum: u128 = 0;

    for line in input.lines().filter(|line| !line.trim().is_empty()) {
        checksum += group_number(line)?;
    }

    println!("{checksum}");
    Ok(())
}
```

# Quest 3

## Part 1

### Solution 1: positional numeral systems, mixed radix

Read the standard's digits from right to left as one base per position. The vote is worth `Σ digit × base^position`, computed with overflow checks.

```rust
use std::error::Error;
use std::fs;

fn vote_value(line: &str) -> Result<u128, Box<dyn Error>> {
    let mut fields = line.split_whitespace();
    let standard = fields
        .next()
        .and_then(|field| field.strip_prefix("ISO-"))
        .ok_or("Expected an ISO- standard")?;
    let vote = fields.next().ok_or("Missing vote")?;

    if fields.next().is_some()
        || standard.is_empty()
        || standard.len() != vote.len()
        || !standard.bytes().all(|digit| digit.is_ascii_digit())
        || !vote.bytes().all(|digit| digit.is_ascii_digit())
    {
        return Err("Expected equally long strings of digits for the standard and vote".into());
    }

    let mut value = 0_u128;

    // Read matching digits from right to left: powers are 0, 1, 2, ...
    for (position, (base, digit)) in standard.bytes().rev().zip(vote.bytes().rev()).enumerate() {
        let base = u128::from(base - b'0');
        let digit = u128::from(digit - b'0');
        let weight = base
            .checked_pow(position.try_into()?)
            .ok_or("Position weight exceeds u128")?;
        let term = digit.checked_mul(weight).ok_or("Vote term exceeds u128")?;
        value = value.checked_add(term).ok_or("Vote exceeds u128")?;
    }

    Ok(value)
}

fn main() -> Result<(), Box<dyn Error>> {
    let input = fs::read_to_string("inputs/input.txt")?;
    let mut total = 0_u128;

    for (index, line) in input.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value = vote_value(line)
            .map_err(|error| format!("Line {}: {error}", index + 1))?;
        total = total.checked_add(value).ok_or("Total exceeds u128")?;
    }

    println!("{total}");
    Ok(())
}
```

## Part 2

### Solution 1: mixed radix, cyclic pattern

Same evaluation, but the pattern of bases repeats for votes longer than the standard, while the positions keep counting up.

```rust
use std::error::Error;
use std::fs;

fn vote_value(line: &str) -> Result<u128, Box<dyn Error>> {
    let mut fields = line.split_whitespace();
    let standard = fields
        .next()
        .and_then(|field| field.strip_prefix("ISO-"))
        .ok_or("Expected an ISO- standard")?;
    let vote = fields.next().ok_or("Missing vote")?;

    if fields.next().is_some()
        || standard.is_empty()
        || !standard.bytes().all(|digit| digit.is_ascii_digit())
        || !vote.bytes().all(|digit| digit.is_ascii_digit())
    {
        return Err("Expected a nonempty digit pattern and a digit vote".into());
    }

    let mut value = 0_u128;

    // Repeat the pattern from right to left; stop when the vote ends.
    // Positions still increase continuously: 0, 1, 2, ...
    for (position, (base, digit)) in standard
        .bytes()
        .rev()
        .cycle()
        .zip(vote.bytes().rev())
        .enumerate()
    {
        let base = u128::from(base - b'0');
        let digit = u128::from(digit - b'0');
        let weight = base
            .checked_pow(position.try_into()?)
            .ok_or("Position weight exceeds u128")?;
        let term = digit.checked_mul(weight).ok_or("Vote term exceeds u128")?;
        value = value.checked_add(term).ok_or("Vote exceeds u128")?;
    }

    Ok(value)
}

fn main() -> Result<(), Box<dyn Error>> {
    let input = fs::read_to_string("inputs/input.txt")?;
    let mut total = 0_u128;

    for (index, line) in input.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value = vote_value(line)
            .map_err(|error| format!("Line {}: {error}", index + 1))?;
        total = total.checked_add(value).ok_or("Total exceeds u128")?;
    }

    println!("{total}");
    Ok(())
}
```

## Part 3

### Solution 1: mixed radix, brute force

A vote is invalid, and scores 0, if a smaller integer gives the same value under the same position weights. Precompute the weights and check every smaller candidate.

```rust
use std::error::Error;
use std::fs;

// Interpret an ordinary integer's decimal digits using the ISO2 weights.
// Overflow means it cannot equal any target that fits in u128.
fn decimal_value(mut number: u64, weights: &[u128]) -> Option<u128> {
    let mut value = 0_u128;
    let mut position = 0;
    while number > 0 {
        let digit = u128::from(number % 10);
        value = value.checked_add(digit.checked_mul(weights[position])?)?;
        number /= 10;
        position += 1;
    }
    Some(value)
}

fn vote_score(line: &str) -> Result<u128, Box<dyn Error>> {
    let mut fields = line.split_whitespace();
    let standard = fields
        .next()
        .and_then(|field| field.strip_prefix("ISO2-"))
        .ok_or("Expected an ISO2- standard")?;
    let vote = fields.next().ok_or("Missing vote")?;

    if fields.next().is_some()
        || standard.is_empty()
        || !standard.bytes().all(|digit| digit.is_ascii_digit())
        || !vote.bytes().all(|digit| digit.is_ascii_digit())
    {
        return Err("Expected a nonempty digit pattern and a digit vote".into());
    }

    let mut value = 0_u128;
    let mut weights = Vec::with_capacity(vote.len());

    // Repeat the pattern from right to left; stop when the vote ends.
    // Positions still increase continuously: 0, 1, 2, ...
    for (position, (base, digit)) in standard
        .bytes()
        .rev()
        .cycle()
        .zip(vote.bytes().rev())
        .enumerate()
    {
        let base = u128::from(base - b'0');
        let digit = u128::from(digit - b'0');
        let weight = base
            .checked_pow(position.try_into()?)
            .ok_or("Position weight exceeds u128")?;
        weights.push(weight);
        let term = digit.checked_mul(weight).ok_or("Vote term exceeds u128")?;
        value = value.checked_add(term).ok_or("Vote exceeds u128")?;
    }

    // A smaller integer has no more digits than this vote, so the same
    // precomputed weights cover every possible smaller representation.
    let representation: u64 = vote.parse()?;
    if (0..representation)
        .any(|candidate| decimal_value(candidate, &weights) == Some(value))
    {
        return Ok(0); // Invalid votes contribute nothing to the score.
    }

    Ok(value)
}

fn main() -> Result<(), Box<dyn Error>> {
    let input = fs::read_to_string("inputs/input.txt")?;
    let mut total = 0_u128;

    for (index, line) in input.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value = vote_score(line)
            .map_err(|error| format!("Line {}: {error}", index + 1))?;
        total = total.checked_add(value).ok_or("Total exceeds u128")?;
    }

    println!("{total}");
    Ok(())
}
```

# Quest 4

## Part 1

### Solution 1: parsing, hash map aggregation, sorting, weighted sum

Parse each `id=… quest=… part=… time=…` log line and total the time per participant. Sort the totals in ascending order and add `rank * time`, where the fastest participant has rank 1.

```cpp
void solve() {
    string line;
    map<int, int> times;
    while (getline(cin, line)) {
        int id, quest, part, time;
        sscanf(line.c_str(), "id=%d quest=%d part=%d time=%d", &id, &quest, &part, &time);
        times[id] += time;
    }
    vector<int> A;
    for (auto &[id, time] : times) {
        A.emplace_back(time);
    }
    sort(A.begin(), A.end());
    int ans = 0;
    for (int i = 0; i < A.size(); ++i) {
        ans += (i + 1) * A[i];
    }
    cout << ans << "\n";
}
```

## Part 2

### Solution 1: parsing, sorting, custom comparator

Track each participant's total time and number of completed parts. Sort by parts completed (most first), then by total time (least first), and add `rank * time` as in part 1.

```cpp
void solve() {
    string line;
    map<int, int> times, parts;
    while (getline(cin, line)) {
        int id, quest, part, time;
        sscanf(line.c_str(), "id=%d quest=%d part=%d time=%d", &id, &quest, &part, &time);
        times[id] += time;
        parts[id]++;
    }
    vector<pair<int, int>> A;
    for (auto &[id, time] : times) {
        A.emplace_back(time, parts[id]);
    }
    sort(A.begin(), A.end(), [](const pair<int, int> &a, const pair<int, int> &b) {
        if (a.second != b.second) {
            return a.second > b.second;
        }
        return a.first < b.first;
    });
    int ans = 0;
    for (int i = 0; i < A.size(); ++i) {
        ans += (i + 1) * A[i].first;
    }
    cout << ans << "\n";
}
```

## Part 3

### Solution 1: simulation, sorting, competition ranking

Group results by quest. For each part of each quest, rank everyone who finished it by cumulative time through that part. Tied times share a rank (competition ranking, 1, 2, 2, 4). A participant gets `max(0, 50 * part - rank + 1)` points. Then rank the final scores in descending order, again with shared ranks, and add `rank * score`.

```cpp
struct Result {
    long long time[3]{};
    bool done[3]{};
};

void solve() {
    string line;
    map<int, map<int, Result>> quests;
    map<int, long long> score;
    while (getline(cin, line)) {
        int id, quest, part, time;
        sscanf(line.c_str(), "id=%d quest=%d part=%d time=%d", &id, &quest, &part, &time);
        quests[quest][id].time[part - 1] = time;
        quests[quest][id].done[part - 1] = true;
        score[id] = 0;
    }
    for (auto &[quest, people] : quests) {
        for (int part = 0; part < 3; ++part) {
            vector<pair<long long, int>> v;

            for (auto &[id, r] : people) {
                if (!r.done[part]) continue;

                long long total = 0;
                for (int k = 0; k <= part; ++k)
                    if (r.done[k]) total += r.time[k];

                v.emplace_back(total, id);
            }

            sort(v.begin(), v.end());

            int rank = 0;
            for (int i = 0; i < (int)v.size(); ++i) {
                if (i == 0 || v[i].first != v[i - 1].first)
                    rank = i + 1;

                score[v[i].second] += max(0, 50 * (part + 1) - rank + 1);
            }
        }
    }
    vector<long long> scores;
    for (auto &[id, s] : score)
        scores.push_back(s);

    sort(scores.rbegin(), scores.rend());

    int rank = 0;
    long long ans = 0;

    for (int i = 0; i < (int)scores.size(); ++i) {
        if (i == 0 || scores[i] != scores[i - 1])
            rank = i + 1;

        ans += rank * scores[i];
    }

    cout << ans << '\n';
}
```

# Quest 5

## Part 1

### Solution 1: grid, flood fill, dfs, 8-directional neighbors

Start a recursive flood fill at the centre of the grid. It moves to an 8-neighbor only if that cell has at least five neighbors that are not `0`. Each visited cell becomes `#`, and the answer is the number of `#` cells.

```cpp
int R, C;
vector<vector<char>> grid;

bool inBounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

int score(int r, int c) {
    int ans = 0;
    for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) {
                continue;
            }
            int nr = r + dr, nc = c + dc;
            if (!inBounds(nr, nc)) {
                continue;
            }
            if (grid[nr][nc] != '0') {
                ans++;
            }
        }
    }
    return ans;
}

void search(int r, int c) {
    if (!inBounds(r, c) || grid[r][c] == '#') {
        return;
    }
    grid[r][c] = '#';
    for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) {
                continue;
            }
            int nr = r + dr, nc = c + dc;
            if (score(nr, nc) >= 5) {
                search(nr, nc);
            }
        }
    }
}

void solve() {
    string line;
    while (getline(cin, line)) {
        C = line.size();
        R++;
        grid.emplace_back(line.begin(), line.end());
    }
    search(R / 2, C / 2);
    int ans = 0;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] == '#') {
                ans++;
            }
        }
    }
    cout << ans << "\n";
}
```

## Part 2

### Solution 1: grid, multi-source flood fill, dfs

Build the part 1 region first. Then seed a second flood fill from every cell that borders a cell outside the region. It turns `#` into sand `=` and spreads to cells with at least five sand neighbors. Count the sand cells.

```cpp
int R, C;
vector<vector<char>> grid;

bool inBounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

int score(int r, int c) {
    int ans = 0;
    for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) {
                continue;
            }
            int nr = r + dr, nc = c + dc;
            if (!inBounds(nr, nc)) {
                continue;
            }
            if (grid[nr][nc] != '0') {
                ans++;
            }
        }
    }
    return ans;
}

int score2(int r, int c) {
    int ans = 0;
    for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) {
                continue;
            }
            int nr = r + dr, nc = c + dc;
            if (!inBounds(nr, nc)) {
                continue;
            }
            if (grid[nr][nc] == '=') {
                ans++;
            }
        }
    }
    return ans;
}

void search(int r, int c) {
    if (!inBounds(r, c) || grid[r][c] == '#') {
        return;
    }
    grid[r][c] = '#';
    for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) {
                continue;
            }
            int nr = r + dr, nc = c + dc;
            if (score(nr, nc) >= 5) {
                search(nr, nc);
            }
        }
    }
}

void dfs(int r, int c) {
    if (!inBounds(r, c) || grid[r][c] != '#') {
        return;
    }
    grid[r][c] = '=';
    for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) {
                continue;
            }
            int nr = r + dr, nc = c + dc;
            if (score2(nr, nc) >= 5) {
                dfs(nr, nc);
            }
        }
    }
}

void solve() {
    string line;
    while (getline(cin, line)) {
        C = line.size();
        R++;
        grid.emplace_back(line.begin(), line.end());
    }
    search(R / 2, C / 2);
    vector<pair<int, int>> sand;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) {
                        continue;
                    }
                    int nr = r + dr, nc = c + dc;
                    if (!inBounds(nr, nc) || grid[nr][nc] != '#') {
                        sand.emplace_back(r, c);
                    }
                }
            }
        }
    }
    for (auto [r, c] : sand) {
        dfs(r, c);
    }
    int ans = 0;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] == '=') {
                ans++;
            }
        }
    }
    cout << ans << "\n";
}
```

## Part 3

### Solution 1: grid, cellular automaton, stencil check

After the part 1 and part 2 floods, plant a tree `@` on each `#` cell whose 5×5 neighborhood, without the corners, is all land or trees. Then run two synchronous growth rounds, reading the old grid and writing a copy. A `#` becomes a tree if it has at least four tree neighbors and no sand neighbor. Count the trees.

```cpp
int R, C;
vector<vector<char>> grid;

bool inBounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

int score(int r, int c) {
    int ans = 0;
    for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) {
                continue;
            }
            int nr = r + dr, nc = c + dc;
            if (!inBounds(nr, nc)) {
                continue;
            }
            if (grid[nr][nc] != '0') {
                ans++;
            }
        }
    }
    return ans;
}

int score2(int r, int c) {
    int ans = 0;
    for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) {
                continue;
            }
            int nr = r + dr, nc = c + dc;
            if (!inBounds(nr, nc)) {
                continue;
            }
            if (grid[nr][nc] == '=') {
                ans++;
            }
        }
    }
    return ans;
}

void search(int r, int c) {
    if (!inBounds(r, c) || grid[r][c] == '#') {
        return;
    }
    grid[r][c] = '#';
    for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) {
                continue;
            }
            int nr = r + dr, nc = c + dc;
            if (score(nr, nc) >= 5) {
                search(nr, nc);
            }
        }
    }
}

void dfs(int r, int c) {
    if (!inBounds(r, c) || grid[r][c] != '#') {
        return;
    }
    grid[r][c] = '=';
    for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) {
                continue;
            }
            int nr = r + dr, nc = c + dc;
            if (score2(nr, nc) >= 5) {
                dfs(nr, nc);
            }
        }
    }
}

bool fitsTree(int r, int c) {
    if (grid[r][c] != '#') return false;
    for (int dr = -2; dr <= 2; ++dr) {
        for (int dc = -2; dc <= 2; ++dc) {
            if (dr == 0 && dc == 0) continue;
            if (abs(dr) == 2 && abs(dc) == 2) continue;
            int nr = r + dr, nc = c + dc;
            if (!inBounds(nr, nc)) return false;
            if (grid[nr][nc] != '#' && grid[nr][nc] != '@') return false;
        }
    }
    return true;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        C = line.size();
        R++;
        grid.emplace_back(line.begin(), line.end());
    }
    search(R / 2, C / 2);
    vector<pair<int, int>> sand;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) {
                        continue;
                    }
                    int nr = r + dr, nc = c + dc;
                    if (!inBounds(nr, nc) || grid[nr][nc] != '#') {
                        sand.emplace_back(r, c);
                    }
                }
            }
        }
    }
    for (auto [r, c] : sand) {
        dfs(r, c);
    }
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (fitsTree(r, c)) grid[r][c] = '@';
        }
    }

    // Each growth round reads the old grid and writes to a separate copy.
    for (int step = 0; step < 2; ++step) {
        auto next = grid;
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                if (grid[r][c] != '#') continue;
                int trees = 0;
                bool nearSand = false;
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        int nr = r + dr, nc = c + dc;
                        if (!inBounds(nr, nc)) continue;
                        trees += grid[nr][nc] == '@';
                        nearSand |= grid[nr][nc] == '=';
                    }
                }
                if (trees >= 4 && !nearSand) next[r][c] = '@';
            }
        }
        grid.swap(next);
    }

    int ans = 0;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] == '@') {
                ans++;
            }
        }
    }
    cout << ans << "\n";
}
```

# Quest 6

## Part 1

### Solution 1: graph, adjacency list, dfs, reachability

Parse `node:child,child,…` lines into a directed graph and run a DFS from `NULL`. The answer is the number of reachable nodes.

```cpp
const string SRC = "NULL";
unordered_map<string, vector<string>> adj;
unordered_set<string> vis;

void dfs(string u) {
    if (vis.count(u)) return;
    vis.insert(u);
    for (const auto &v : adj[u]) {
        dfs(v);
    }
}

void solve() {
    string line;

    while (getline(cin, line)) {
        if (line.empty()) continue;

        int pos = line.find(':');
        string node = line.substr(0, pos);
        string neighbors = line.substr(pos + 1);

        stringstream ss(neighbors);
        string neighbor;

        while (getline(ss, neighbor, ',')) {
            adj[node].emplace_back(neighbor);
        }
    }
    dfs(SRC);
    cout << vis.size() << "\n";
}
```

## Part 2

### Solution 1: graph, reversed edges, dfs, reachability

Same parsing, but the edges are reversed, so each listed neighbor points back to the node. Run a DFS from `NULL` and count the reachable nodes other than `NULL`.

```cpp
const string SRC = "NULL";
unordered_map<string, vector<string>> adj;
unordered_set<string> vis;

void dfs(string u) {
    if (vis.count(u)) return;
    vis.insert(u);
    for (const auto &v : adj[u]) {
        dfs(v);
    }
}

void solve() {
    string line;

    while (getline(cin, line)) {
        if (line.empty()) continue;

        int pos = line.find(':');
        string node = line.substr(0, pos);
        string neighbors = line.substr(pos + 1);

        stringstream ss(neighbors);
        string neighbor;

        while (getline(ss, neighbor, ',')) {
            adj[neighbor].emplace_back(node);
        }
    }
    dfs(SRC);
    cout << vis.size() - 1 << "\n";
}
```

## Part 3

### Solution 1: graph, reversed edges, dfs, counting

Using the reversed graph, run a DFS from each of `NULLv1`, `NULLv2` and `NULLv3`. Count how many sources reach each node, and answer with the number of nodes reached from at least two.

```cpp
const vector<string> SRC = {"NULLv1", "NULLv2", "NULLv3"};
unordered_map<string, vector<string>> adj;
unordered_set<string> vis;

void dfs(string u) {
    if (vis.count(u)) return;
    vis.insert(u);
    for (const auto &v : adj[u]) {
        dfs(v);
    }
}

void solve() {
    string line;

    while (getline(cin, line)) {
        if (line.empty()) continue;

        int pos = line.find(':');
        string node = line.substr(0, pos);
        string neighbors = line.substr(pos + 1);

        stringstream ss(neighbors);
        string neighbor;

        while (getline(ss, neighbor, ',')) {
            adj[neighbor].emplace_back(node);
        }
    }

    unordered_map<string, int> counter;

    for (const auto &src : SRC) {
        vis.clear();
        dfs(src);
        for (const auto &v : vis) {
            counter[v]++;
        }
    }
    int ans = 0;
    for (const auto &[node, cnt] : counter) {
        if (cnt >= 2) ans++;
    }
    cout << ans << "\n";
}
```

# Quest 7

## Part 1

### Solution 1: graph, path counting, layered dp

Each node has a base energy. A pulse starts at node 15 with strength 5 and loses 1 per hop. Rather than following every path, keep a map of how many paths reach each node at each level. Every arrival at strength `i` adds `i * count`, and the answer is that total plus the base energies.

```cpp
struct Node {
    int energy;
    vector<int> connections;
};

unordered_map<int, Node> adj;

void solve() {
    string line;
    int ans = 0;
    while (getline(cin, line)) {
        int id, energy;
        sscanf(line.c_str(), "id=%d, energy=%d", &id, &energy);

        string rest = line.substr(line.find("connections=") + 12);

        stringstream ss(rest);
        string token;

        while (getline(ss, token, ',')) {
            adj[id].connections.emplace_back(stoi(token));
        }

        adj[id].energy = energy;
        ans += energy;
    }
    unordered_map<int, int> freq, nextFreq;
    freq[15] = 1;
    for (int i = 5; i > 0; --i) {
        nextFreq.clear();
        for (const auto &[id, cnt] : freq) {
            for (int v : adj[id].connections) {
                nextFreq[v] += cnt;
            }
            ans += i * cnt;
        }
        swap(freq, nextFreq);
    }
    cout << ans << "\n";
}
```

## Part 2

### Solution 1: graph, path counting, layered dp

Same layered path-count DP, but starting from the node with the most connections, with strength 10 and 64-bit sums.

```cpp
struct Node {
    int energy;
    vector<int> connections;
};

unordered_map<int, Node> adj;

void solve() {
    string line;
    int64 ans = 0;
    while (getline(cin, line)) {
        int id, energy;
        sscanf(line.c_str(), "id=%d, energy=%d", &id, &energy);

        string rest = line.substr(line.find("connections=") + 12);

        stringstream ss(rest);
        string token;

        while (getline(ss, token, ',')) {
            adj[id].connections.emplace_back(stoi(token));
        }

        adj[id].energy = energy;
        ans += energy;
    }
    int src = 1, best = 0;
    for (const auto &[id, node] : adj) {
        if (node.connections.size() > best) {
            best = node.connections.size(), src = id;
        }
    }
    unordered_map<int, int64> freq, nextFreq;
    freq[src] = 1;
    for (int i = 10; i > 0; --i) {
        nextFreq.clear();
        for (const auto &[id, cnt] : freq) {
            for (int v : adj[id].connections) {
                nextFreq[v] += cnt;
            }
            ans += 1LL * i * cnt;
        }
        swap(freq, nextFreq);
    }
    cout << ans << "\n";
}
```

## Part 3

### Solution 1: graph, simulation, brute force over sources

Try every node as the source. Path counts are kept per strength level (1–10). When a node's accumulated energy reaches 1,000,000, it explodes: its energy resets to 0, it blocks further pulses, and it sends a fresh strength-10 pulse to its neighbors that have not exploded. Run until no pulses remain, add up the energy left, and keep the maximum over all sources.

```cpp
struct Node {
    int energy;
    vector<int> connections;
};

const int threshold = 1'000'000;
// const int threshold = 100;

unordered_map<int, Node> adj;
unordered_map<int, int64> energySum;

void solve() {
    string line;
    while (getline(cin, line)) {
        int id, energy;
        sscanf(line.c_str(), "id=%d, energy=%d", &id, &energy);

        string rest = line.substr(line.find("connections=") + 12);

        stringstream ss(rest);
        string token;

        while (getline(ss, token, ',')) {
            adj[id].connections.emplace_back(stoi(token));
        }

        adj[id].energy = energy;
    }
    int64 ans = 0;
    for (const auto &[src, node] : adj) {
        unordered_set<int> exploded;
        unordered_map<int, int64> freq[11], nextFreq[11];
        for (auto &[id, node] : adj) {
            energySum[id] = node.energy;
        }
        freq[10][src] = 1;
        while (true) {
            for (int i = 1; i <= 10; ++i) nextFreq[i].clear();
            for (int i = 1; i <= 10; ++i) {
                for (const auto &[id, cnt] : freq[i]) {
                    if (exploded.count(id)) continue;
                    for (int v : adj[id].connections) {
                        if (exploded.count(v)) continue;
                        nextFreq[i - 1][v] += cnt;
                    }
                    energySum[id] += 1LL * i * cnt;
                }
            }
            for (const auto &[id, sum] : energySum) {
                if (sum >= threshold) {
                    exploded.insert(id);
                    energySum[id] = 0;
                    for (int v : adj[id].connections) {
                        if (!exploded.count(v)) {
                            nextFreq[10][v] += 1;
                        }
                    }
                }
            }
            bool empty = true;
            for (int i = 1; i <= 10; ++i) {
                if (!nextFreq[i].empty()) {
                    empty = false;
                    break;
                }
            }
            if (empty) break;
            swap(freq, nextFreq);
        }
        int64 cand = 0;
        for (const auto &[id, sum] : energySum) {
            cand += sum;
        }
        ans = max(ans, cand);
    }
    cout << ans << "\n";
}
```

# Quest 8

## Part 1

### Solution 1: grid, line of sight, decaying shadow

Cast a diagonal ray from every cell in the left column and top row. A cell is lit when its height is greater than the current shadow. The shadow then takes that height, and it drops by 1 every step. Count the lit cells over all rays.

```cpp
int R, C;
vector<vector<char>> grid;

int calc(int sr, int sc) {
    int ans = 0;
    for (int r = sr, c = sc, s = 0; r < R && c < C; ++r, ++c, --s) {
        if (grid[r][c] == '.') continue;
        int h = grid[r][c] - '0';
        if (h > s) {
            ++ans;
            s = h;
        }
    }
    return ans;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        vector<char> row;
        for (char c : line) {
            row.emplace_back(c);
        }
        grid.emplace_back(row);
    }
    int ans = 0;
    R = grid.size(), C = grid[0].size();
    for (int r = 0; r < R; ++r) {
        ans += calc(r, 0);
    }
    for (int c = 1; c < C; ++c) {
        ans += calc(0, c);
    }
    cout << ans << "\n";
}
```

## Part 2

### Solution 1: grid, line of sight, ray casting in six directions

Same shadow rule, with rays cast from every border cell in the six directions the grid uses (horizontal plus the four diagonals). A cell lit by several rays is counted once per ray.

```cpp
int R, C;
vector<vector<char>> grid;

bool inBounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

int calc(int sr, int sc, int dr, int dc) {
    int ans = 0;
    for (int r = sr, c = sc, s = 0; inBounds(r, c); r += dr, c += dc) {
        if (grid[r][c] == '.') continue;
        int h = grid[r][c] - '0';
        if (h > s) {
            ++ans;
            s = h;
        }
        --s;
    }
    return ans;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        vector<char> row;
        for (char c : line) {
            row.emplace_back(c);
        }
        grid.emplace_back(row);
    }
    int ans = 0;
    R = grid.size(), C = grid[0].size();
    for (int r = 0; r < R; ++r) {
        ans += calc(r, 0, 1, 1);
        ans += calc(r, 0, 0, 1);
        ans += calc(r, 0, -1, 1);
        ans += calc(r, C - 1, 1, -1);
        ans += calc(r, C - 1, 0, -1);
        ans += calc(r, C - 1, -1, -1);
    }
    for (int c = 1; c < C; ++c) {
        ans += calc(0, c, 1, 1);
        ans += calc(R - 1, c, -1, 1);
    }
    for (int c = 0; c + 1 < C; ++c) {
        ans += calc(0, c, 1, -1);
        ans += calc(R - 1, c, -1, -1);
    }
    cout << ans << "\n";
}
```

## Part 3

### Solution 1: simulation, precomputed rays, line of sight

Precompute, for each of the six directions, the rays of non-empty cells. In each round, regrowing cells go up by 1, then light comes from one direction (cycling through the six), and every lit cell grows. A cell that reaches height 10 adds a soldier to the army and is reset to a seeded state. Add up the lit cells over all rounds until the army reaches 100,000.

```cpp
const int TARGET = 100'000, EMPTY = -4, SEEDED = -3;
int R, C;
vector<vector<int>> grid;
const int dr[6] = {1, 1, 0, -1, -1, 0};
const int dc[6] = {1, -1, -1, -1, 1, 1};
vector<vector<pair<int, int>>> rays[6];

bool inBounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

vector<pair<int, int>> calc(int d) {
    vector<pair<int, int>> ans;
    for (const auto &ray : rays[d]) {
        int shadow = 0;
        for (const auto &[r, c] : ray) {
            int h = grid[r][c];
            if (h > shadow) {
                ans.emplace_back(r, c);
                shadow = h;
            }
            shadow = max(0, shadow - 1);
        }
    }
    return ans;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        vector<int> row;
        for (char c : line) {
            if (c == '.') row.emplace_back(EMPTY);
            else row.emplace_back(c - '0');
        }
        grid.emplace_back(row);
    }
    R = grid.size(), C = grid[0].size();
    for (int d = 0; d < 6; ++d) {
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                if (inBounds(r - dr[d], c - dc[d])) continue;
                vector<pair<int, int>> ray;
                for (int i = r, j = c; inBounds(i, j); i += dr[d], j += dc[d]) {
                    if (grid[i][j] == EMPTY) continue;
                    ray.emplace_back(i, j);
                }
                if (ray.empty()) continue;
                rays[d].emplace_back(ray);
            }
        }
    }
    int64 ans = 0;
    int army = 0, d = 0;
    while (army < TARGET) {
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                if (grid[r][c] > EMPTY && grid[r][c] < 1) {
                    ++grid[r][c];
                }
            }
        }
        vector<pair<int, int>> pos = calc(d);
        ans += pos.size();
        for (auto &[r, c] : pos) {
            if (++grid[r][c] == 10) {
                ++army;
                grid[r][c] = SEEDED;
            }
        }
        d = (d + 1) % 6;
    }
    cout << ans << "\n";
}
```

# Quest 9

## Part 1

### Solution 1: simulation, queue, level-order processing

Simulate a plant one time step at a time with a queue of branch ages. A branch that reaches the growth value creates an element and splits into two branches of half its age and one new branch. Count the time steps until the element count reaches the plant's limit, then add these over all plants.

```cpp
vector<pair<int, int>> plants;

int calc(int growth, int limit) {
    int elements = 0, time = 0;
    queue<int> branches;
    branches.emplace(0);
    while (elements < limit) {
        int sz = branches.size();
        elements += sz;
        while (sz--) {
            int branch = branches.front();
            branches.pop();
            branch++;
            if (branch < growth) {
                branches.emplace(branch);
                continue;
            }
            elements++;
            branches.emplace(branch / 2);
            branches.emplace(branch / 2);
            branches.emplace(1);
        }
        time++;
    }
    return time;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        int id, growth, limit;
        sscanf(line.c_str(), "id=%d, growth=%d, limit=%d", &id, &growth, &limit);
        plants.emplace_back(growth, limit);
    }
    int ans = 0;
    for (auto &[growth, limit] : plants) {
        ans += calc(growth, limit);
    }
    cout << ans << "\n";
}
```

## Part 2

### Solution 1: simulation, queue

Same simulation, but only leaves (splits) are counted toward the limit.

```cpp
vector<pair<int, int>> plants;

int calc(int growth, int limit) {
    int leaves = 1, time = 0;
    queue<int> branches;
    branches.emplace(0);
    while (leaves < limit) {
        int sz = branches.size();
        while (sz--) {
            int branch = branches.front();
            branches.pop();
            branch++;
            if (branch < growth) {
                branches.emplace(branch);
                continue;
            }
            leaves++;
            branches.emplace(branch / 2);
            branches.emplace(branch / 2);
            branches.emplace(1);
        }
        time++;
    }
    return time;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        int id, growth, limit;
        sscanf(line.c_str(), "id=%d, growth=%d, limit=%d", &id, &growth, &limit);
        plants.emplace_back(growth, limit);
    }
    int ans = 0;
    for (auto &[growth, limit] : plants) {
        ans += calc(growth, limit);
    }
    cout << ans << "\n";
}
```

## Part 3

### Solution 1: discrete event simulation, priority queue, grouping identical events

Limits are too large to simulate each branch. Every branch that splits at time `t` creates two branches that split at `t + growth/2 + 1` and one that splits at `t + growth - 1`. Store the number of branches splitting at each time in a map, and process times in increasing order with a min-heap. This handles all identical branches together, until the leaf count reaches the limit.

```cpp
vector<pair<int64, int64>> plants;

int64 calc(int64 growth, int64 limit) {
    int64 leaves = 1, time = 1;
    map<int64, int64> counter;
    priority_queue<int64, vector<int64>, greater<int64>> minheap;
    counter[growth] = 1;
    minheap.emplace(growth);
    while (leaves < limit) {
        time = minheap.top();
        minheap.pop();
        int64 cnt = counter[time];
        leaves += cnt;
        int64 x1 = growth / 2 + time + 1, x2 = growth + time - 1;
        if (counter[x1] == 0) minheap.emplace(x1);
        if (counter[x2] == 0) minheap.emplace(x2);
        counter[x1] += cnt * 2;
        counter[x2] += cnt;
    }
    return time;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        int id;
        int64 growth, limit;
        sscanf(line.c_str(), "id=%d, growth=%lld, limit=%lld", &id, &growth, &limit);
        plants.emplace_back(growth, limit);
    }
    int64 ans = 0;
    for (auto &[growth, limit] : plants) {
        ans += calc(growth, limit);
    }
    cout << ans << "\n";
}
```

# Quest 10

## Part 1

### Solution 1: grid, simulation

Each ghost moves forward. If a wall is in the way, it turns right instead, which counts as a collision. After everyone has moved, ghosts sharing a cell each reverse direction and count a collision. Add up the collisions over 10 rounds.

```cpp
struct Ghost {
    int r, c, d;
    Ghost(int r, int c, int d) : r(r), c(c), d(d) {}
};
const char WALL = '#', EMPTY = '.';
const int TARGET = 10;
int R, C;
vector<vector<char>> grid;
int dr[4] = {-1, 0, 1, 0};
int dc[4] = {0, 1, 0, -1};
vector<Ghost> ghosts;

/**
^
>
V
<
 */

int calc() {
    int N = ghosts.size();
    int collisions = 0;
    map<pair<int, int>, vector<int>> pos;
    for (int i = 0; i < N; ++i) {
        Ghost &g = ghosts[i];
        int nr = g.r + dr[g.d], nc = g.c + dc[g.d];
        if (grid[nr][nc] == WALL) {
            g.d = (g.d + 1) % 4;
            collisions++;
        } else {
            g.r = nr;
            g.c = nc;
        }
        pos[{g.r, g.c}].emplace_back(i);
    }
    for (auto &[pos_key, indices] : pos) {
        if (indices.size() == 1) continue;
        collisions += indices.size();
        for (int i : indices) {
            ghosts[i].d = (ghosts[i].d + 2) % 4;
        }
    }
    return collisions;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        vector<char> row;
        for (char c : line) {
            row.emplace_back(c);
        }
        grid.emplace_back(row);
    }
    R = grid.size(), C = grid[0].size();
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] == WALL || grid[r][c] == EMPTY) {
                continue;
            }
            if (grid[r][c] == '^') {
                ghosts.emplace_back(r, c, 0);
            }
            if (grid[r][c] == '>') {
                ghosts.emplace_back(r, c, 1);
            }
            if (grid[r][c] == 'v') {
                ghosts.emplace_back(r, c, 2);
            }
            if (grid[r][c] == '<') {
                ghosts.emplace_back(r, c, 3);
            }
            grid[r][c] = EMPTY;
        }
    }
    int ans = 0;
    for (int i = 0; i < TARGET; ++i) {
        ans += calc();
    }
    cout << ans << "\n";
}
```

## Part 2

### Solution 1: grid, simulation

Same movement rules, but each collision costs 1 HP, starting from 10,000. Dead ghosts stop moving. Count the rounds until every ghost is dead.

```cpp
struct Ghost {
    int r, c, d, hp;
    Ghost(int r, int c, int d, int hp) : r(r), c(c), d(d), hp(hp) {}
};
const char WALL = '#', EMPTY = '.';
const int TARGET = 10, INITIAL_HP = 10'000;
int R, C;
vector<vector<char>> grid;
int dr[4] = {-1, 0, 1, 0};
int dc[4] = {0, 1, 0, -1};
vector<Ghost> ghosts;

/**
^
>
V
<
 */

int calc() {
    int N = ghosts.size();
    int dead = 0;
    map<pair<int, int>, vector<int>> pos;
    for (int i = 0; i < N; ++i) {
        Ghost &g = ghosts[i];
        if (g.hp <= 0) continue;
        int nr = g.r + dr[g.d], nc = g.c + dc[g.d];
        if (grid[nr][nc] == WALL) {
            g.d = (g.d + 1) % 4;
            g.hp--;
            if (g.hp <= 0) dead++;
        } else {
            g.r = nr;
            g.c = nc;
        }
        if (g.hp <= 0) continue;
        pos[{g.r, g.c}].emplace_back(i);
    }
    for (auto &[pos_key, indices] : pos) {
        if (indices.size() == 1) continue;
        for (int i : indices) {
            ghosts[i].hp--;
            if (ghosts[i].hp <= 0) dead++;
            ghosts[i].d = (ghosts[i].d + 2) % 4;
        }
    }
    return dead;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        vector<char> row;
        for (char c : line) {
            row.emplace_back(c);
        }
        grid.emplace_back(row);
    }
    R = grid.size(), C = grid[0].size();
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] == WALL || grid[r][c] == EMPTY) {
                continue;
            }
            if (grid[r][c] == '^') {
                ghosts.emplace_back(r, c, 0, INITIAL_HP);
            }
            if (grid[r][c] == '>') {
                ghosts.emplace_back(r, c, 1, INITIAL_HP);
            }
            if (grid[r][c] == 'v') {
                ghosts.emplace_back(r, c, 2, INITIAL_HP);
            }
            if (grid[r][c] == '<') {
                ghosts.emplace_back(r, c, 3, INITIAL_HP);
            }
            grid[r][c] = EMPTY;
        }
    }
    int ans = 0, rem = ghosts.size();
    while (rem > 0) {
        rem -= calc();
        ans++;
    }
    cout << ans << "\n";
}
```

## Part 3

### Solution 1: simulation, cycle detection, fast-forwarding

With 10^12 HP, direct simulation is too slow. The state key is the position and direction of every living ghost, without HP. When a state repeats, the HP lost by each ghost during one cycle is known. Skip as many whole cycles as possible without any ghost dying (`(hp - 1) / damage`), then clear the history and continue. The history is also cleared whenever a ghost dies, since the movement pattern changes.

```cpp
struct Ghost {
    int r, c, d;
    int64 hp;
};

struct Snapshot {
    int64 round;
    vector<int64> hp;
};

const int64 INITIAL_HP = 1'000'000'000'000LL;

const int dr[4] = {-1, 0, 1, 0};
const int dc[4] = {0, 1, 0, -1};

vector<string> grid;
vector<Ghost> ghosts;

// HP is deliberately excluded from the key.
// Dead ghosts are represented by X.
string stateKey() {
    string key;

    for (const auto &g : ghosts) {
        if (g.hp == 0) {
            key += "X;";
        } else {
            key += to_string(g.r) + "," +
                   to_string(g.c) + "," +
                   to_string(g.d) + ";";
        }
    }

    return key;
}

// Simulate exactly one round.
int step() {
    map<pair<int, int>, vector<int>> pos;
    int died = 0;

    for (int i = 0; i < (int)ghosts.size(); ++i) {
        auto &g = ghosts[i];

        if (g.hp == 0) continue;

        int nr = g.r + dr[g.d];
        int nc = g.c + dc[g.d];

        if (grid[nr][nc] == '#') {
            g.d = (g.d + 1) % 4;

            if (--g.hp == 0) {
                ++died;
                continue;
            }
        } else {
            g.r = nr;
            g.c = nc;
        }

        pos[{g.r, g.c}].push_back(i);
    }

    for (auto &[cell, indices] : pos) {
        if (indices.size() < 2) continue;

        for (int i : indices) {
            auto &g = ghosts[i];

            g.d = (g.d + 2) % 4;

            if (--g.hp == 0) {
                ++died;
            }
        }
    }

    return died;
}

void solve() {
    string line;

    while (getline(cin, line)) {
        if (!line.empty()) {
            grid.push_back(line);
        }
    }

    if (grid.empty()) return;

    const string dirs = "^>v<";

    for (int r = 0; r < (int)grid.size(); ++r) {
        for (int c = 0; c < (int)grid[r].size(); ++c) {
            auto d = dirs.find(grid[r][c]);

            if (d != string::npos) {
                ghosts.push_back({
                    r, c, (int)d, INITIAL_HP
                });
                grid[r][c] = '.';
            }
        }
    }

    int64 rounds = 0;
    int alive = ghosts.size();

    unordered_map<string, Snapshot> seen;

    while (alive > 0) {
        string key = stateKey();
        auto it = seen.find(key);

        if (it == seen.end()) {
            Snapshot snapshot;
            snapshot.round = rounds;

            for (const auto &g : ghosts) {
                snapshot.hp.push_back(g.hp);
            }

            seen.emplace(move(key), move(snapshot));
        } else {
            // Identical movement configuration found.
            const Snapshot &prev = it->second;

            int64 cycleLength = rounds - prev.round;
            int64 cyclesToSkip = LLONG_MAX;

            // Determine how many whole cycles can pass
            // without any Nullghost dying.
            for (int i = 0; i < (int)ghosts.size(); ++i) {
                if (ghosts[i].hp == 0) continue;

                int64 damage =
                    prev.hp[i] - ghosts[i].hp;

                if (damage > 0) {
                    cyclesToSkip = min(
                        cyclesToSkip,
                        (ghosts[i].hp - 1) / damage
                    );
                }
            }

            if (cyclesToSkip == LLONG_MAX) {
                // No living ghost ever loses HP
                // in this repeating configuration.
                cout << -1 << '\n';
                return;
            }

            if (cyclesToSkip > 0) {
                // Fast-forward all surviving ghosts.
                for (int i = 0; i < (int)ghosts.size(); ++i) {
                    if (ghosts[i].hp == 0) continue;

                    int64 damage =
                        prev.hp[i] - ghosts[i].hp;

                    ghosts[i].hp -= cyclesToSkip * damage;
                }

                rounds += cyclesToSkip * cycleLength;

                // Rebuild cycle history from this point.
                seen.clear();
                continue;
            }
        }

        // Cannot safely skip any more cycles.
        // Simulate the next round normally.
        int died = step();

        ++rounds;
        alive -= died;

        if (died > 0) {
            // The remaining ghosts may follow
            // an entirely different cycle.
            seen.clear();
        }
    }

    cout << rounds << '\n';
}
```

# Quest 11

## Part 1

### Solution 1: graph, bfs, all-pairs shortest paths

Nodes form a cycle, and the input adds extra edges. Run a BFS from every node to get the total of all pairwise distances. The answer is the saving against a plain cycle, whose total is `N^3 / 4`.

```cpp
int N;
vector<vector<int>> adj;

int64 calc(int src) {
    int64 res = 0;
    vector<bool> vis(N, false);
    queue<int> q;
    int step = 0;
    q.emplace(src);
    vis[src] = true;
    while (!q.empty()) {
        int sz = q.size();
        for (int i = 0; i < sz; ++i) {
            int u = q.front();
            q.pop();
            res += step;
            for (int v : adj[u]) {
                if (!vis[v]) {
                    vis[v] = true;
                    q.emplace(v);
                }
            }
        }
        ++step;
    }
    return res;
}

void solve() {
    string portal;
    cin >> portal >> N;
    adj.assign(N, vector<int>());
    for (int i = 0; i < N; ++i) {
        int j = (i + 1) % N;
        adj[i].emplace_back(j);
        adj[j].emplace_back(i);
    }
    int u, v;
    while (cin >> u >> v) {
        --u;
        --v;
        adj[u].emplace_back(v);
        adj[v].emplace_back(u);
    }
    int64 total = 1LL * N * (1LL * N * N) / 4;
    int64 ans = 0;
    for (int i = 0; i < N; ++i) {
        ans += calc(i);
    }
    cout << total - ans << "\n";
}
```

## Part 2

### Solution 1: graph, bfs, all-pairs shortest paths, brute force

The base graph links each node to the next three. Compute the base total distance, add the input edges, then try every possible extra edge `(u, v)` with `v ≥ u + 3`. Recompute all distances for each and keep the minimum. The answer is the largest saving against the base total.

```cpp
const int64 INF = numeric_limits<int64>::max();
int N;
vector<vector<int>> adj;

int64 calc(int src) {
    int64 res = 0;
    vector<bool> vis(N, false);
    queue<int> q;
    int step = 0;
    q.emplace(src);
    vis[src] = true;
    while (!q.empty()) {
        int sz = q.size();
        for (int i = 0; i < sz; ++i) {
            int u = q.front();
            q.pop();
            res += step;
            for (int v : adj[u]) {
                if (!vis[v]) {
                    vis[v] = true;
                    q.emplace(v);
                }
            }
        }
        ++step;
    }
    return res;
}

void solve() {
    string portal;
    cin >> portal >> N;
    adj.assign(N, vector<int>());
    for (int i = 0; i < N; ++i) {
        int j = (i + 1) % N;
        int k = (i + 2) % N;
        int w = (i + 3) % N;
        adj[i].emplace_back(j);
        adj[j].emplace_back(i);
        adj[i].emplace_back(k);
        adj[k].emplace_back(i);
        adj[i].emplace_back(w);
        adj[w].emplace_back(i);
    }
    int64 total = 0;
    for (int i = 0; i < N; ++i) {
        total += calc(i);
    }
    int u, v;
    while (cin >> u >> v) {
        --u;
        --v;
        adj[u].emplace_back(v);
        adj[v].emplace_back(u);
    }
    int64 ans = INF;
    for (int u = 0; u < N; ++u) {
        for (int v = u + 3; v < N; ++v) {
            adj[u].emplace_back(v);
            adj[v].emplace_back(u);
            int64 cur = 0;
            for (int i = 0; i < N; ++i) {
                cur += calc(i);
            }
            ans = min(ans, cur);
            adj[u].pop_back();
            adj[v].pop_back();
        }
    }

    cout << total - ans << "\n";
}
```

## Part 3

### Solution 1: graph, bfs, brute force, permutations

For each offset `u`, the eight nodes `u, u + N/8, …` must be paired up by four new edges. Use `next_permutation` over the eight nodes and skip orderings where a pair is not in increasing order. Add the four edges, run all-pairs BFS, and keep the smallest total distance.

```cpp
const int64 INF = numeric_limits<int64>::max();
int N;
vector<vector<int>> adj;

int64 calc(int src) {
    int64 res = 0;
    vector<bool> vis(N, false);
    queue<int> q;
    int step = 0;
    q.emplace(src);
    vis[src] = true;
    while (!q.empty()) {
        int sz = q.size();
        for (int i = 0; i < sz; ++i) {
            int u = q.front();
            q.pop();
            res += step;
            for (int v : adj[u]) {
                if (!vis[v]) {
                    vis[v] = true;
                    q.emplace(v);
                }
            }
        }
        ++step;
    }
    return res;
}

void solve() {
    string portal;
    cin >> portal >> N;
    adj.assign(N, vector<int>());
    for (int i = 0; i < N; ++i) {
        int j = (i + 1) % N;
        int k = (i + 2) % N;
        int w = (i + 3) % N;
        adj[i].emplace_back(j);
        adj[j].emplace_back(i);
        adj[i].emplace_back(k);
        adj[k].emplace_back(i);
        adj[i].emplace_back(w);
        adj[w].emplace_back(i);
    }
    int64 total = 0;
    for (int i = 0; i < N; ++i) {
        total += calc(i);
    }
    int u, v;
    while (cin >> u >> v) {
        --u;
        --v;
        adj[u].emplace_back(v);
        adj[v].emplace_back(u);
    }
    int64 ans = INF;
    for (int u = 0; u < N / 8; ++u) {
        vector<int> nodes;
        for (int v = u; v < N; v += N / 8) {
            nodes.emplace_back(v);
        }
        assert(nodes.size() == 8);
        do {
            bool valid = true;
            for (int i = 0; i < 8; i += 2) {
                int a = nodes[i], b = nodes[i + 1];
                if (a > b) {
                    valid = false;
                    break;
                }
            }
            if (!valid) {
                continue;
            }
            for (int i = 0; i < 8; i += 2) {
                int a = nodes[i], b = nodes[i + 1];
                adj[a].emplace_back(b);
                adj[b].emplace_back(a);
            }
            int64 cur = 0;
            for (int j = 0; j < N; ++j) {
                cur += calc(j);
            }
            ans = min(ans, cur);
            for (int i = 0; i < 8; i += 2) {
                int a = nodes[i], b = nodes[i + 1];
                adj[a].pop_back();
                adj[b].pop_back();
            }
        } while (next_permutation(nodes.begin(), nodes.end()));
    }
    cout << total - ans << "\n";
}
```

# Quest 12

## Part 1

### Solution 1: grid, connected components, bfs, bounding box

Find each 4-connected component of non-`.` cells with a BFS and record its bounding box. Add `min(height, width)` for each component.

```cpp
vector<string> grid;
int R, C;

tuple<int, int, int, int> bfs(int sr, int sc) {
    queue<pair<int, int>> q;
    q.emplace(sr, sc);
    grid[sr][sc] = '.';
    int minRow = R, minCol = C, maxRow = -1, maxCol = -1;
    while (!q.empty()) {
        auto [r, c] = q.front();
        q.pop();
        minRow = min(minRow, r);
        minCol = min(minCol, c);
        maxRow = max(maxRow, r);
        maxCol = max(maxCol, c);
        for (int dr = -1; dr <= 1; dr++) {
            for (int dc = -1; dc <= 1; dc++) {
                if (abs(dr) + abs(dc) != 1) continue;
                int nr = r + dr, nc = c + dc;
                if (nr < 0 || nr >= R || nc < 0 || nc >= C) continue;
                if (grid[nr][nc] == '.') continue;
                grid[nr][nc] = '.';
                q.emplace(nr, nc);
            }
        }
    }
    return {minRow, minCol, maxRow, maxCol};
}

void solve() {
    string line;
    while (getline(cin, line)) {
        grid.emplace_back(line);
    }
    R = grid.size(), C = grid[0].size();
    int ans = 0;
    for (int r = 0; r < R; r++) {
        for (int c = 0; c < C; c++) {
            if (grid[r][c] == '.') continue;
            auto [minRow, minCol, maxRow, maxCol] = bfs(r, c);
            ans += min(maxRow - minRow + 1, maxCol - minCol + 1);
        }
    }
    cout << ans << "\n";
}
```

## Part 2

### Solution 1: grid, connected components, bfs, counting full rows and columns

For each component, count the rows and columns that it fills completely across its bounding box. Add `min(width, height, fullRows + fullCols)` for each component.

```cpp
vector<string> grid;
int R, C;

int bfs(int sr, int sc) {
    queue<pair<int, int>> q;
    q.emplace(sr, sc);
    grid[sr][sc] = '.';
    int minRow = R, maxRow = -1, minCol = C, maxCol = -1;
    map<int, int> rowCount, colCount;
    while (!q.empty()) {
        auto [r, c] = q.front();
        q.pop();
        minRow = min(minRow, r);
        maxRow = max(maxRow, r);
        minCol = min(minCol, c);
        maxCol = max(maxCol, c);
        rowCount[r]++;
        colCount[c]++;
        for (int dr = -1; dr <= 1; dr++) {
            for (int dc = -1; dc <= 1; dc++) {
                if (abs(dr) + abs(dc) != 1) continue;
                int nr = r + dr, nc = c + dc;
                if (nr < 0 || nr >= R || nc < 0 || nc >= C) continue;
                if (grid[nr][nc] == '.') continue;
                grid[nr][nc] = '.';
                q.emplace(nr, nc);
            }
        }
    }
    int width = maxCol - minCol + 1;
    int height = maxRow - minRow + 1;
    int a = count_if(rowCount.begin(), rowCount.end(), [&](const pair<int, int>& p) { return p.second == width; });
    int b = count_if(colCount.begin(), colCount.end(), [&](const pair<int, int>& p) { return p.second == height; });
    int ans = min({width, height, a + b});
    return ans;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        grid.emplace_back(line);
    }
    R = grid.size(), C = grid[0].size();
    int ans = 0;
    for (int r = 0; r < R; r++) {
        for (int c = 0; c < C; c++) {
            if (grid[r][c] == '.') continue;
            ans += bfs(r, c);
        }
    }
    cout << ans << "\n";
}
```

## Part 3

### Solution 1: bipartite matching, kuhn's algorithm, kőnig's theorem

Give every maximal horizontal run and every maximal vertical run of cells an id. Each filled cell becomes an edge between its horizontal run and its vertical run. The fewest lines that cover every cell is a minimum vertex cover, which by Kőnig's theorem equals the maximum matching. Kuhn's augmenting-path DFS finds the matching.

```cpp
vector<string> grid;
vector<vector<int>> H, V;
vector<int> match;
vector<bool> vis;
vector<vector<int>> adj;
int R, C;

bool dfs(int u) {
    if (vis[u]) return false;
    vis[u] = true;
    for (int v : adj[u]) {
        if (match[v] == -1 || dfs(match[v])) {
            match[v] = u;
            return true;
        }
    }
    return false;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        grid.emplace_back(line);
    }
    R = grid.size(), C = grid[0].size();
    H.assign(R, vector<int>(C, -1));
    V.assign(R, vector<int>(C, -1));
    int h = -1, v = -1;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (c == 0 || grid[r][c - 1] == '.') {
                h++;
            }
            H[r][c] = h;
        }
    }
    for (int c = 0; c < C; ++c) {
        for (int r = 0; r < R; ++r) {
            if (r == 0 || grid[r - 1][c] == '.') {
                v++;
            }
            V[r][c] = v;
        }
    }
    adj.assign(h + 1, vector<int>());
    match.assign(v + 1, -1);
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] == '.') continue;
            adj[H[r][c]].emplace_back(V[r][c]);
        }
    }
    for (int u = 0; u <= h; ++u) {
        vis.assign(h + 1, false);
        dfs(u);
    }
    int ans = accumulate(match.begin(), match.end(), 0, [](int sum, int x) { return sum + (x != -1); });
    cout << ans << "\n";
}
```

# Quest 13

## Part 1

### Solution 1: modular arithmetic, relative motion, lcm, simulation

Scale the three hands to a common circumference (the LCM of their position counts) so they all move at integer speeds. On each step, check every pair of hands: they meet if their relative displacement during that step covers the gap between them, in the direction of travel. A hand stops once its move count runs out.

```cpp
struct Hand {
    int velocity, position, remaining_moves;
    int active_velocity() const {
        return remaining_moves > 0 ? velocity : 0;
    }

    Hand() : velocity(0), position(0), remaining_moves(0) {}
    Hand(int v, int p, int m) : velocity(v), position(p), remaining_moves(m) {}
    void advance(int circumference) {
        if (remaining_moves == 0) return;
        position += velocity;
        if (position < 0) position += circumference;
        if (position >= circumference) position -= circumference;
        remaining_moves--;
    }
};

vector<int> parse_integers() {
    string line, data;
    cin >> line >> data;
    vector<int> res;
    stringstream ss(data);
    string item;
    while (getline(ss, item, ':')) {
        res.emplace_back(stoi(item));
    }
    return res;
}

vector<int> parse_directions() {
    string line, data;
    cin >> line >> data;
    vector<int> res;
    stringstream ss(data);
    string item;
    while (getline(ss, item, ':')) {
        if (item == "CW") {
            res.emplace_back(1);
        } else {
            res.emplace_back(-1);
        }
    }
    return res;
}

bool meets(int d, int v, int N) {
    if (d < 0) d += N;
    int dist = v >= 0 ? N - d : d;
    if (dist == 0) dist = N;
    return abs(v) >= dist;
}

void solve() {
    vector<int> position_counts = parse_integers();
    vector<int> directions = parse_directions();
    vector<int> initial_positions = parse_integers();
    vector<int> move_counts = parse_integers();
    int N = lcm(lcm(position_counts[0], position_counts[1]), position_counts[2]);
    vector<Hand> hands(3);
    for (int i = 0; i < 3; ++i) {
        int unit = N / position_counts[i];
        hands[i] = Hand(directions[i] * unit, initial_positions[i] * unit, move_counts[i]);
    }
    int ans = 0;
    while (any_of(hands.begin(), hands.end(), [](const Hand &h) { return h.remaining_moves > 0; })) {
        for (int j = 0; j < 3; ++j) {
            for (int k = j + 1; k < 3; ++k) {
                int d = hands[k].position - hands[j].position;
                int v = hands[k].active_velocity() - hands[j].active_velocity();
                if (meets(d, v, N)) {
                    ans++;
                }
            }
        }
        for (int j = 0; j < 3; ++j) {
            hands[j].advance(N);
        }
    }
    cout << ans << "\n";
}
```

## Part 2

### Solution 1: modular arithmetic, relative motion, simulation

Same step-by-step simulation. The input holds several clock setups, so `main` adds up `solve()` over all of them.

```cpp
struct Hand {
    int velocity, position, remaining_moves;
    int active_velocity() const {
        return remaining_moves > 0 ? velocity : 0;
    }

    Hand() : velocity(0), position(0), remaining_moves(0) {}
    Hand(int v, int p, int m) : velocity(v), position(p), remaining_moves(m) {}
    void advance(int circumference) {
        if (remaining_moves == 0) return;
        position += velocity;
        if (position < 0) position += circumference;
        if (position >= circumference) position -= circumference;
        remaining_moves--;
    }
};

vector<int> parse_integers() {
    string line, data;
    cin >> line >> data;
    vector<int> res;
    stringstream ss(data);
    string item;
    while (getline(ss, item, ':')) {
        res.emplace_back(stoi(item));
    }
    return res;
}

vector<int> parse_directions() {
    string line, data;
    cin >> line >> data;
    vector<int> res;
    stringstream ss(data);
    string item;
    while (getline(ss, item, ':')) {
        if (item == "CW") {
            res.emplace_back(1);
        } else {
            res.emplace_back(-1);
        }
    }
    return res;
}

bool meets(int d, int v, int N) {
    if (d < 0) d += N;
    int dist = v >= 0 ? N - d : d;
    if (dist == 0) dist = N;
    return abs(v) >= dist;
}

int solve() {
    vector<int> position_counts = parse_integers();
    vector<int> directions = parse_directions();
    vector<int> initial_positions = parse_integers();
    vector<int> move_counts = parse_integers();
    int N = lcm(lcm(position_counts[0], position_counts[1]), position_counts[2]);
    vector<Hand> hands(3);
    for (int i = 0; i < 3; ++i) {
        int unit = N / position_counts[i];
        hands[i] = Hand(directions[i] * unit, initial_positions[i] * unit, move_counts[i]);
    }
    int ans = 0;
    while (any_of(hands.begin(), hands.end(), [](const Hand &h) { return h.remaining_moves > 0; })) {
        for (int j = 0; j < 3; ++j) {
            for (int k = j + 1; k < 3; ++k) {
                int d = hands[k].position - hands[j].position;
                int v = hands[k].active_velocity() - hands[j].active_velocity();
                if (meets(d, v, N)) {
                    ans++;
                }
            }
        }
        for (int j = 0; j < 3; ++j) {
            hands[j].advance(N);
        }
    }
    return ans;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int ans = 0;
    while (cin >> ws && cin.peek() != EOF) {
        ans += solve();
    }
    cout << ans << "\n";
    return 0;
}
```

## Part 3

### Solution 1: modular arithmetic, closed-form counting

Move counts are too large to simulate. For each pair, split the motion into two phases: both hands moving, then only the hand with more moves left. In each phase the relative displacement is known, and the number of meetings is `1 + (traveled - firstGap) / N` when `traveled ≥ firstGap`, and 0 otherwise.

```cpp
struct Hand {
    int velocity, position;
    int64 remaining_moves;
    int active_velocity() const {
        return remaining_moves > 0 ? velocity : 0;
    }

    Hand() : velocity(0), position(0), remaining_moves(0) {}
    Hand(int v, int p, int64 m) : velocity(v), position(p), remaining_moves(m) {}
};

vector<int64> parse_integers() {
    string line, data;
    cin >> line >> data;
    vector<int64> res;
    stringstream ss(data);
    string item;
    while (getline(ss, item, ':')) {
        res.emplace_back(stoll(item));
    }
    return res;
}

vector<int> parse_directions() {
    string line, data;
    cin >> line >> data;
    vector<int> res;
    stringstream ss(data);
    string item;
    while (getline(ss, item, ':')) {
        if (item == "CW") {
            res.emplace_back(1);
        } else {
            res.emplace_back(-1);
        }
    }
    return res;
}

int64 count_meetings(int64 d, int64 displacement, int64 N) {
    d %= N;
    if (d < 0) d += N;

    int64 dist = displacement >= 0 ? N - d : d;
    if (dist == 0) dist = N;

    int64 traveled = abs(displacement);

    if (traveled < dist) return 0;

    return 1 + (traveled - dist) / N;
}

int64 count_pair_meetings(const Hand& a, const Hand& b, int64 N) {
    int64 d = b.position - a.position;
    int64 v = b.velocity - a.velocity;

    // Phase 1: Both hands moving
    int64 duration = min(a.remaining_moves, b.remaining_moves);
    int64 displacement = v * duration;

    int64 ans = count_meetings(d, displacement, N);

    // Update relative position
    d = (d + displacement) % N;

    // Phase 2: Only one hand moving
    if (a.remaining_moves > b.remaining_moves) {
        duration = a.remaining_moves - b.remaining_moves;
        displacement = -a.velocity * duration;
    } else {
        duration = b.remaining_moves - a.remaining_moves;
        displacement = b.velocity * duration;
    }

    ans += count_meetings(d, displacement, N);

    return ans;
}

int64 solve() {
    vector<int64> position_counts = parse_integers();
    vector<int> directions = parse_directions();
    vector<int64> initial_positions = parse_integers();
    vector<int64> move_counts = parse_integers();
    int N = lcm(lcm(position_counts[0], position_counts[1]), position_counts[2]);
    vector<Hand> hands(3);
    for (int i = 0; i < 3; ++i) {
        int unit = N / position_counts[i];
        hands[i] = Hand(directions[i] * unit, initial_positions[i] * unit, move_counts[i]);
    }
    int64 ans = 0;
    for (int j = 0; j < 3; ++j) {
        for (int k = j + 1; k < 3; ++k) {
            ans += count_pair_meetings(hands[j], hands[k], N);
        }
    }
    return ans;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int64 ans = 0;
    while (cin >> ws && cin.peek() != EOF) {
        ans += solve();
    }
    cout << ans << "\n";
    return 0;
}
```

# Quest 14

## Part 1

### Solution 1: grid, edge counting

Visit the cells in row-major order. Each cell adds its 4 sides, minus any side shared with a cell of the same letter or with a cell already visited. Every boundary segment is therefore counted exactly once.

```cpp
void solve() {
    vector<string> grid;
    string row;
    while (getline(cin, row)) {
        grid.emplace_back(row);
    }
    int R = grid.size(), C = grid[0].size();
    auto in_bounds = [&](int r, int c) {
        return r >= 0 && r < R && c >= 0 && c < C;
    };
    int ans = 0;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            ans += 4;
            if (in_bounds(r - 1, c) && (grid[r - 1][c] == '#' || grid[r - 1][c] == grid[r][c])) --ans;
            if (in_bounds(r + 1, c) && (grid[r + 1][c] == '#' || grid[r + 1][c] == grid[r][c])) --ans;
            if (in_bounds(r, c - 1) && (grid[r][c - 1] == '#' || grid[r][c - 1] == grid[r][c])) --ans;
            if (in_bounds(r, c + 1) && (grid[r][c + 1] == '#' || grid[r][c + 1] == grid[r][c])) --ans;
            grid[r][c] = '#';
        }
    }
    cout << ans << endl;
}
```

## Part 2

### Solution 1: graph, minimum spanning tree, kruskal, union-find

Make a node for every letter, plus one for the outside. The weight between two letters is the length of the border they share. Kruskal's algorithm, with union-find, gives the minimum spanning tree weight.

```cpp
const char EMPTY = '.';
const int ASCII_MAX = 256;
int adj[ASCII_MAX][ASCII_MAX];

struct Edge {
    int u, v, w;
    Edge(int u, int v, int w) : u(u), v(v), w(w) {}
    Edge() {};
};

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

// convert char to integer
int to_int(char c) {
    return static_cast<int>(c);
}

void solve() {
    vector<string> grid;
    string row;
    while (getline(cin, row)) {
        grid.emplace_back(row);
    }
    int R = grid.size(), C = grid[0].size();
    auto in_bounds = [&](int r, int c) {
        return r >= 0 && r < R && c >= 0 && c < C;
    };
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (abs(dr) + abs(dc) != 1) continue;
                    int nr = r + dr, nc = c + dc;
                    if (in_bounds(nr, nc)) {
                        adj[to_int(grid[r][c])][to_int(grid[nr][nc])]++;
                    } else {
                        adj[to_int(grid[r][c])][to_int(EMPTY)]++;
                        adj[to_int(EMPTY)][to_int(grid[r][c])]++;
                    }
                }
            }
        }
    }
    vector<Edge> edges;
    for (int i = 0; i < ASCII_MAX; ++i) {
        for (int j = i + 1; j < ASCII_MAX; ++j) {
            if (adj[i][j] > 0) {
                edges.emplace_back(i, j, adj[i][j]);
            }
        }
    }
    sort(edges.begin(), edges.end(), [](const Edge &a, const Edge &b) {
        return a.w < b.w;
    });
    int ans = 0;
    UnionFind uf(ASCII_MAX);
    for (const auto &edge : edges) {
        if (!uf.same(edge.u, edge.v)) {
            uf.unite(edge.u, edge.v);
            ans += edge.w;
        }
    }
    cout << ans << "\n";
}
```

## Part 3

### Solution 1: minimum spanning tree, kruskal, union-find, brute force

Try every pair of letters `(i, j)` as free hubs: first join `i` and `j` to all of their neighbors at no cost, then finish the spanning tree with Kruskal. Keep the smallest total.

```cpp
const int INF = numeric_limits<int>::max();
const int ASCII_MAX = 128;
int adj[ASCII_MAX + 1][ASCII_MAX + 1];
vector<int> connected[ASCII_MAX + 1];

struct Edge {
    int u, v, w;
    Edge(int u, int v, int w) : u(u), v(v), w(w) {}
    Edge() {};
};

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

// convert char to integer
int to_int(char c) {
    return static_cast<int>(c);
}

void solve() {
    vector<string> grid;
    string row;
    while (getline(cin, row)) {
        grid.emplace_back(row);
    }
    int R = grid.size(), C = grid[0].size();
    auto in_bounds = [&](int r, int c) {
        return r >= 0 && r < R && c >= 0 && c < C;
    };
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (abs(dr) + abs(dc) != 1) continue;
                    int nr = r + dr, nc = c + dc;
                    if (in_bounds(nr, nc)) {
                        adj[to_int(grid[r][c])][to_int(grid[nr][nc])]++;
                    } else {
                        adj[to_int(grid[r][c])][ASCII_MAX]++;
                        adj[ASCII_MAX][to_int(grid[r][c])]++;
                    }
                }
            }
        }
    }
    vector<Edge> edges;
    for (int i = 0; i <= ASCII_MAX; ++i) {
        for (int j = i + 1; j <= ASCII_MAX; ++j) {
            if (adj[i][j] > 0) {
                edges.emplace_back(i, j, adj[i][j]);
                connected[i].emplace_back(j);
                connected[j].emplace_back(i);
            }
        }
    }
    sort(edges.begin(), edges.end(), [](const Edge &a, const Edge &b) {
        return a.w < b.w;
    });
    int ans = INF;
    for (int i = 0; i < ASCII_MAX; ++i) {
        for (int j = i + 1; j < ASCII_MAX; ++j) {
            UnionFind dsu(ASCII_MAX + 1);
            int cand = 0;
            for (int k : connected[i]) {
                dsu.unite(i, k);
            }
            for (int k : connected[j]) {
                dsu.unite(j, k);
            }
            for (const auto &edge : edges) {
                if (!dsu.same(edge.u, edge.v)) {
                    dsu.unite(edge.u, edge.v);
                    cand += edge.w;
                }
            }
            ans = min(ans, cand);
        }
    }
    cout << ans << "\n";
}
```

# Quest 15

## Part 1

### Solution 1: bfs, state space search, bitmask

BFS over states `(collected mask, previous cell, current cell)`. Moving straight back to the previous cell is not allowed. Collecting a deposit `@` sets its bit. The answer is the first step count that reaches `E` with every bit set.

```cpp
vector<string> grid;
int R, C;

struct State {
    int mask, prev_r, prev_c, curr_r, curr_c;
    bool operator<(const State &other) const {
        auto cur = tie(mask, prev_r, prev_c, curr_r, curr_c);
        auto oth = tie(other.mask, other.prev_r, other.prev_c, other.curr_r, other.curr_c);
        return cur < oth;
    }
    State(int s, int pr, int pc, int cr, int cc) : mask(s), prev_r(pr), prev_c(pc), curr_r(cr), curr_c(cc) {}
};

bool in_bounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        grid.emplace_back(line);
    }
    R = grid.size();
    C = grid[0].size();
    queue<State> q;
    int total = 0;
    vector<vector<int>> ids(R, vector<int>(C, -1));
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] == 'S') {
                q.emplace(0, -1, -1, r, c);
            } else if (grid[r][c] == '@') {
                ids[r][c] = total++;
            }
        }
    }
    set<State> memo;
    int steps = 0;
    int target = (1 << total) - 1;
    while (!q.empty()) {
        int sz = q.size();
        while (sz--) {
            State s = q.front();
            q.pop();
            if (s.mask == target && grid[s.curr_r][s.curr_c] == 'E') {
                cout << steps << endl;
                return;
            }
            if (memo.find(s) != memo.end()) continue;
            memo.emplace(s);
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (abs(dr) + abs(dc) != 1) continue;
                    int nr = s.curr_r + dr;
                    int nc = s.curr_c + dc;
                    if (nr == s.prev_r && nc == s.prev_c) continue;
                    if (!in_bounds(nr, nc) || grid[nr][nc] == '#') continue;
                    int new_mask = s.mask | (grid[nr][nc] == '@' ? (1 << ids[nr][nc]) : 0);
                    q.emplace(new_mask, s.curr_r, s.curr_c, nr, nc);
                }
            }
        }
        steps++;
    }
}
```

## Part 2

### Solution 1: bfs, state space search

Same no-backtracking BFS, but the state stores how many deposits have been passed (repeats count), and the target is exactly 2026 on arrival at `E`.

```cpp
vector<string> grid;
int R, C;

struct State {
    int sulphur_count, prev_r, prev_c, curr_r, curr_c;
    bool operator<(const State &other) const {
        auto cur = tie(sulphur_count, prev_r, prev_c, curr_r, curr_c);
        auto oth = tie(other.sulphur_count, other.prev_r, other.prev_c, other.curr_r, other.curr_c);
        return cur < oth;
    }
    State(int s, int pr, int pc, int cr, int cc) : sulphur_count(s), prev_r(pr), prev_c(pc), curr_r(cr), curr_c(cc) {}
};

bool in_bounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        grid.emplace_back(line);
    }
    R = grid.size();
    C = grid[0].size();
    queue<State> q;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] == 'S') {
                q.emplace(0, -1, -1, r, c);
            }
        }
    }
    set<State> memo;
    int steps = 0;
    int target = 2026;
    while (!q.empty()) {
        int sz = q.size();
        while (sz--) {
            State s = q.front();
            q.pop();
            if (s.sulphur_count == target && grid[s.curr_r][s.curr_c] == 'E') {
                cout << steps << endl;
                return;
            }
            if (memo.find(s) != memo.end()) continue;
            memo.emplace(s);
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (abs(dr) + abs(dc) != 1) continue;
                    int nr = s.curr_r + dr;
                    int nc = s.curr_c + dc;
                    if (nr == s.prev_r && nc == s.prev_c) continue;
                    if (!in_bounds(nr, nc) || grid[nr][nc] == '#') continue;
                    int new_sulphur_count = s.sulphur_count + (grid[nr][nc] == '@' ? 1 : 0);
                    q.emplace(new_sulphur_count, s.curr_r, s.curr_c, nr, nc);
                }
            }
        }
        steps++;
    }
}
```

## Part 3

### Solution 1: bfs, min-plus matrix exponentiation, tropical semiring

The target is K = 202620262026 deposits, far too many for BFS. A state is `(cell, arrival direction)`, plus a direction-free start. From each deposit state, a BFS finds the shortest hop to every other deposit state without passing a deposit on the way. These hops form a min-plus transition matrix `T`. The answer is `Start * T^(K-1) * Finish`, computed by fast exponentiation in the (min, +) semiring. The matrix product skips infinite entries, is written to vectorize, and splits rows across threads.

```cpp
#pragma GCC optimize("O3")
#pragma GCC target("avx2,tune=znver3")

const int64 K = 202620262026;
// Not the largest int64: INF + INF must still fit, so MinPlus::mul can add
// without checking for INF first.
const int64 INF = 1000000000000000000LL;
vector<string> grid;
vector<int> id, deposits;
int R, C, N;

int encode(int r, int c, int d) {
    return (r * C + c) * 5 + d;
}

bool in_bounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

int dr[] = {-1, 0, 1, 0};
int dc[] = {0, 1, 0, -1};

struct MinPlus {
    using T = int64;
    static constexpr T INF = ::INF;

    static T zero() { return INF; }
    static T one() { return 0; }
    static T add(T x, T y) { return min(x, y); }
    // Branch-free so the product loop vectorizes. Entries never exceed INF
    // (every result starts at INF and only goes down through min), so x + y
    // is at most 2 * INF and cannot overflow; any sum >= INF loses to the
    // INF the result started with.
    static T mul(T x, T y) { return x + y; }
};

template <typename S>
struct Matrix {
    using T = typename S::T;
    int rows, cols;
    vector<vector<T>> a;

    Matrix() : rows(0), cols(0) {}

    Matrix(int rows, int cols)
        : rows(rows), cols(cols), a(rows, vector<T>(cols, S::zero())) {}

    vector<T>& operator[](int i) {
        return a[i];
    }

    const vector<T>& operator[](int i) const {
        return a[i];
    }

    static Matrix identity(int n) {
        Matrix I(n, n);

        for (int i = 0; i < n; i++) {
            I[i][i] = S::one();
        }

        return I;
    }

    // Computes rows of result = (*this) * other. Each thread takes the next
    // unclaimed row from next_row until none are left, so threads that get
    // cheap (sparse) rows simply take more of them.
    void multiply_rows(const Matrix& other, Matrix& result, atomic<int>& next_row) const {
        for (int i = next_row++; i < rows; i = next_row++) {
            T* __restrict out = result[i].data();

            for (int k = 0; k < cols; k++) {
                T aik = a[i][k];
                if (aik == S::zero()) continue;

                // no branches and no aliasing, so this loop is vectorized
                const T* __restrict row = other[k].data();
                for (int j = 0; j < other.cols; j++) {
                    out[j] = S::add(out[j], S::mul(aik, row[j]));
                }
            }
        }
    }

    // Rows of the result are independent, so they are split across threads.
    // Small products (such as a 1 x N row times a matrix) run on one thread,
    // where starting threads would cost more than it saves.
    Matrix operator*(const Matrix& other) const {
        assert(cols == other.rows);

        Matrix result(rows, other.cols);

        atomic<int> next_row(0);
        int64 work = (int64)rows * cols * other.cols;
        int threads = 1;
        if (work >= (1 << 22)) {
            threads = min<int64>(rows, max(1u, thread::hardware_concurrency()));
        }

        vector<thread> pool;
        for (int t = 1; t < threads; t++) {
            pool.emplace_back(&Matrix::multiply_rows, this, cref(other), ref(result), ref(next_row));
        }
        multiply_rows(other, result, next_row);
        for (thread& worker : pool) {
            worker.join();
        }

        return result;
    }

    Matrix pow(int64 exponent) const {
        assert(rows == cols);

        Matrix base = *this;
        Matrix result = Matrix::identity(rows);

        while (exponent > 0) {
            if (exponent & 1) {
                result = result * base;
            }

            exponent >>= 1;

            // skip the last squaring: it is unused and can overflow
            if (exponent > 0) {
                base = base * base;
            }
        }

        return result;
    }
};

vector<int64> bfs(int src) {
    vector<int64> dist(R * C * 5, INF);
    queue<int> q;
    dist[src] = 0;
    q.emplace(src);
    int64 loop = INF;  // fewest steps to walk back into src
    while (!q.empty()) {
        int u = q.front();
        q.pop();
        if (u != src && id[u] != -1) continue;  // reached a deposit: the hop ends here
        int d = u % 5;
        int r = u / 5 / C;
        int c = (u / 5) % C;
        for (int nd = 0; nd < 4; ++nd) {
            if (d < 4 && nd == (d + 2) % 4) continue;  // no stepping straight back
            int nr = r + dr[nd];
            int nc = c + dc[nd];
            if (!in_bounds(nr, nc) || grid[nr][nc] == '#') continue;
            int v = encode(nr, nc, nd);
            if (v == src) {
                loop = min(loop, dist[u] + 1);
                continue;
            }
            if (dist[v] != INF) continue;
            dist[v] = dist[u] + 1;
            q.emplace(v);
        }
    }
    dist[src] = loop;
    return dist;
}

void solve() {
    string line;
    while (getline(cin, line)) {
        grid.emplace_back(line);
    }
    R = grid.size();
    C = grid[0].size();
    int start = -1, er = -1, ec = -1;
    id.assign(R * C * 5, -1);
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] == 'S') {
                start = encode(r, c, 4);
            }
            if (grid[r][c] == 'E') {
                er = r;
                ec = c;
            }
            if (grid[r][c] != '@') continue;
            for (int d = 0; d < 4; ++d) {
                int pr = r - dr[d];
                int pc = c - dc[d];
                if (!in_bounds(pr, pc) || grid[pr][pc] == '#') continue;
                int u = encode(r, c, d);
                id[u] = deposits.size();
                deposits.emplace_back(u);
            }
        }
    }
    N = deposits.size();
    // Start[0][i]: fewest steps from S to deposit i, the first deposit picked up.
    Matrix<MinPlus> Start(1, N);
    vector<int64> from_start = bfs(start);
    for (int i = 0; i < N; ++i) {
        Start[0][i] = from_start[deposits[i]];
    }
    // T[i][j]: fewest steps from deposit i to deposit j, passing no other deposit.
    // Finish[i][0]: fewest steps from deposit i to E, passing no other deposit.
    Matrix<MinPlus> T(N, N), Finish(N, 1);
    for (int i = 0; i < N; ++i) {
        vector<int64> dist = bfs(deposits[i]);
        for (int j = 0; j < N; ++j) {
            T[i][j] = dist[deposits[j]];
        }
        for (int d = 0; d < 5; ++d) {
            Finish[i][0] = min(Finish[i][0], dist[encode(er, ec, d)]);
        }
    }
    // first deposit from S, K - 1 more hops between deposits, then on to E
    Matrix<MinPlus> best = Start * T.pow(K - 1) * Finish;
    cout << best[0][0] << endl;
}
```

# Quest 16

## Part 1

### Solution 1: simulation, run-length encoding, reversal

Compress the colors into runs. Repeatedly find the first run whose color appears more than once, and the last run of that color, then reverse the runs between them and compress again. Count the reversals until every color forms a single run.

```cpp
const char RED = 'R', GREEN = 'G', BLUE = 'B';
string s;

void solve() {
    cin >> s;
    vector<char> groups, new_groups;
    map<char, int> freq;
    for (char c : s) {
        if (!groups.empty() && groups.back() == c) {
            // do nothing
        } else {
            groups.emplace_back(c);
            freq[c]++;
        }
    }
    int ans = 0;
    while (freq[RED] > 1 || freq[GREEN] > 1 || freq[BLUE] > 1) {
        ans++;
        int start = 0;
        int N = groups.size();
        for (int i = 0; i < N; ++i) {
            char c = groups[i];
            if (freq[c] > 1) {
                break;
            }
            start++;
        }
        int end = N - 1;
        for (int i = N - 1; i >= 0; --i) {
            char c_start = groups[start];
            char c = groups[i];
            if (c_start == c) {
                break;
            }
            end--;
        }
        reverse(groups.begin() + start + 1, groups.begin() + end + 1);
        new_groups.clear();
        freq.clear();
        for (int i = 0; i < N; ++i) {
            char c = groups[i];
            if (!new_groups.empty() && new_groups.back() == c) {
                // do nothing
            } else {
                new_groups.emplace_back(c);
                freq[c]++;
            }
        }
        swap(groups, new_groups);
    }
    cout << ans << endl;
}
```

## Part 2

### Solution 1: simulation, run-length encoding, reversal

The notes are repeated 10 times and there are four colors. Runs keep their lengths, and each reversal costs the number of characters it moves.

```cpp
const char RED = 'R', GREEN = 'G', BLUE = 'B', YELLOW = 'Y';
string s;

void solve() {
    cin >> s;
    string new_s;
    for (int i = 0; i < 10; ++i) {
        new_s += s;
    }
    vector<pair<char, int>> groups, new_groups;
    map<char, int> freq;
    for (char c : new_s) {
        if (!groups.empty() && groups.back().first == c) {
            groups.back().second++;
        } else {
            groups.emplace_back(c, 1);
            freq[c]++;
        }
    }
    int ans = 0;
    while (freq[RED] > 1 || freq[GREEN] > 1 || freq[BLUE] > 1 || freq[YELLOW] > 1) {
        int start = 0;
        int N = groups.size();
        for (int i = 0; i < N; ++i) {
            char c = groups[i].first;
            if (freq[c] > 1) {
                break;
            }
            start++;
        }
        int end = N - 1;
        for (int i = N - 1; i >= 0; --i) {
            char c_start = groups[start].first;
            char c = groups[i].first;
            if (c_start == c) {
                break;
            }
            end--;
        }
        for (int i = start + 1; i <= end; ++i) {
            ans += groups[i].second;
        }
        reverse(groups.begin() + start + 1, groups.begin() + end + 1);
        new_groups.clear();
        freq.clear();
        for (int i = 0; i < N; ++i) {
            char c = groups[i].first;
            if (!new_groups.empty() && new_groups.back().first == c) {
                new_groups.back().second += groups[i].second;
            } else {
                new_groups.emplace_back(c, groups[i].second);
                freq[c]++;
            }
        }
        swap(groups, new_groups);
    }
    cout << ans << endl;
}
```

## Part 3

### Solution 1: simulation, two pointers

The notes are repeated 100 times, so whole runs of reversals for one color are handled in a single pass. Two pointers `l` and `r` mark the unsorted middle. Each reversal adds `r - l`. Instead of reversing the string again and again, the pass trims blocks of the target color from alternating ends and writes the other characters straight to their final places from the back. The target color then fills the gap as one block.

```cpp
const char RED = 'R', GREEN = 'G', BLUE = 'B', YELLOW = 'Y';
string notes;

void solve() {
    cin >> notes;
    string s;
    s.reserve(100 * notes.size());
    for (int i = 0; i < 100; ++i) {
        s += notes;
    }
    int N = s.size();
    int64 ans = 0;
    while (true) {
        vector<int> freq(256, 0);
        for (int i = 0; i < N; ++i) {
            if (i == 0 || s[i] != s[i - 1]) {
                freq[s[i]]++;
            }
        }
        int l = 0;
        while (l < N && freq[s[l]] == 1) {
            l++;
        }
        int start = l;
        if (l == N) break;
        char ch = s[l];
        while (l < N && s[l] == ch) {
            l++;
        }
        int r = N;
        while (r > l && s[r - 1] != ch) {
            r--;
        }
        string next_str = s;
        int ptr = r;
        bool reversed = false;
        while (l < r) {
            ans += r - l;
            if (!reversed) {
                while (r > l && s[r - 1] == ch) {
                    r--;
                }
                while (l < r && s[l] != ch) {
                    next_str[--ptr] = s[l++];
                }
            } else {
                while (l < r && s[l] == ch) {
                    l++;
                }
                while (r > l && s[r - 1] != ch) {
                    next_str[--ptr] = s[--r];
                }
            }
            reversed = !reversed;
        }
        fill(next_str.begin() + start, next_str.begin() + ptr, ch);
        s = next_str;
    }
    cout << ans << endl;
}
```

# Quest 17

## Part 1

### Solution 1: grid, bfs, shortest path

BFS over `#` cells from the top-left corner to the bottom-right corner, and print the number of steps.

```cpp
vector<string> grid;
int R, C;

int dr[] = {-1, 1, 0, 0};
int dc[] = {0, 0, -1, 1};

bool in_bounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

void solve() {
    string row;
    while (getline(cin, row)) {
        grid.emplace_back(row);
    }
    R = grid.size(), C = grid[0].size();
    queue<pair<int, int>> q;
    q.emplace(0, 0);
    vector<vector<bool>> vis(R, vector<bool>(C, false));
    vis[0][0] = true;
    int ans = 0;
    while (!q.empty()) {
        int sz = q.size();
        while (sz--) {
            auto [r, c] = q.front();
            q.pop();
            if (r == R - 1 && c == C - 1) {
                cout << ans << endl;
                return;
            }
            for (int i = 0; i < 4; i++) {
                int nr = r + dr[i], nc = c + dc[i];
                if (!in_bounds(nr, nc) || vis[nr][nc] || grid[nr][nc] == '.') continue;
                vis[nr][nc] = true;
                q.emplace(nr, nc);
            }
        }
        ans++;
    }
    cout << -1 << endl;
}
```

## Part 2

### Solution 1: grid, perimeter counting

Count every side of a `#` cell that faces `.` or the edge of the grid.

```cpp
vector<string> grid;
int R, C;

int dr[] = {-1, 1, 0, 0};
int dc[] = {0, 0, -1, 1};

bool in_bounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

void solve() {
    string row;
    while (getline(cin, row)) {
        grid.emplace_back(row);
    }
    R = grid.size(), C = grid[0].size();
    int ans = 0;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] != '#') continue;
            for (int d = 0; d < 4; ++d) {
                int nr = r + dr[d], nc = c + dc[d];
                if (!in_bounds(nr, nc) || grid[nr][nc] == '.') {
                    ans++;
                }
            }
        }
    }
    cout << ans << endl;
}
```

## Part 3

### Solution 1: grid, flood fill, perimeter

Pad the grid with `.` and compute the total wall perimeter `P`. Then remove the top and right padding and flood fill the empty region from the corner with 8-directional moves, counting the wall sides it touches (`d`). The wall splits the perimeter into two sides, and the answer is `min(d, P - d)`.

```cpp
vector<string> grid;
int R, C;

int dr[] = {-1, 1, 0, 0, -1, -1, 1, 1};
int dc[] = {0, 0, -1, 1, -1, 1, -1, 1};

bool in_bounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

int bfs(int sr, int sc) {
    queue<pair<int, int>> q;
    vector<vector<bool>> vis(R, vector<bool>(C, false));
    q.emplace(sr, sc);
    vis[sr][sc] = true;
    int ans = 0;
    while (!q.empty()) {
        auto [r, c] = q.front();
        q.pop();
        if (grid[r][c] == '#') ans++;
        for (int d = 0; d < 4; ++d) {
            int nr = r + dr[d], nc = c + dc[d];
            if (in_bounds(nr, nc) && grid[nr][nc] == '#') {
                ans++;
            }
        }
        for (int d = 0; d < 8; ++d) {
            int nr = r + dr[d], nc = c + dc[d];
            if (!in_bounds(nr, nc) || grid[nr][nc] == '#') continue;
            if (!vis[nr][nc]) {
                vis[nr][nc] = true;
                q.emplace(nr, nc);
            }
        }
    }
    return ans;
}

void solve() {
    string row;
    while (getline(cin, row)) {
        grid.emplace_back(row);
    }
    R = grid.size(), C = grid[0].size();
    for (auto& row : grid) {
        row = "." + row + ".";
    }
    grid.insert(grid.begin(), string(C + 2, '.'));
    grid.emplace_back(string(C + 2, '.'));
    R += 2;
    C += 2;
    int P = 0;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (grid[r][c] != '#') continue;
            for (int d = 0; d < 4; ++d) {
                int nr = r + dr[d], nc = c + dc[d];
                if (!in_bounds(nr, nc)) continue;
                if (grid[nr][nc] == '.') {
                    P++;
                }
            }
        }
    }
    for (auto &row : grid) {
        row.pop_back();
    }
    grid.erase(grid.begin());
    R--, C--;
    int d = bfs(0, 0);
    int ans = min(d, P - d);
    cout << ans << endl;
}
```

# Quest 18

## Part 1

### Solution 1: monotonic stack, trapping rain water

Columns at `(x, y)` arrive in increasing `x`. Each one adds its own height `y`. A monotonic stack of earlier columns then fills the gaps: each column that is popped, and the first taller one left, contributes a horizontal band of `height * width` up to the new column's height.

```cpp
void solve() {
    string line;
    int64 ans = 0;
    stack<pair<int, int>> stk;
    while (getline(cin, line)) {
        int x, y;
        sscanf(line.c_str(), "x=%d y=%d", &x, &y);
        ans += y;
        int bot = 0;
        while (!stk.empty() && stk.top().second <= y) {
            int h = stk.top().second - bot;
            int w = x - stk.top().first - 1;
            bot = stk.top().second;
            ans += 1LL * h * w;
            stk.pop();
        }
        if (!stk.empty()) {
            int h = y - bot;
            int w = x - stk.top().first - 1;
            ans += 1LL * h * w;
        }
        stk.emplace(x, y);
    }
    cout << ans << endl;
}
```

## Part 2

### Solution 1: monotonic stack, trapping rain water

Same stack algorithm with wide columns: each adds `y * width`, and the stack stores each column's right edge.

```cpp
void solve() {
    string line;
    int64 ans = 0;
    stack<pair<int, int>> stk;
    while (getline(cin, line)) {
        int x, y, width;
        sscanf(line.c_str(), "x=%d y=%d width=%d", &x, &y, &width);
        ans += 1LL * y * width;
        int bot = 0;
        while (!stk.empty() && stk.top().second <= y) {
            int h = stk.top().second - bot;
            int w = x - stk.top().first;
            bot = stk.top().second;
            ans += 1LL * h * w;
            stk.pop();
        }
        if (!stk.empty()) {
            int h = y - bot;
            int w = x - stk.top().first;
            ans += 1LL * h * w;
        }
        stk.emplace(x + width, y);
    }
    cout << ans << endl;
}
```

## Part 3

### Solution 1: monotonic stack, trapping rain water

The same code as part 2 solves part 3.

```cpp
void solve() {
    string line;
    int64 ans = 0;
    stack<pair<int, int>> stk;
    while (getline(cin, line)) {
        int x, y, width;
        sscanf(line.c_str(), "x=%d y=%d width=%d", &x, &y, &width);
        ans += 1LL * y * width;
        int bot = 0;
        while (!stk.empty() && stk.top().second <= y) {
            int h = stk.top().second - bot;
            int w = x - stk.top().first;
            bot = stk.top().second;
            ans += 1LL * h * w;
            stk.pop();
        }
        if (!stk.empty()) {
            int h = y - bot;
            int w = x - stk.top().first;
            ans += 1LL * h * w;
        }
        stk.emplace(x + width, y);
    }
    cout << ans << endl;
}
```

# Quest 19

## Part 1

### Solution 1: bitmasks, color mixing, counting

Encode the colors as bitmasks (C = 001, M = 010, Y = 100, so B, G, R and K are their unions). Overlay the two grids by OR-ing each pair of cells, count each resulting color, and multiply the three largest counts.

```cpp
vector<string> G1, G2;
int freq[8];

enum Color {
    C = 0b001,
    M = 0b010,
    Y = 0b100,
    B = 0b011,
    G = 0b101,
    R = 0b110,
    K = 0b111
};

Color encode(char ch) {
    switch (ch) {
        case 'C': return Color::C;
        case 'M': return Color::M;
        case 'Y': return Color::Y;
        case 'B': return Color::B;
        case 'G': return Color::G;
        case 'R': return Color::R;
        case 'K': return Color::K;
        default: throw invalid_argument("Invalid color");
    }
}

void solve() {
    string line;
    while (getline(cin, line)) {
        if  (line.empty()) break;
        G1.emplace_back(line);
    }
    while (getline(cin, line)) {
        G2.emplace_back(line);
    }
    int R = G1.size(), C = G1[0].size();
    memset(freq, 0, sizeof(freq));
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            int col = encode(G1[r][c]) | encode(G2[r][c]);
            freq[col]++;
        }
    }
    sort(freq, freq + 8);
    int ans = 1;
    for (int i = 7; i >= 5; --i) {
        ans *= freq[i];
    }
    cout << ans << endl;
}
```

## Part 2

### Solution 1: bitmasks, permutations, brute force

The second grid holds the digits 1–4, which map to some permutation of C, M, Y and K. Try all 24 permutations and keep the largest product of the top three counts.

```cpp
vector<string> G1, G2;
int freq[8];

enum Color {
    C = 0b001,
    M = 0b010,
    Y = 0b100,
    B = 0b011,
    G = 0b101,
    R = 0b110,
    K = 0b111
};

Color encode(char ch) {
    switch (ch) {
        case 'C': return Color::C;
        case 'M': return Color::M;
        case 'Y': return Color::Y;
        case 'B': return Color::B;
        case 'G': return Color::G;
        case 'R': return Color::R;
        case 'K': return Color::K;
        default: throw invalid_argument("Invalid color");
    }
}

void solve() {
    string line;
    while (getline(cin, line)) {
        if  (line.empty()) break;
        G1.emplace_back(line);
    }
    while (getline(cin, line)) {
        G2.emplace_back(line);
    }
    int R = G1.size(), C = G1[0].size();
    array<Color, 4> colors = {Color::C, Color::M, Color::Y, Color::K};
    int64 ans = 0;
    do {
        memset(freq, 0, sizeof(freq));
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                int idx = G2[r][c] - '1';
                int col = encode(G1[r][c]) | colors[idx];
                freq[col]++;
            }
        }
        sort(freq, freq + 8);
        ans = max(ans, 1LL * freq[7] * freq[6] * freq[5]);
    } while (next_permutation(colors.begin(), colors.end()));
    cout << ans << endl;
}
```

## Part 3

### Solution 1: greedy, math, balancing

Count C, M, Y and K. One candidate splits all C, M and Y cells as evenly as possible into three groups. The others pick two colors, top up the smaller one with the third color, divide the rest evenly, and multiply by the K count. Answer with the largest candidate.

```cpp
vector<string> G1;
int freq[4];

enum Color {
    C = 0,
    M = 1,
    Y = 2,
    K = 3
};

Color encode(char ch) {
    switch (ch) {
        case 'C': return Color::C;
        case 'M': return Color::M;
        case 'Y': return Color::Y;
        case 'K': return Color::K;
        default: throw invalid_argument("Invalid color");
    }
}

int64 calc(int i, int j) {
    int k = 3 - i - j;
    int64 fi = freq[i], fj = freq[j];
    if (fi > fj) {
        swap(fi, fj);
    }
    int64 rem = freq[k];
    int64 delta = fj - fi;
    int64 take = min(delta, rem);
    fi += take;
    rem -= take;
    int64 leftover = rem / 2;
    fi += leftover + (rem % 2);
    fj += leftover;
    return fi * fj * freq[3];
}

void solve() {
    string line;
    while (getline(cin, line)) {
        if  (line.empty()) break;
        G1.emplace_back(line);
    }
    int R = G1.size(), C = G1[0].size();
    int64 ans = 0;
    memset(freq, 0, sizeof(freq));
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            int col = encode(G1[r][c]);
            freq[col]++;
        }
    }
    int64 total = freq[0] + freq[1] + freq[2];
    int64 parts = total / 3;
    int rem = total % 3;
    if (rem == 0) {
        ans = max(ans, 1LL * parts * parts * parts);
    } else if (rem == 1) {
        ans = max(ans, 1LL * (parts + 1) * parts * parts);
    } else if (rem == 2) {
        ans = max(ans, 1LL * (parts + 1) * (parts + 1) * parts);
    }
    ans = max({ans, calc(0, 1), calc(0, 2), calc(1, 2)});
    cout << ans << endl;
}
```

# Quest 20

## Part 1

### Solution 1: parsing, expression evaluation, seven-segment display

Evaluate both sides of each equation with `+` and `-`. For every true equation, add the seven-segment counts of its characters.

```cpp
int decode(char symbol) {
    switch(symbol) {
        case '0': return 6;
        case '1': return 2;
        case '2': return 5;
        case '3': return 5;
        case '4': return 4;
        case '5': return 5;
        case '6': return 6;
        case '7': return 3;
        case '8': return 7;
        case '9': return 6;
        case '-': return 1;
        case '+': return 2;
        case '=': return 2;
        default: return 0;
    }
}

int eval(const string& s) {
    int res = 0, num = 0;
    int sign = 1;

    for (char ch : s) {
        if (isdigit(ch)) {
            num = num * 10 + (ch - '0');
        } else if (ch == '+' || ch == '-') {
            res += sign * num;
            num = 0;
            sign = (ch == '+') ? 1 : -1;
        }
    }

    return res + sign * num;
}

bool valid(const string& s) {
    int pos = s.find('=');
    return eval(s.substr(0, pos)) == eval(s.substr(pos + 1));
}

void solve() {
    string equation;
    int ans = 0;
    while (getline(cin, equation)) {
        if (!valid(equation)) continue;
        int cand = accumulate(equation.begin(), equation.end(), 0, [](int sum, char c) {
            return sum + decode(c);
        });
        ans += cand;
    }
    cout << ans << endl;
}
```

## Part 2

### Solution 1: expression evaluation, base 11

The same check in base 11, where `A` is 10. The total is printed in base 11.

```cpp
int decode(char symbol) {
    switch(symbol) {
        case '0': return 6;
        case '1': return 2;
        case '2': return 5;
        case '3': return 5;
        case '4': return 4;
        case '5': return 5;
        case '6': return 6;
        case '7': return 3;
        case '8': return 7;
        case '9': return 6;
        case '-': return 1;
        case '+': return 2;
        case '=': return 2;
        case 'A': return 6;
        default: return 0;
    }
}

int eval(const string& s, int base = 10) {
    int res = 0, num = 0;
    int sign = 1;

    for (char ch : s) {
        if (isdigit(ch) || (base == 11 && ch == 'A')) {
            num = num * base + (ch == 'A' ? 10 : (ch - '0'));
        } else if (ch == '+' || ch == '-') {
            res += sign * num;
            num = 0;
            sign = (ch == '+') ? 1 : -1;
        }
    }

    return res + sign * num;
}

bool valid(const string& s) {
    int pos = s.find('=');
    return eval(s.substr(0, pos), 11) == eval(s.substr(pos + 1), 11);
}

string to_base(int64_t n, int base = 11) {
    const string digits = "0123456789A";
    string res;

    do {
        res += digits[n % base];
        n /= base;
    } while (n > 0);

    reverse(res.begin(), res.end());
    return res;
}

void solve() {
    string equation;
    int ans = 0;
    while (getline(cin, equation)) {
        if (!valid(equation)) continue;
        int cand = accumulate(equation.begin(), equation.end(), 0, [](int sum, char c) {
            return sum + decode(c);
        });
        ans += cand;
    }

    cout << to_base(ans) << endl;
}
```

## Part 3

### Solution 1: brute force, seven-segment display, base 11

An equation counts if it is true after moving at most one segment. Lookup tables list the characters reachable by moving a segment within a character, removing one, and adding one. Try every single move inside a character and every remove-and-add between two characters, and check whether any result is true. As in part 2, add the segment counts and print the total in base 11.

```cpp
unordered_map<char, string> remove_segment = {
    {'6', "5"},
    {'7', "1"},
    {'8', "069A"},
    {'9', "35"},
    {'+', "-"}
};

unordered_map<char, string> add_segment = {
    {'0', "8"},
    {'1', "7"},
    {'3', "9"},
    {'5', "69"},
    {'6', "8"},
    {'9', "8"},
    {'A', "8"},
    {'-', "+"}
};

unordered_map<char, string> move_segment = {
    {'0', "69A"},
    {'2', "3"},
    {'3', "25"},
    {'5', "3"},
    {'6', "09A"},
    {'9', "06A"},
    {'A', "069"}
};

int decode(char symbol) {
    switch(symbol) {
        case '0': return 6;
        case '1': return 2;
        case '2': return 5;
        case '3': return 5;
        case '4': return 4;
        case '5': return 5;
        case '6': return 6;
        case '7': return 3;
        case '8': return 7;
        case '9': return 6;
        case '-': return 1;
        case '+': return 2;
        case '=': return 2;
        case 'A': return 6;
        default: return 0;
    }
}

int eval(const string& s, int base = 10) {
    int res = 0, num = 0;
    int sign = 1;

    for (char ch : s) {
        if (isdigit(ch) || (base == 11 && ch == 'A')) {
            num = num * base + (ch == 'A' ? 10 : (ch - '0'));
        } else if (ch == '+' || ch == '-') {
            res += sign * num;
            num = 0;
            sign = (ch == '+') ? 1 : -1;
        }
    }

    return res + sign * num;
}

vector<string> transform_equation(const string &equation) {
    vector<string> ans;
    ans.emplace_back(equation);
    int N = equation.size();
    // move a segment on a digit
    for (int i = 0; i < N; ++i) {
        for (char ch : move_segment[equation[i]]) {
            string new_equation = equation;
            new_equation[i] = ch;
            ans.emplace_back(new_equation);
        }
    }
    // move segment to another digit
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (i == j) continue;
            for (char ch_i : remove_segment[equation[i]]) {
                for (char ch_j : add_segment[equation[j]]) {
                    string new_equation = equation;
                    new_equation[i] = ch_i;
                    new_equation[j] = ch_j;
                    ans.emplace_back(new_equation);
                }
            }
        }
    }
    return ans;
}

bool valid(const string &equation) {
    int pos = equation.find('=');
    string expr1 = equation.substr(0, pos);
    string expr2 = equation.substr(pos + 1);
    return eval(expr1, 11) == eval(expr2, 11);
}

bool correct(const string& s) {
    vector<string> equations = transform_equation(s);
    return any_of(equations.begin(), equations.end(), [](const string &eq) {
        return valid(eq);
    });
}

string to_base(int64_t n, int base = 11) {
    const string digits = "0123456789A";
    string res;

    do {
        res += digits[n % base];
        n /= base;
    } while (n > 0);

    reverse(res.begin(), res.end());
    return res;
}

void solve() {
    string equation;
    int ans = 0;
    while (getline(cin, equation)) {
        if (!correct(equation)) continue;
        int cand = accumulate(equation.begin(), equation.end(), 0, [](int sum, char c) {
            return sum + decode(c);
        });
        ans += cand;
    }

    cout << to_base(ans) << endl;
}
```

# The Digital Atelier [ No. 4 ]

# Quest 1

## Part 1

### Solution 1: Recamán's sequence, simulation, ordered set

This is Recamán's sequence. Start at 0. For each jump `d`, step back to `x - d` if it is non-negative and unvisited, otherwise step forward to `x + d`. Add up the final position of every line.

```cpp
void solve() {
    string line;
    int ans = 0;
    while (getline(cin, line)) {
        istringstream iss(line);
        string token;
        vector<int> arr;
        while (getline(iss, token, ',')) {
            arr.emplace_back(stoi(token));
        }
        set<int> vis;
        int x = 0;
        vis.emplace(x);
        for (int d : arr) {
            int cand = x - d;
            if (cand >= 0 && !vis.count(cand)) {
                vis.emplace(cand);
                x = cand;
            } else {
                x += d;
                vis.emplace(x);
            }
        }
        ans += x;
    }
    cout << ans << endl;
}
```

## Part 2

### Solution 1: Recamán's sequence, simulation, linear probing

Same walk, but a forward step linearly probes `x + d, x + d + 1, …` until it finds an unvisited position.

```cpp
void solve() {
    string line;
    int ans = 0;
    while (getline(cin, line)) {
        istringstream iss(line);
        string token;
        vector<int> arr;
        while (getline(iss, token, ',')) {
            arr.emplace_back(stoi(token));
        }
        set<int> vis;
        int x = 0;
        vis.emplace(x);
        for (int d : arr) {
            int cand = x - d;
            if (cand >= 0 && !vis.count(cand)) {
                vis.emplace(cand);
                x = cand;
            } else {
                while (vis.count(x + d)) {
                    d++;
                }
                x += d;
                vis.emplace(x);
            }
        }
        ans += x;
    }
    cout << ans << endl;
}
```

## Part 3

### Solution 1: arc diagram, interval interleaving, non-crossing arcs, linear probing

Each move draws an arc between its endpoints, and arcs alternate between two sides based on how many positions have been visited. Arcs on the same side may not cross, so each side must stay a family of nested or disjoint intervals. Two arcs `[a, b]` and `[l, r]` cross when their endpoints interleave (`l < a < r < b` or `a < l < b < r`), checked against every arc on that side. A backward step needs an unvisited, non-negative target whose arc crosses nothing on its side. A forward step tries `pos + d, pos + d + 1, …` until the target is unvisited and no arc starts inside the new span and ends past it. If an arc starts left of `pos` and ends inside the span, every larger target crosses it too, so the step is skipped.

```cpp
bool left_extending_interleave(int a, int b, int l, int r) {
    return l < a && a < r && r < b;
}

bool right_extending_interleave(int a, int b, int l, int r) {
    return a < l && l < b && b < r;
}

bool interleave(int a, int b, const vector<pair<int, int>>& intervals) {
    for (const auto& [l, r] : intervals) {
        if (left_extending_interleave(a, b, l, r) || right_extending_interleave(a, b, l, r)) {
            return true;
        }
    }
    return false;
}

bool right_interleave(int a, int b, const vector<pair<int, int>> &intervals) {
    for (const auto &[l, r] : intervals) {
        if (right_extending_interleave(a, b, l, r)) return true;
    }
    return false;
}

bool left_interleave(int a, int b, const vector<pair<int, int>> &intervals) {
    for (const auto &[l, r] : intervals) {
        if (left_extending_interleave(a, b, l, r)) return true;
    }
    return false;
}

void solve() {
    string line;
    int ans = 0;
    while (getline(cin, line)) {
        istringstream iss(line);
        string token;
        vector<int> arr;
        while (getline(iss, token, ',')) {
            arr.emplace_back(stoi(token));
        }
        set<int> vis;
        vector<pair<int, int>> intervals[2];
        int pos = 0;
        vis.emplace(pos);
        for (int d : arr) {
            int side = vis.size() % 2;
            vector<pair<int, int>> &cur_intervals = intervals[side];
            int cand = pos - d;
            if (cand >= 0 && !vis.count(cand) && !interleave(cand, pos, cur_intervals)) {
                cur_intervals.emplace_back(cand, pos);
                vis.emplace(cand);
                pos = cand;
            } else {
                int cand = pos + d;
                while (true) {
                    if (left_interleave(pos, cand, cur_intervals)) {
                        break;
                    }
                    if (!vis.count(cand) && !right_interleave(pos, cand, cur_intervals)) {
                        cur_intervals.emplace_back(pos, cand);
                        vis.emplace(cand);
                        pos = cand;
                        break;
                    }
                    cand++;
                }
            }
        }
        ans += pos;
    }
    cout << ans << endl;
}
```

# Quest 2

## Part 1

### Solution 1: parsing, chaos game, integer midpoints, set

Parse the named points and the move string. This is the chaos game: each move goes to the integer midpoint between the current position and the named beacon. Count the distinct positions visited, the start included.

```cpp
void solve() {
    map<string, pair<int, int>> coords;
    set<pair<int, int>> vis;
    string moves, line;

    while (getline(cin, line)) {
        char name[256];
        int x, y;
        if (sscanf(line.c_str(), "%15[^=]=[%d,%d]", name, &x, &y) == 3) {
            coords[name] = {x, y};
        } else if (sscanf(line.c_str(), "MOVES=%s", name) == 1) {
            moves = name;
        }
    }
    auto [x, y] = coords["START"];
    vis.emplace(x, y);
    for (char move : moves) {
        auto [tx, ty] = coords[string(1, move)];
        x = (x + tx) / 2;
        y = (y + ty) / 2;
        vis.emplace(x, y);
    }
    int ans = vis.size();
    cout << ans << endl;
}
```

## Part 2

### Solution 1: chaos game, 4-neighborhood, boundary cells

Run the same walk, then count the distinct cells that are 4-adjacent to a visited cell but not visited themselves.

```cpp
int dx[4] = {0, 1, 0, -1};
int dy[4] = {1, 0, -1, 0};

void solve() {
    map<string, pair<int, int>> coords;
    set<pair<int, int>> vis, fire;
    string moves, line;

    while (getline(cin, line)) {
        char name[256];
        int x, y;
        if (sscanf(line.c_str(), "%15[^=]=[%d,%d]", name, &x, &y) == 3) {
            coords[name] = {x, y};
        } else if (line.rfind("MOVES=", 0) == 0) {
            moves = line.substr(6);
        }
    }
    auto [x, y] = coords["START"];
    vis.emplace(x, y);
    for (char move : moves) {
        auto [tx, ty] = coords[string(1, move)];
        x = (x + tx) / 2;
        y = (y + ty) / 2;
        vis.emplace(x, y);
    }
    for (const auto &[x, y] : vis) {
        for (int i = 0; i < 4; ++i) {
            int nx = x + dx[i], ny = y + dy[i];
            if (vis.count({nx, ny})) continue;
            fire.emplace(nx, ny);
        }
    }
    int ans = fire.size();
    cout << ans << endl;
}
```

## Part 3

### Solution 1: iterated function system, bfs, closure, boundary cells

The three midpoint maps form an iterated function system whose attractor is a Sierpiński triangle. There is no move string, so find every position reachable from `START` by repeatedly jumping to the midpoint with beacon `A`, `B` or `C`, using BFS over a set. Count the boundary cells of that set as in part 2.

```cpp
const string BEACON = "ABC";
int dx[4] = {0, 1, 0, -1};
int dy[4] = {1, 0, -1, 0};

void solve() {
    map<string, pair<int, int>> coords;
    set<pair<int, int>> vis, fire;
    string moves, line;

    while (getline(cin, line)) {
        char name[256];
        int x, y;
        sscanf(line.c_str(), "%15[^=]=[%d,%d]", name, &x, &y);
        coords[name] = {x, y};
    }
    auto [x, y] = coords["START"];
    vis.emplace(x, y);
    queue<pair<int, int>> q;
    q.emplace(x, y);
    while (!q.empty()) {
        auto [x, y] = q.front();
        q.pop();
        for (char beacon : BEACON) {
            auto [tx, ty] = coords[string(1, beacon)];
            int nx = (x + tx) / 2, ny = (y + ty) / 2;
            if (vis.count({nx, ny})) continue;
            vis.emplace(nx, ny);
            q.emplace(nx, ny);
        }
    }
    for (const auto &[x, y] : vis) {
        for (int i = 0; i < 4; ++i) {
            int nx = x + dx[i], ny = y + dy[i];
            if (vis.count({nx, ny})) continue;
            fire.emplace(nx, ny);
        }
    }
    int ans = fire.size();
    cout << ans << endl;
}
```

# Quest 3

## Part 1

### Solution 1: hitomezashi pattern, parity, periodic sequences

The offsets repeat and describe dashed wall lines. Row `r` has a wall above column `c` when `c % 2 == H(r)` and below it when `c % 2 == H(r + 1)`. Column `c` has a wall left of row `r` when `r % 2 == V(c)` and right of it when `r % 2 == V(c + 1)`. Count the cells walled on all four sides.

```cpp
void solve() {
    int width = -1, height = -1;
    string horizontal_offsets, vertical_offsets;
    string line;
    for (int i = 0; i < 4 && getline(cin, line); ++i) {
        int pos = line.find('=');
        string key = line.substr(0, pos);
        string value = line.substr(pos + 1);
        if (key == "width") width = stoi(value);
        else if (key == "height") height = stoi(value);
        else if (key == "horizontal-offsets") horizontal_offsets = value;
        else if (key == "vertical-offsets") vertical_offsets = value;
    }
    int N = horizontal_offsets.size(), M = vertical_offsets.size();
    int ans = 0;
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            int h1 = horizontal_offsets[i % N] - '0';
            int h2 = horizontal_offsets[(i + 1) % N] - '0';
            int v1 = vertical_offsets[j % M] - '0';
            int v2 = vertical_offsets[(j + 1) % M] - '0';
            if (j % 2 == h1 && j % 2 == h2 && i % 2 == v1 && i % 2 == v2) {
                ans++;
            }
        }
    }
    cout << ans << endl;
}
```

## Part 2

### Solution 1: bfs, flood fill, connected components, bipartite two-coloring

Flood fill the regions through the gaps in the walls. A Hitomezashi pattern is always two-colorable, so the region adjacency graph is bipartite and regions that share a wall get opposite colors: a new region takes the opposite color of the cell above it, or of the cell to its left on the top row. Count the fully walled cells of each color and output the larger count.

```cpp
int R, C;
string horizontal_offsets, vertical_offsets;
vector<vector<int>> colors;

int dr[4] = {-1, 1, 0, 0};
int dc[4] = {0, 0, -1, 1};

bool in_bounds(int r, int c) {
    return r >= 0 && r < R && c >= 0 && c < C;
}

void bfs(int r, int c, int color) {
    int N = horizontal_offsets.size();
    int M = vertical_offsets.size();
    queue<pair<int, int>> q;
    q.emplace(r, c);
    colors[r][c] = color;
    while (!q.empty()) {
        auto [r, c] = q.front();
        q.pop();
        int h1 = horizontal_offsets[r % N] - '0';
        int h2 = horizontal_offsets[(r + 1) % N] - '0';
        int v1 = vertical_offsets[c % M] - '0';
        int v2 = vertical_offsets[(c + 1) % M] - '0';
        bool blocked[4] = {
            c % 2 == h1, // Up
            c % 2 == h2, // Down
            r % 2 == v1, // Left
            r % 2 == v2  // Right
        };
        for (int d = 0; d < 4; ++d) {
            if (blocked[d]) continue;
            int nr = r + dr[d];
            int nc = c + dc[d];
            if (!in_bounds(nr, nc) || colors[nr][nc] != -1) continue;
            q.emplace(nr, nc);
            colors[nr][nc] = color;
        }
    }
}

void solve() {
    string line;
    for (int i = 0; i < 4 && getline(cin, line); ++i) {
        int pos = line.find('=');
        string key = line.substr(0, pos);
        string value = line.substr(pos + 1);
        if (key == "width") C = stoi(value);
        else if (key == "height") R = stoi(value);
        else if (key == "horizontal-offsets") horizontal_offsets = value;
        else if (key == "vertical-offsets") vertical_offsets = value;
    }
    int N = horizontal_offsets.size(), M = vertical_offsets.size();
    colors.assign(R, vector<int>(C, -1));
    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < C; ++j) {
            if (colors[i][j] != -1) continue;
            int color = 0;
            if (i > 0) {
                color = !colors[i - 1][j];
            } else if (j > 0) {
                color = !colors[i][j - 1];
            }
            bfs(i, j, color);
        }
    }
    int cnt[2] = {0, 0};
    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < C; ++j) {
            int h1 = horizontal_offsets[i % N] - '0';
            int h2 = horizontal_offsets[(i + 1) % N] - '0';
            int v1 = vertical_offsets[j % M] - '0';
            int v2 = vertical_offsets[(j + 1) % M] - '0';
            if (j % 2 == h1 && j % 2 == h2 && i % 2 == v1 && i % 2 == v2) {
                cnt[colors[i][j]]++;
            }
        }
    }
    int ans = max(cnt[0], cnt[1]);
    cout << ans << endl;
}
```

## Part 3

### Solution 1: hitomezashi pattern, prefix xor, separable counting, bucketing

The grid is too large to fill, so factor it. A cell's color is a row bit XOR a column bit. Both bits are prefix XORs of wall crossings. The row bit is tracked down column 0 and flips at line `r` when `H(r) == 0`. The column bit is tracked per row parity `p` and flips at line `c` when `V(c) == p`. A cell is fully walled when `H(r) == H(r + 1) == c % 2` and `V(c) == V(c + 1) == r % 2`. So bucket the rows by `(r % 2, H(r), row bit)` and the columns by `(V(c), c % 2, column bit)`, multiply the counts of matching buckets, and add each product to color `x ^ y`. This takes `O(R + C)`.

```cpp
using int64 = long long;

int R, C;
string horizontal_offsets, vertical_offsets;

int H(int r) {
    return horizontal_offsets[r % horizontal_offsets.size()] - '0';
}

int V(int c) {
    return vertical_offsets[c % vertical_offsets.size()] - '0';
}

void solve() {
    string line;
    for (int i = 0; i < 4 && getline(cin, line); ++i) {
        int pos = line.find('=');
        string key = line.substr(0, pos);
        string value = line.substr(pos + 1);
        if (key == "width") C = stoi(value);
        else if (key == "height") R = stoi(value);
        else if (key == "horizontal-offsets") horizontal_offsets = value;
        else if (key == "vertical-offsets") vertical_offsets = value;
    }
    int64 rows[2][2][2] = {}, cols[2][2][2] = {};
    int col = 0;
    for (int r = 0; r < R; ++r) {
        if (r > 0) {
            col ^= (H(r) == 0);
        }
        if (H(r) != (H(r + 1))) continue;
        int p = r % 2;
        int a = H(r);
        rows[p][a][col]++;
    }
    int B[2] = {};
    for (int c = 0; c < C; ++c) {
        if (c > 0) {
            B[V(c)] ^= 1;
        }
        if (V(c) != V(c + 1)) continue;
        int p = V(c);
        int a = c % 2;
        cols[p][a][B[V(c)]]++;
    }
    int64 cnt[2] = {};
    for (int p = 0; p < 2; ++p) {
        for (int a = 0; a < 2; ++a) {
            for (int x = 0; x < 2; ++x) {
                for (int y = 0; y < 2; ++y) {
                    cnt[x ^ y] += rows[p][a][x] * cols[p][a][y];
                }
            }
        }
    }
    int64 ans = max(cnt[0], cnt[1]);
    cout << ans << endl;
}
```
