# Leetcode 2026 Part 3

# Leetcode Biweekly Contest 20

## Q2. Apply Discount Every n Orders

### Solution 1: simulation, direct lookup

Store each product's price by its product ID. For each customer, sum the quantity times the price of every purchased product and increment the customer count. Every `n`th customer receives the discount, so multiply that customer's total by `(100 - discount) / 100.0`.

For `P = products.size()` and `K = product.size()`, construction takes `O(P)` time and each `getBill` call takes `O(K)` time. The price table uses `O(1)` space because product IDs are bounded by `200`.

```cpp
class Cashier {
public:
    int customer_count, n, discount;
    int product_price[201];
    Cashier(int n, int discount, vector<int>& products, vector<int>& prices) {
        this -> customer_count = 0;
        int N = products.size();
        this -> n = n;
        this -> discount = discount;
        for (int i = 0; i < N; ++i) {
            product_price[products[i]] = prices[i];
        }
    }

    double getBill(vector<int> product, vector<int> amount) {
        customer_count++;
        double bill = 0;
        int N = product.size();
        for (int i = 0; i < N; ++i) {
            bill += amount[i] * product_price[product[i]];
        }
        if (customer_count % n == 0) {
            return bill * ((100 - discount) / 100.0);
        }
        return bill;
    }
};

/**
 * Your Cashier object will be instantiated and called as such:
 * Cashier* obj = new Cashier(n, discount, products, prices);
 * double param_1 = obj->getBill(product,amount);
 */
```

## Q3. Number of Substrings Containing All Three Characters

### Solution 1: sliding window, two pointers

Maintain the counts of `a`, `b`, and `c` in the window `[i, j)`. For each left endpoint `i`, advance `j` until the window contains all three characters. Every substring starting at `i` and ending at or after `j - 1` is valid, contributing `N - j + 1` substrings. Remove `s[i]` before advancing the left endpoint. If the remaining suffix cannot supply all three characters, stop.

Time complexity: `O(N)` because both pointers only move forward. Auxiliary space complexity: `O(1)`.

```cpp
class Solution {
public:
    int numberOfSubstrings(string s) {
        int N = s.size();
        int a = 0, b = 0, c = 0;
        int ans = 0;
        auto update = [&](char ch, int delta) {
            if (ch == 'a') a += delta;
            else if (ch == 'b') b += delta;
            else c += delta;
        };
        for (int i = 0, j = 0; i < N; ++i) {
            while (j < N && (a == 0 || b == 0 || c == 0)) {
                update(s[j], 1);
                j++;
            }
            if (a == 0 || b == 0 || c == 0) break;
            ans += N - j + 1;
            update(s[i], -1);
        }
        return ans;
    }
};
```

## Q4. Count All Valid Pickup and Delivery Options

### Solution 1: combinatorics, multiplicative recurrence

Start with one ordering for zero orders. When adding the `i`th order to a valid ordering of the previous `i - 1` orders, choose two of the `2 * i` positions for its pickup and delivery. The earlier chosen position must contain the pickup, giving `C(2 * i, 2) = i * (2 * i - 1)` choices. Removing the new order recovers a unique previous ordering, so multiply by this factor at each step and reduce modulo `1e9 + 7`.

Time complexity: `O(n)`. Auxiliary space complexity: `O(1)`.

```cpp
using int64 = long long;
const int MOD = 1e9 + 7;

class Solution {
public:
    int countOrders(int n) {
        int64 ans = 1;
        for (int i = 1; i <= n; ++i) {
            ans *= 1LL * i * (2 * i - 1) % MOD;
            ans %= MOD;
        }
        return ans;
    }
};
```

# Leetcode Weekly Contest 531

## Q2

### Solution 1: multi-source breadth-first search, bitmasks

Initialize the BFS queue with every boundary cell whose direction mask has an opening to the outside. These cells are reachable in one step. Process the queue level by level, following the outgoing directions in each cell's mask and marking newly reached cells as visited. The first level that reaches the target gives the minimum number of steps; return `-1` if the queue becomes empty first.

Time complexity: `O(R * C)`. Auxiliary space complexity: `O(R * C)`.

```cpp
class Solution {
public:
    int minStepsToTarget(vector<vector<int>>& grid, vector<int>& target) {
        int R = grid.size(), C = grid[0].size();
        int tr = target[0], tc = target[1];
        vector<vector<bool>> vis(R, vector<bool>(C, false));
        queue<pair<int, int>> q;
        auto in_bounds = [&](int r, int c) {
            return r >= 0 && r < R && c >= 0 && c < C;
        };
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                int mask = grid[r][c];
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (abs(dr) + abs(dc) != 1) continue;
                        int nr = r + dr, nc = c + dc;
                        if (nr < 0 && (mask & 1)) {
                            q.emplace(r, c);
                            vis[r][c] = true;
                        } else if (nr >= R && ((mask >> 2) & 1)) {
                            q.emplace(r, c);
                            vis[r][c] = true;
                        } else if (nc < 0 && ((mask >> 3) & 1)) {
                            q.emplace(r, c);
                            vis[r][c] = true;
                        } else if (nc >= C && ((mask >> 1) & 1)) {
                            q.emplace(r, c);
                            vis[r][c] = true;
                        }
                    }
                }
            }
        }
        int ans = 0;
        while (!q.empty()) {
            ans++;
            int sz = q.size();
            while (sz--) {
                auto [r, c] = q.front();
                q.pop();
                if (r == tr && c == tc) {
                    return ans;
                }
                int mask = grid[r][c];
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (abs(dr) + abs(dc) != 1) continue;
                        int nr = r + dr, nc = c + dc;
                        if (!in_bounds(nr, nc)) continue;
                        if (vis[nr][nc]) continue;
                        bool up = dr == -1 && (mask & 1);
                        bool right = dc == 1 && ((mask >> 1) & 1);
                        bool down = dr == 1 && ((mask >> 2) & 1);
                        bool left = dc == -1 && ((mask >> 3) & 1);
                        if (up || right || down || left) {
                            q.emplace(nr, nc);
                            vis[nr][nc] = true;
                        }
                    }
                }
            }
        }
        return -1;
    }
};
```

## Q3

### Solution 1: coordinate compression, connected components, depth-first search

Compress the distinct values into vertex indices. Connect the values at every pair of mirrored positions: these values must eventually become equal. Consequently, all values in a connected component must be merged into one value. A component with `K` distinct values needs `K - 1` operations. Use DFS to count each component's vertices and sum these contributions.

Time complexity: `O(N log N)` for sorting and coordinate lookups; graph construction and traversal take `O(N)`. Auxiliary space complexity: `O(N)`, including the recursion stack.

```cpp
class Solution {
private:
    vector<bool> vis;
    vector<vector<int>> adj;
    int M;
    int dfs(int u) {
        if (vis[u]) return 0;
        vis[u] = true;
        int res = 1;
        for (int v : adj[u]) {
            res += dfs(v);
        }
        return res;
    }
public:
    int minOperations(vector<int>& nums) {
        int N = nums.size();
        vector<int> arr(nums.begin(), nums.end());
        sort(arr.begin(), arr.end());
        arr.erase(unique(arr.begin(), arr.end()), arr.end());
        M = arr.size();
        auto get_index = [&](int val) {
            int idx = lower_bound(arr.begin(), arr.end(), val) - arr.begin();
            return idx;
        };
        adj.assign(M, vector<int>());
        for (int i = 0; i < N / 2; ++i) {
            int u = get_index(nums[i]), v = get_index(nums[N - i - 1]);
            adj[u].emplace_back(v);
            adj[v].emplace_back(u);
        }
        int ans = 0;
        vis.assign(M, false);
        for (int i = 0; i < M; ++i) {
            if (vis[i]) continue;
            int cand = dfs(i) - 1;
            ans += cand;
        }
        return ans;
    }
};
```

## Q4

### Solution 1: Dijkstra's algorithm, permutation states, bitmasks

Represent a permutation by the position of each value, packing each position into three bits. Reversing a prefix ending at index `p` changes every position `po <= p` into `p - po`, while other positions stay unchanged. This produces an edge with the corresponding reversal cost. Run Dijkstra's algorithm over these states, finalizing each state when it is first removed from the min-heap. The target has every value at its matching index; return its finalized cost, or `-1` if it is unreachable.

Let `S` be the number of reachable permutation states (`S <= N!`) and `M = pre.size()`. Each finalized state generates `M` transitions, each taking `O(N)` time to encode. Time complexity: `O(N + S * M * (N + log(1 + S * M)))`. Auxiliary space complexity: `O(N + S * (M + 1))`, including duplicate heap entries.

```cpp
class Solution {
public:
    int sortArray(vector<int>& nums, vector<int>& pre, vector<int>& cost) {
        int N = nums.size(), M = pre.size();
        vector<int> pos(N, 0);
        for (int i = 0; i < N; ++i) {
            pos[nums[i]] = i;
        }
        int smask = 0;
        for (int i = N - 1; i >= 0; --i) {
            smask = (smask << 3) | pos[i];
        }
        int target = 0;
        for (int i = 0; i < N; ++i) {
            target |= i << (3 * i);
        }
        auto check = [&N](int mask) {
            for (int i = 0; i < N; ++i) {
                int p = (mask >> (3 * i)) & 7;
                if (p != i) return false;
            }
            return true;
        };
        priority_queue<pair<int, int>, vector<pair<int, int>>, greater<pair<int, int>>> minheap;
        minheap.emplace(0, smask);
        set<int> seen; // optimize if needed
        while (!minheap.empty()) {
            auto [c, mask] = minheap.top();
            minheap.pop();
            if (seen.find(mask) != seen.end()) {
                continue;
            }
            seen.emplace(mask);
            if (mask == target) {
                return c;
            }
            for (int i = 0; i < M; ++i) {
                int p = pre[i] - 1;
                int new_mask = 0;
                for (int j = 0; j < N; ++j) {
                    int po = (mask >> (3 * j)) & 7;
                    if (po <= p) {
                        po = p - po;
                    }
                    new_mask |= po << (3 * j);
                }
                minheap.emplace(c + cost[i], new_mask);
            }
        }
        return -1;
    }
};
```

# Leetcode Weekly Contest 530

## Q2

### Solution 1: counting, multiplication principle

The first `min(n, k)` positions each have `26` choices. At every later position, the character `k` positions earlier is forbidden, leaving `25` choices. Multiply the number of choices for each position, reducing modulo `1e9 + 7` after each step. This computes `26^min(n, k) * 25^max(0, n - k)` modulo `MOD`.

Time complexity: `O(n)`. Auxiliary space complexity: `O(1)`.

```cpp
using int64 = long long;
const int MOD = 1e9 + 7;
class Solution {
public:
    int countValidStrings(int n, int k) {
        int64 ans = 1;
        for (int i = 0; i < n; ++i) {
            if (i < k) ans *= 26;
            else ans *= 25;
            ans %= MOD;
        }
        return ans;
    }
};
```

## Q3

### Solution 1: prefix/suffix dynamic programming, two pointers

With positions in increasing order, let `dp1[i]` be the maximum revenue using the first `i` positions with the normal minimum separation `gap`. Either skip position `i - 1`, or take it and add the best compatible prefix `dp1[j]`. A forward pointer tracks the boundary of that prefix. Similarly, compute `dp2[i]`, the best revenue using positions from `i` onward, with a backward scan.

Initialize the answer with the best revenue without a boost. Then enumerate the boosted position `i`. Its revenue becomes `boost * revenue[i]`, and every other chosen position must be at least `2 * gap` away from it. Two forward pointers identify the compatible prefix `[0, j)` and suffix `[k, N)`, giving the candidate `boost * revenue[i] + dp1[j] + dp2[k]`. The two sides are independent: each satisfies the normal separation internally, and any pair across the sides is far enough apart.

Time complexity: `O(N)` because each pointer moves monotonically. Auxiliary space complexity: `O(N)`.

```cpp
using int64 = long long;
class Solution {
public:
    int64 maxRevenue(vector<int>& positions, vector<int>& revenue, int gap, int boost) {
        int N = positions.size();
        vector<int64> dp1(N + 1, 0), dp2(N + 1, 0);
        for (int i = 1, j = 0; i <= N; ++i) {
            int pos = positions[i - 1], rev = revenue[i - 1];
            while (j < i && pos - positions[j] >= gap) {
                j++;
            }
            // skip
            dp1[i] = dp1[i - 1];
            // take
            dp1[i] = max(dp1[i], dp1[j] + rev);
        }
        for (int i = N - 1, j = N; i >= 0; --i) {
            int pos = positions[i], rev = revenue[i];
            while (j > i && positions[j - 1] - pos >= gap) {
                j--;
            }
            // skip
            dp2[i] = dp2[i + 1];
            // take
            dp2[i] = max(dp2[i], dp2[j] + rev);
        }
        int64 ans = max(dp1[N], dp2[0]);
        for (int i = 0, j = 0, k = 0; i < N; ++i) {
            int pos = positions[i], rev = revenue[i];
            while (j < i && pos - positions[j] >= 2 * gap) {
                j++;
            }
            while (k < N && positions[k] - pos < 2 * gap) {
                k++;
            }
            int64 cand = 1LL * boost * rev + dp1[j] + dp2[k];
            ans = max(ans, cand);
        }
        return ans;
    }
};
```

## Q4

### Solution 1: segment trees, weighted range sums

Maintain two sum segment trees: `seg` stores `nums[i]`, and `seg_w` stores `(i + 1) * nums[i]`. A point assignment updates both trees. For a query on the inclusive range `[l, r]`, the desired weights start at `1` at index `l`, so rewrite the answer as:

`sum((i - l + 1) * nums[i]) = sum((i + 1) * nums[i]) - l * sum(nums[i])`.

Both sums come from segment tree queries on `[l, r]`. The generic tree uses addition as its merge operation and zero as its identity. Use `int64` for the sums and weighted products.

For `N = nums.size()` and `Q = queries.size()`, time complexity is `O((N + Q) * log N)` because initialization uses point updates. Auxiliary space complexity is `O(N)`, excluding the returned answers.

```cpp
using int64 = long long;

template<class Node>
struct SegmentTree {
    struct Configuration {
        const Node neutral;                           // identity for merge
        function<Node(const Node&, const Node&)> merge;           // combine two nodes
    } config;

    int size = 0;
    vector<Node> nodes;

    SegmentTree(int n, Configuration config) : config(config) { init(n); }

    void init(int num_nodes) {
        size = 1;
        while (size < num_nodes) size *= 2;
        nodes.assign(size * 2, config.neutral);
    }

    // this is for assign, for addition change to += val
    void update(int segment_idx, const Node& val) {
        segment_idx += size;
        nodes[segment_idx] = val; // += val if want addition, to track frequency
        for (segment_idx >>= 1; segment_idx >= 1; segment_idx >>= 1) pull(segment_idx);
    }

    Node query(int left, int right) {
        left += size, right += size;
        Node left_acc = config.neutral;
        Node right_acc = config.neutral;
        while (left <= right) {
           if (left & 1) {
                // res on left
                left_acc = config.merge(left_acc, nodes[left++]);
            }
            if (~right & 1) {
                // res on right
                right_acc = config.merge(nodes[right--], right_acc);
            }
            left >>= 1, right >>= 1;
        }
        return config.merge(left_acc, right_acc);
    }
    private:
        inline void pull(int segment_idx) { nodes[segment_idx] = config.merge(nodes[segment_idx << 1], nodes[segment_idx << 1 | 1]); }
};
class Solution {
public:
    vector<int64> rangeWeightedSum(vector<int>& nums, vector<vector<int>>& queries) {
        int N = nums.size();
        SegmentTree<int64>::Configuration cfg {
            0,
            [](const int64 &x, const int64 &y) {
                return x + y;
            }
        };
        SegmentTree<int64> seg(N, cfg), seg_w(N, cfg);
        for (int i = 0; i < N; ++i) {
            seg.update(i, nums[i]);
            seg_w.update(i, 1LL * (i + 1) * nums[i]);
        }
        vector<int64> ans;
        for (const auto &query : queries) {
            int t = query[0];
            if (t == 1) {
                int idx = query[1], val = query[2];
                seg.update(idx, val);
                seg_w.update(idx, 1LL * (idx + 1) * val);
            } else {
                int l = query[1], r = query[2];
                int64 res = seg_w.query(l, r) - 1LL * l * seg.query(l, r);
                ans.emplace_back(res);
            }
        }
        return ans;
    }
};
```

# Leetcode Biweekly Contest 197

## Q1

### Solution 1: simulation

```cpp
class Solution {
public:
    int candyDistribution(int numAdults, int numChildren) {
        numChildren++;
        int ans = -5;
        while (numChildren > 0) {
            ans += 5;
            int x = min(8, numChildren), y = min(4, numAdults);
            numChildren -= x;
            numAdults -= y;
            int rem = 12 - x - y;
            if (numChildren > 0) {
                numChildren -= rem;
            } else {
                numAdults -= rem;
            }
        }
        return ans;
    }
};
```

## Q2

### Solution 1: string parsing, Caesar cipher

```cpp
class Solution {
public:
    string decryptMessage(string s) {
        int N = s.size();
        istringstream iss(s);
        string token, ans;
        while (iss >> token) {
            int pos = token.find('#');
            int x = stoi(token.substr(pos + 1));
            x %= 26;
            string cand = token.substr(0, pos);
            for (char &ch : cand) {
                int ch_int = ch - 'a';
                ch_int -= x;
                if (ch_int < 0) ch_int += 26;
                ch = 'a' + ch_int;
            }
            ans += cand + " ";
        }
        ans.pop_back();
        return ans;
    }
};
```

## Q3

### Solution 1: sorting, prefix sums, swaps

```cpp
using int64 = long long;
class Solution {
public:
    vector<int> rearrangeArray(vector<int>& nums, int64 k) {
        int N = nums.size();
        sort(nums.begin(), nums.end());
        int64 psum = 0;
        for (int i = 0; i < N; ++i) {
            psum += nums[i];
            if (i + 1 < N && psum == k) {
                if (nums[i] != nums[i + 1]) {
                    swap(nums[i], nums[i + 1]);
                    return nums;
                }
                if (nums[0] != nums[i]) {
                    swap(nums[0], nums[i]);
                    swap(nums[i], nums[i + 1]);
                    return nums;
                }
                if (nums[i + 1] != nums[N - 1]) {
                    swap(nums[i + 1], nums[N - 1]);
                    swap(nums[i], nums[i + 1]);
                    return nums;
                }
                return {};
            }
        }
        if (psum != k) return nums;
        return {};
    }
};
```

## Q4

### Solution 1: prefix/suffix dynamic programming, subset sums

```cpp
class Solution {
public:
    int longestMirrorSubsequence(vector<int>& nums) {
        int N = nums.size();
        int H = N / 2;
        int MAXK = 0;
        for (int &x : nums) {
            x += 20;
            MAXK += x;
        }
        MAXK /= 2;
        vector<vector<vector<bool>>> dp(N + 1, vector<vector<bool>>(H + 1, vector<bool>(MAXK + 1, false)));
        dp[0][0][0] = true;
        for (int i = 0; i < N; ++i) {
            int x = nums[i];
            for (int j = 0; j <= min(i, H); ++j) {
                for (int k = MAXK; k >= 0; --k) {
                    // skip
                    dp[i + 1][j][k] = dp[i + 1][j][k] || dp[i][j][k];
                    // take
                    if (j < H && k >= x) {
                        dp[i + 1][j + 1][k] = dp[i + 1][j + 1][k] || dp[i][j][k - x];
                    }
                }
            }
        }
        vector<vector<vector<bool>>> dp1(N + 1, vector<vector<bool>>(H + 1, vector<bool>(MAXK + 1, false)));
        dp1[N][0][0] = true;
        for (int i = N - 1; i > 0; --i) {
            int x = nums[i];
            for (int j = 0; j <= min(N - i - 1, H); ++j) {
                for (int k = MAXK; k >= 0; --k) {
                    // skip
                    dp1[i][j][k] = dp1[i][j][k] || dp1[i + 1][j][k];
                    // take
                    if (j < H && k >= x) {
                        dp1[i][j + 1][k] = dp1[i][j + 1][k] || dp1[i + 1][j][k - x];
                    }
                }
            }
        }
        int ans = 1;
        for (int i = 0; i <= N; ++i) {
            for (int j = 0; j <= min(i, H); ++j) {
                for (int k = 0; k <= MAXK; ++k) {
                    // even length
                    bool cand1 = dp[i][j][k] && dp1[i][j][k];
                    if (cand1) {
                        ans = max(ans, 2 * j);
                    }
                    // odd length
                    if (i == N) continue;
                    bool cand2 = dp[i][j][k] && dp1[i + 1][j][k];
                    if (cand2) {
                        ans = max(ans, 2 * j + 1);
                    }
                }
            }
        }
        return ans;
    }
};
```

# Leetcode Weekly Contest 451

## Q1

### Solution 1: greedy, arithmetic

```cpp
using int64 = long long;
class Solution {
public:
    int64 minCuttingCost(int n, int m, int k) {
        return 1LL * k * max(0, n - k) + 1LL * k * max(0, m - k);
    }
};
```

## Q2

### Solution 1: stack, simulation

```cpp
class Solution {
public:
    string resultingString(string s) {
        int N = s.size();
        stack<int> stk;
        for (int i = 0; i < N; ++i) {
            int j = !stk.empty() ? stk.top() : -1;
            int delta = j != -1 ? abs(s[i] - s[j]) : 26;
            if (delta == 1 || delta == 25) {
                stk.pop();
                continue;
            }
            stk.emplace(i);
        }
        string ans;
        while (!stk.empty()) {
            ans += s[stk.top()];
            stk.pop();
        }
        reverse(ans.begin(), ans.end());
        return ans;
    }
};
```

## Q3

### Solution 1: tree dynamic programming, knapsack

```cpp
class Solution {
private:
    int MAXB;
    vector<int> future, present;
    vector<vector<int>> dp[2], adj;
    void dfs(int u) {
        // no discount
        int c1 = this -> present[u];
        int p1 = this -> future[u] - c1;
        vector<int> dp1(MAXB + 1, p1);
        // discount
        int c2 = c1 / 2;
        int p2 = this -> future[u] - c2;
        vector<int> dp2(MAXB + 1, p2);
        // skip
        vector<int> dp3(MAXB + 1, 0);
        int x3 = 0;
        for (int v : adj[u]) {
            dfs(v);
            for (int i = MAXB; i >= 0; --i) {
                for (int j = 0; j <= i; ++j) {
                    dp3[i] = max(dp3[i], dp3[i - j] + dp[0][v][j]);
                    if (i - j >= c1) {
                        dp1[i] = max(dp1[i], dp1[i - j] + dp[1][v][j]);
                    }
                    if (i - j >= c2) {
                        dp2[i] = max(dp2[i], dp2[i - j] + dp[1][v][j]);
                    }
                }
            }
        }
        for (int i = 0; i <= MAXB; ++i) {
            dp[0][u][i] = dp3[i];
            dp[1][u][i] = dp3[i];
            if (i >= c1) dp[0][u][i] = max(dp[0][u][i], dp1[i]);
            if (i >= c2) dp[1][u][i] = max(dp[1][u][i], dp2[i]);
        }
    }
public:
    int maxProfit(int n, vector<int>& present, vector<int>& future, vector<vector<int>>& hierarchy, int budget) {
        MAXB = budget;
        for (int i = 0; i < 2; ++i) {
            dp[i].assign(n, vector<int>(MAXB + 1, 0));
        }
        this -> present = present;
        this -> future = future;
        adj.assign(n, vector<int>());
        for (const auto &edge : hierarchy) {
            int u = edge[0], v = edge[1];
            u--, v--;
            adj[u].emplace_back(v);
        }
        dfs(0);
        return dp[0][0][MAXB];
    }
};
```

## Q4

### Solution 1: interval dynamic programming, suffix dynamic programming

```cpp
class Solution {
public:
    string lexicographicallySmallestString(string s) {
        int N = s.size();
        vector<vector<bool>> dp(N, vector<bool>(N, false));
        auto can_remove = [&](int l, int r) {
            return l > r || dp[l][r];
        };
        for (int len = 2; len <= N; len += 2) {
            for (int l = 0; l + len - 1 < N; ++l) {
                int r = l + len - 1;
                for (int i = l + 1; i < N; i += 2) {
                    int delta = abs(s[i] - s[l]);
                    bool consecutive = delta == 1 || delta == 25;
                    if (consecutive && can_remove(l + 1, i - 1) && can_remove(i + 1, r)) {
                        dp[l][r] = true;
                    }
                }
            }
        }
        vector<string> ans(N + 1, "");
        for (int i = N - 1; i >= 0; --i) {
            ans[i] = s[i] + ans[i + 1];
            for (int j = i + 1; j < N; j += 2) {
                if (dp[i][j]) ans[i] = min(ans[i], ans[j + 1]);
            }
        }
        return ans[0];
    }
};
```

# Leetcode Weekly Contest 532

## Q2

### Solution 1: digit sums, frequency counting

Replace each number with its digit sum. Before counting pairs ending at index `i`, add the digit sum at `i - d` to the frequency table if that index exists. The table now counts exactly the eligible earlier indices, so add the frequency of the current digit sum to the answer.

For `N` numbers with at most `D` digits each, this takes `O(ND)` time and `O(D)` auxiliary space including the temporary string. The frequency table has 82 entries.

```cpp
using int64 = long long;
class Solution {
public:
    int64 countPairs(vector<int>& nums, int d) {
        int N = nums.size();
        for (int i = 0; i < N; ++i) {
            string s = to_string(nums[i]);
            int cnt = accumulate(s.begin(), s.end(), 0, [](int accum, char ch) {
                return accum + (ch - '0');
            });
            nums[i] = cnt;
        }
        vector<int> freq(82, 0);
        int64 ans = 0;
        for (int i = 0; i < N; ++i) {
            if (i >= d) {
                freq[nums[i - d]]++;
            }
            ans += freq[nums[i]];
        }
        return ans;
    }
};
```

## Q3

### Solution 1: sieve of Eratosthenes, dynamic programming

Sieve the primes up to the maximum value `M`. Let `dp[i]` be the longest good subsequence ending at index `i`. Each element alone gives length one. For every earlier index `j` whose value differs from `nums[i]` by a prime, extend the best subsequence ending at `j`. Return the maximum length over all endpoints.

For `N = nums.size()`, this takes `O(M log log M + N²)` time and `O(M + N)` space.

```cpp
class Solution {
public:
    int longestGoodSubsequence(vector<int>& nums) {
        int N = nums.size(), M = *max_element(nums.begin(), nums.end());
        vector<bool> prime(M + 1, true);
        prime[0] = prime[1] = false;
        for (int i = 2; i * i <= M; ++i) {
            if (!prime[i]) continue;
            for (int j = i * i; j <= M; j += i) {
                prime[j] = false;
            }
        }
        vector<int> dp(N + 1, 1);
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < i; ++j) {
                int d = abs(nums[i] - nums[j]);
                if (!prime[d]) continue;
                dp[i] = max(dp[i], dp[j] + 1);
            }
        }
        int ans = *max_element(dp.begin(), dp.end());
        return ans;
    }
};
```

## Q4

### Solution 1: prefix and suffix frequencies, memoization

For each new query range, count all letters in the range in the suffix. Scan left to right, moving each matching letter from the suffix to the prefix. Increase the prefix distinct count on the first occurrence and decrease the suffix distinct count on the last. Return the first index where the counts agree, or `-1` if they never agree. Cache both outcomes by the two query endpoints.

For a string of length `N`, `M` queries and `K` distinct ranges, this takes `O(KN + M)` time. The tables use `O(26²)` space, the string passed by value uses `O(N)` space and the output uses `O(M)` space.

```cpp
class Solution {
private:
    int calc(int l, int r, const string& s) {
        int N = s.size();
        vector<int> suff(26, 0);
        int suf = 0;
        for (int i = 0; i < N; ++i) {
            int v = s[i] - 'a';
            if (v >= l && v <= r) {
                suff[v]++;
                if (suff[v] == 1) {
                    suf++;
                }
            }
        }
        int pre = 0;
        vector<int> pref(26, 0);
        for (int i = 0; i < N; ++i) {
            int v = s[i] - 'a';
            if (v >= l && v <= r) {
                pref[v]++;
                if (pref[v] == 1) {
                    pre++;
                }
                suff[v]--;
                if (suff[v] == 0) {
                    suf--;
                }
            }
            if (pre == suf) return i;
        }
        return -1;
    }
public:
    vector<int> balancedSplits(string s, vector<string>& queries) {
        int N = s.size(), M = queries.size();
        vector<vector<int>> memo(26, vector<int>(26, -2));
        vector<int> ans(M, -1);
        for (int i = 0; i < M; ++i) {
            char c1 = queries[i][0], c2 = queries[i][1];
            int i1 = c1 - 'a', i2 = c2 - 'a';
            if (memo[i1][i2] == -2) {
                memo[i1][i2] = calc(i1, i2, s);
            }
            ans[i] = memo[i1][i2];
        }
        return ans;
    }
};
```

# Leetcode Biweekly Contest 198

## Q2

### Solution 1: hash set, counting

Scan the array from left to right while storing the distinct values seen so far. Each occurrence of a value already in the set contributes one to the answer.

For an array of length `N`, this takes expected `O(N)` time and `O(N)` space.

```cpp
class Solution {
public:
    int countSubarrays(vector<int>& nums) {
        int N = nums.size();
        int ans = 0;
        unordered_set<int> seen;
        for (int x : nums) {
            if (seen.find(x) != seen.end()) {
                ans++;
            }
            seen.emplace(x);
        }
        return ans;
    }
};
```

## Q3

### Solution 1: dynamic programming, rolling arrays

Let `dp[idx][j]` be the maximum score after the current event, choosing option `j` for the last `idx + 1` consecutive events. Continuing with the same option increases the streak and incurs a decay cost of `(idx + 1) * decay[j]`. Switching to option `k` incurs the transition cost and resets the streak to one. Use a second array for the next event and return the maximum score among all final states.

For `N` events and three options, this takes `O(N²)` time and `O(N)` space.

```cpp
using int64 = long long;
const int64 INF = numeric_limits<int64>::max();

class Solution {
public:
    int64 maxScore(vector<vector<int>>& events, vector<vector<int>>& transitionCost, vector<int>& decay) {
        int N = events.size();
        vector<vector<int64>> dp(N + 1, vector<int64>(3, -INF)), ndp(N + 1, vector<int64>(3, -INF));
        for (int i = 0; i < 3; ++i) {
            dp[0][i] = events[0][i];
        }
        for (int i = 1; i < N; ++i) {
            ndp.assign(N + 1, vector<int64>(3, -INF));
            for (int idx = 0; idx <= i; ++idx) {
                for (int j = 0; j < 3; ++j) {
                    if (dp[idx][j] == -INF) continue;
                    int64 cand = dp[idx][j] + events[i][j] - 1LL * (idx + 1) * decay[j];
                    ndp[idx + 1][j] = max(ndp[idx + 1][j], cand);
                    for (int k = 0; k < 3; ++k) {
                        if (j == k) continue;
                        ndp[0][k] = max(ndp[0][k], dp[idx][j] + events[i][k] - transitionCost[j][k]);
                    }
                }
            }
            swap(dp, ndp);
        }
        int64 ans = -INF;
        for (int i = 0; i <= N; ++i) {
            for (int j = 0; j < 3; ++j) {
                ans = max(ans, dp[i][j]);
            }
        }
        return ans;
    }
};
```

## Q4

### Solution 1: monotonic stacks, lazy segment tree

Process the right endpoints of subarrays in order. Each segment tree leaf represents a starting index and stores the current subarray maximum, reciprocal of the minimum, and their product. Maintain monotonic stacks of maxima and minima to find the ranges of starting indices whose extrema change when the next element is appended.

Store the sums of maxima, reciprocals of minima and ratios in each segment tree node. Assigning a common maximum to a range updates its ratio sum by multiplying the new maximum by the sum of reciprocal minima. Assigning a common minimum updates the ratio sum by dividing the sum of maxima by the new minimum. Lazy tags allow both assignments to be propagated independently. After each right endpoint, add the root's ratio sum to the answer.

Every index is pushed and popped at most once on each stack. For an array of length `N`, this takes `O(N log N)` time and `O(N)` space.

```cpp
using int64 = long long;

struct Node {
    int64 mx;
    double mn_recip;
    double ratio_sum;
    int len;
    Node(int64 mx, double mn_recip, double ratio_sum, int len) : mx(mx), mn_recip(mn_recip), ratio_sum(ratio_sum), len(len) {};
};

Node NEUTRAL() { return Node(0, 0, 0, 1); }

struct Tag {
    int64 mn, mx;

    bool operator!=(const Tag &other) const {
        return other.mn != mn || other.mx != mx;
    }
};

struct LazySegmentTree {
    vector<Node> arr;
    vector<Tag> lazyTag;
    int size;

    struct Configuration {
        const Node neutral; // identity element for merge
        const Tag noop; // identity element for lazy
        function<Node(const Node&, const Node&)> merge; // combine two children
        function<Node(const Node&, Tag)> apply; // apply lazy tag to node value
        function<Tag(Tag, Tag)> compose; // merge two lazy tags
    } config;

    LazySegmentTree(int n, Configuration config) : config(config) { init(n); }

    void init(int n) {
        size = 1;
        while (size < n) size *= 2;
        arr.assign(2 * size, config.neutral);
        lazyTag.assign(2 * size, config.noop);
    }

    void build(const vector<Node>& inputArr) {
        copy(inputArr.begin(), inputArr.end(), arr.begin() + (size - 1));
        for (int i = size - 2; i >= 0; --i) {
            arr[i] = config.merge(arr[2 * i + 1], arr[2 * i + 2]);
        }
    }

    const Node& all_query() const {
        return arr[0];
    }

    bool is_leaf(int segment_right_bound, int segment_left_bound) {
        return segment_right_bound - segment_left_bound == 1;
    }

    void push(int segment_idx, int segment_left_bound, int segment_right_bound) {
        bool pendingUpdate = lazyTag[segment_idx] != config.noop;
        if (is_leaf(segment_right_bound, segment_left_bound) || !pendingUpdate) return;
        int left_segment_idx = 2 * segment_idx + 1, right_segment_idx = 2 * segment_idx + 2;
        lazyTag[left_segment_idx] = config.compose(lazyTag[left_segment_idx], lazyTag[segment_idx]);
        lazyTag[right_segment_idx] = config.compose(lazyTag[right_segment_idx], lazyTag[segment_idx]);
        arr[left_segment_idx] = config.apply(arr[left_segment_idx], lazyTag[segment_idx]);
        arr[right_segment_idx] = config.apply(arr[right_segment_idx], lazyTag[segment_idx]);
        lazyTag[segment_idx] = config.noop;
    }

    void update(int left, int right, Tag val) {
        update(0, 0, size, left, right, val);
    }

    void update(int segment_idx, int segment_left_bound, int segment_right_bound, int left, int right, Tag val) {
        // NO OVERLAP
        if (right <= segment_left_bound || segment_right_bound <= left) return;
        // COMPLETE OVERLAP
        if (left <= segment_left_bound && segment_right_bound <= right) {
            lazyTag[segment_idx] = config.compose(lazyTag[segment_idx], val);
            arr[segment_idx] = config.apply(arr[segment_idx], val);
            return;
        }
        // PARTIAL OVERLAP;
        push(segment_idx, segment_left_bound, segment_right_bound);
        int mid_point = (segment_left_bound + segment_right_bound) >> 1;
        int left_segment_idx = 2 * segment_idx + 1, right_segment_idx = 2 * segment_idx + 2;
        update(left_segment_idx, segment_left_bound, mid_point, left, right, val);
        update(right_segment_idx, mid_point, segment_right_bound, left, right, val);
        // pull
        arr[segment_idx] = config.merge(arr[left_segment_idx], arr[right_segment_idx]);
    }

    Node range_query(int left, int right) {
        return range_query(0, 0, size, left, right);
    }

    Node range_query(int segment_idx, int segment_left_bound, int segment_right_bound, int left, int right) {
        // NO OVERLAP
        if (right <= segment_left_bound || segment_right_bound <= left) return config.neutral;
        // COMPLETE OVERLAP
        if (left <= segment_left_bound && segment_right_bound <= right) {
            return arr[segment_idx];
        }
        // PARTIAL OVERLAP
        push(segment_idx, segment_left_bound, segment_right_bound);
        int mid_point = (segment_left_bound + segment_right_bound) >> 1;
        int left_segment_idx = 2 * segment_idx + 1, right_segment_idx = 2 * segment_idx + 2;
        Node left_res = range_query(left_segment_idx, segment_left_bound, mid_point, left, right);
        Node right_res = range_query(right_segment_idx, mid_point, segment_right_bound, left, right);
        return config.merge(left_res, right_res);
    }
};

LazySegmentTree::Configuration cfg{
    NEUTRAL(),
    Tag{0, 0},
    // merge
    [](const Node& x, const Node& y) {
        Node z(x.mx + y.mx, x.mn_recip + y.mn_recip, x.ratio_sum + y.ratio_sum, x.len + y.len);
        return z;
    },
    // apply
    [](const Node& x, Tag t) {
        Node z = x;
        if (t.mx) {
            z.mx = t.mx * z.len;
            z.ratio_sum = t.mx * z.mn_recip;
        }
        if (t.mn) {
            z.mn_recip = 1.0 * z.len / t.mn;
            z.ratio_sum = 1.0 * z.mx / t.mn;
        }
        return z;
    },
    // compose
    [](Tag oldTag, Tag newTag) {
        if (newTag.mx) {
            oldTag.mx = newTag.mx;
        }
        if (newTag.mn) {
            oldTag.mn = newTag.mn;
        }
        return oldTag;
    }
};

class Solution {
public:
    double extremumRatioSum(vector<int>& nums) {
        int N = nums.size();
        LazySegmentTree seg(N, cfg);
        double ans = 0;
        stack<pair<int, int>> max_stack, min_stack;
        for (int i = 0; i < N; ++i) {
            int l = i;
            while (!max_stack.empty() && nums[i] >= max_stack.top().first) {
                l = max_stack.top().second;
                max_stack.pop();
            }
            seg.update(l, i + 1, Tag{0, nums[i]});
            max_stack.emplace(nums[i], l);
            l = i;
            while (!min_stack.empty() && nums[i] <= min_stack.top().first) {
                l = min_stack.top().second;
                min_stack.pop();
            }
            seg.update(l, i + 1, Tag{nums[i], 0});
            min_stack.emplace(nums[i], l);
            Node z = seg.all_query();
            ans += z.ratio_sum;
        }
        return ans;
    }
};
```

# Leetcode Weekly Contest 533

## Q1

### Solution 1: frequency counting

Count the occurrences of each letter in the word. For each entry in `chars`, its contribution is the smaller of its frequency in the word and its corresponding limit. Sum these contributions.

For a word of length `N` and a character list of length `M`, this takes `O(N + M)` time and `O(26)` auxiliary space.

```cpp
class Solution {
public:
    int calculateScore(string word, string chars, vector<int>& limits) {
        vector<int> freq(26, 0);
        for (char c : word) {
            freq[c - 'a']++;
        }
        int N = chars.size(), ans = 0;
        for (int i = 0; i < N; ++i) {
            int v = chars[i] - 'a';
            int cand = min(limits[i], freq[v]);
            ans += cand;
        }
        return ans;
    }
};
```

## Q2

### Solution 1: counting, consecutive equal elements

Maintain the length of the current run of equal elements, resetting it whenever the value changes. A run of length `cnt` ending at the current index contributes exactly `cnt` subarrays ending there whose maximum and minimum are equal. Sum these contributions over all right endpoints.

For an array of length `N`, this takes `O(N)` time and `O(1)` space.

```cpp
using int64 = long long;
class Solution {
public:
    int64 extremumRatioSum(vector<int>& nums) {
        int N = nums.size();
        int64 ans = 0;
        for (int i = 0, cnt = 0; i < N; ++i) {
            if (i > 0 && nums[i - 1] != nums[i]) {
                cnt = 0;
            }
            cnt++;
            ans += cnt;
        }
        return ans;
    }
};
```

## Q3

### Solution 1: dynamic programming, rolling arrays

Let `dp[i]` count the good arrays constructed so far that end in value `i`. Initialize one way for each value from 1 to `nums[0]`. At the next position `j`, each allowed value `i` from 1 to `nums[j]` can follow values `i - 1`, `i`, or `i + 1`. Sum those three counts modulo `MOD`, using a second array to store the next states. Sum the final counts over all ending values.

For `N = nums.size()` and `M = max(nums)`, this takes `O(NM)` time and `O(M)` space.

```cpp
using int64 = long long;
const int MOD = 1e9 + 7;
class Solution {
public:
    int countGoodArrays(vector<int>& nums) {
        int N = nums.size();
        int M = *max_element(nums.begin(), nums.end());
        vector<int64> dp(M + 2, 0), ndp(M + 2, 0);
        for (int i = 1; i <= nums[0]; ++i) {
            dp[i] = 1;
        }
        for (int j = 1; j < N; ++j) {
            int x = nums[j];
            ndp.assign(M + 2, 0);
            for (int i = 1; i <= x; ++i) {
                ndp[i] = dp[i - 1] + dp[i] + dp[i + 1];
                ndp[i] %= MOD;
            }
            swap(dp, ndp);
        }
        int ans = accumulate(dp.begin(), dp.end(), 0, [&](int accum, const int x) {
            return (accum + x) % MOD;
        });
        return ans;
    }
};
```

## Q4

### Solution 1: monotonic stacks, binary search, contribution counting

Use monotonic stacks to find the nearest element less than or equal to `nums[i]` on each side, at indices `L[i]` and `R[i]`. The number of subarrays in which index `i` is the unique minimum is `(i - L[i]) * (R[i] - i)`.

For each such subarray, its integer extremum ratio can be counted by adding one for every positive integer `k` such that its maximum is at least `k * nums[i]`. The contribution for `k = 1` includes all subarrays with this unique minimum.

For larger multiples, maintain decreasing monotonic stacks in left-to-right and right-to-left passes. Binary search each stack to find the nearest index on that side whose value reaches the threshold. Clamp these indices to the minimum's boundaries and store them in `P[i]` and `Q[i]`. Subtract the `(i - P[i][j]) * (Q[i][j] - i)` subarrays whose maximum falls below the corresponding threshold, then sum the remaining counts over every multiple and every minimum.

For an array of length `N`, let `M = max(nums)` and `S = sum(floor(M / nums[i]))` over all indices. This takes `O(N + S log N)` time and `O(N + S)` space.

```cpp
using int64 = long long;
class Solution {
public:
    int64 extremumRatioSum(vector<int>& nums) {
        int N = nums.size();
        vector<int> L(N, -1), R(N, N);
        stack<int> stk;
        for (int i = 0; i < N; ++i) {
            while (!stk.empty() && nums[i] < nums[stk.top()]) {
                stk.pop();
            }
            if (!stk.empty()) {
                L[i] = stk.top();
            }
            stk.emplace(i);
        }
        stack<int> stk1;
        for (int i = N - 1; i >= 0; --i) {
            while (!stk1.empty() && nums[i] < nums[stk1.top()]) {
                stk1.pop();
            }
            if (!stk1.empty()) {
                R[i] = stk1.top();
            }
            stk1.emplace(i);
        }
        int M = *max_element(nums.begin(), nums.end());
        vector<vector<int>> P(N, vector<int>());
        vector<int> stk2;
        for (int i = 0; i < N; ++i) {
            while (!stk2.empty() && nums[i] > nums[stk2.back()]) {
                stk2.pop_back();
            }
            P[i].emplace_back(i);
            for (int j = 2 * nums[i]; j <= M; j += nums[i]) {
                int lo = -1, hi = stk2.size() - 1;
                while (lo < hi) {
                    int mid = lo + (hi - lo + 1) / 2;
                    int midx = stk2[mid];
                    if (nums[midx] >= j) {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                int p = lo == -1 ? -1 : stk2[lo];
                P[i].emplace_back(max(p, L[i]));
            }
            stk2.emplace_back(i);
        }
        vector<vector<int>> Q(N, vector<int>());
        vector<int> stk3;
        for (int i = N - 1; i >= 0; --i) {
            while (!stk3.empty() && nums[i] > nums[stk3.back()]) {
                stk3.pop_back();
            }
            Q[i].emplace_back(i);
            for (int j = 2 * nums[i]; j <= M; j += nums[i]) {
                int lo = -1, hi = stk3.size() - 1;
                while (lo < hi) {
                    int mid = lo + (hi - lo + 1) / 2;
                    int midx = stk3[mid];
                    if (nums[midx] >= j) {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                int q = lo == -1 ? N : stk3[lo];
                Q[i].emplace_back(min(q, R[i]));
            }
            stk3.emplace_back(i);
        }
        int64 ans = 0;
        for (int i = 0; i < N; ++i) {
            int sz = P[i].size();
            for (int j = 0; j < sz; ++j) {
                int64 cand = 1LL * (i - L[i]) * (R[i] - i) - 1LL * (i - P[i][j]) * (Q[i][j] - i);
                ans += cand;
            }
        }
        return ans;
    }
};
```

# Leetcode Weekly Contest 534

## Q1

### Solution 1: greedy, arithmetic

Spend as much time as possible at the fast rate until level 70, then use the remaining time at the slow rate up to level 100. Each phase uses integer division to count affordable levels and deducts only the time spent on levels actually gained.

This takes `O(1)` time and space.

```cpp
class Solution {
private:
    int calculate(const int x, const int rate, int &t, const int threshold) {
        int levels = t / rate;
        int y = min(threshold, x + levels);
        int delta = max(0, y - x);
        t -= delta * rate;
        return max(x, y);
    }
public:
    int maxLevel(int x, int fastRate, int slowRate, int t) {
        int g = calculate(x, fastRate, t, 70);
        int f = calculate(g, slowRate, t, 100);
        return f;
    }
};
```

## Q2

### Solution 1: occurrence matching

Store the positions of each character in `t` and reverse each list so its earliest unused position is at the back. Scan `s` from left to right, matching each character to its next occurrence in `t` and adding the absolute difference between their indices.

For strings of length `N) and a fixed alphabet of 26 letters, this takes `O(N)` time and space.

```cpp
using int64 = long long;
class Solution {
public:
    int64 findPermutationDifference(string s, string t) {
        int N = s.size();
        int64 ans = 0;
        vector<vector<int>> positions(26, vector<int>());
        for (int i = 0; i < N; ++i) {
            positions[t[i] - 'a'].emplace_back(i);
        }
        for (int i = 0; i < 26; ++i) {
            reverse(positions[i].begin(), positions[i].end());
        }
        for (int i = 0; i < N; ++i) {
            int v = s[i] - 'a';
            int j = positions[v].back();
            positions[v].pop_back();
            ans += abs(i - j);
        }
        return ans;
    }
};
```

## Q3

### Solution 1: compressed subarray states, bitwise AND, GCD

Keep groups of subarrays ending at the previous index. Each group stores a common bitwise AND, a common GCD, and a count. Extend every group by the current value and merge adjacent groups that now have the same pair. Add the count of each extended group whose AND equals its GCD. The answer starts at `N` to include the single-element subarrays, and each singleton also enters the state for subsequent iterations.

For `N` elements and `B` bits per input value, there are `O(B)` groups per endpoint. As a subarray extends to the left, a strict change in its AND clears at least one bit, and a strict decrease in its positive GCD at least halves it. With an `O(B)` GCD bound, the algorithm takes `O(NB²)` time and `O(B)` auxiliary space.

```cpp
using int64 = long long;
using State = array<int, 3>;
class Solution {
public:
    int64 countSubarrays(vector<int>& nums) {
        int N = nums.size();
        vector<State> arr, next_arr;
        int64 ans = N;
        for (int i = 0; i < N; ++i) {
            next_arr.clear();
            for (auto [a, g, c] : arr) {
                a &= nums[i];
                g = gcd(g, nums[i]);
                if (!next_arr.empty() && next_arr.back()[0] == a && next_arr.back()[1] == g) {
                    next_arr.back()[2] += c;
                } else {
                    next_arr.emplace_back(State{a, g, c});
                }
                if (a == g) {
                    ans += c;
                }
            }
            swap(arr, next_arr);
            if (!arr.empty() && arr.back()[0] == nums[i] && arr.back()[1] == nums[i]) {
                arr.back()[2]++;
            } else {
                arr.emplace_back(State{nums[i], nums[i], 1});
            }
        }
        return ans;
    }
};
```

## Q4

### Solution 1: offline queries, compressed subarray states, lazy segment tree

Group queries by their right endpoint and sweep the array from left to right. At index `i`, maintain the same compressed AND and GCD states as in Q3, ordered by starting index. Each group represents a contiguous range of starts. For every group whose AND equals its GCD, add one to that range in the lazy segment tree.

After processing index `i`, each tree position counts qualifying subarrays that start there and end at or before `i`. For a query `[l, i]`, the sum over starting positions in `[l, i]` therefore counts all qualifying subarrays inside the query.

For `N` elements, `M` queries, and `B` bits per input value, this takes `O(NB² + (NB + M) log(N + 1))` time and `O(N + M + B)` space.

```cpp
using int64 = long long;
using State = array<int, 3>;
struct LazySegmentTree {
    vector<int64> arr;
    vector<int64> lazyTag;
    int size;

    struct Configuration {
        const int64 neutral; // identity element for merge
        const int noop; // identity element for lazy
        function<int64(int64, int64)> merge; // combine two children
        function<int64(int64, int64, int)> apply; // apply lazy tag to node value over length
        function<int64(int64, int64)> compose; // merge two lazy tags
    } config;

    LazySegmentTree(int n, Configuration config) : config(config) { init(n); }

    void init(int n) {
        size = 1;
        while (size < n) size *= 2;
        arr.assign(2 * size, config.neutral);
        lazyTag.assign(2 * size, config.noop);
    }

    void build(const vector<int64>& inputArr) {
        copy(inputArr.begin(), inputArr.end(), arr.begin() + (size - 1));
        for (int i = size - 2; i >= 0; --i) {
            arr[i] = config.merge(arr[2 * i + 1], arr[2 * i + 2]);
        }
    }

    bool is_leaf(int segment_right_bound, int segment_left_bound) {
        return segment_right_bound - segment_left_bound == 1;
    }

    void push(int segment_idx, int segment_left_bound, int segment_right_bound) {
        bool pendingUpdate = lazyTag[segment_idx] != config.noop;
        if (is_leaf(segment_right_bound, segment_left_bound) || !pendingUpdate) return;
        int left_segment_idx = 2 * segment_idx + 1, right_segment_idx = 2 * segment_idx + 2;
        int children_segment_len = (segment_right_bound - segment_left_bound) >> 1;
        lazyTag[left_segment_idx] = config.compose(lazyTag[left_segment_idx], lazyTag[segment_idx]);
        lazyTag[right_segment_idx] = config.compose(lazyTag[right_segment_idx], lazyTag[segment_idx]);
        arr[left_segment_idx] = config.apply(arr[left_segment_idx], lazyTag[segment_idx], children_segment_len);
        arr[right_segment_idx] = config.apply(arr[right_segment_idx], lazyTag[segment_idx], children_segment_len);
        lazyTag[segment_idx] = config.noop;
    }

    void update(int left, int right, int64 val) {
        update(0, 0, size, left, right, val);
    }

    void update(int segment_idx, int segment_left_bound, int segment_right_bound, int left, int right, int64 val) {
        // NO OVERLAP
        if (right <= segment_left_bound || segment_right_bound <= left) return;
        // COMPLETE OVERLAP
        if (left <= segment_left_bound && segment_right_bound <= right) {
            lazyTag[segment_idx] = config.compose(lazyTag[segment_idx], val);
            int segment_len = segment_right_bound - segment_left_bound;
            arr[segment_idx] = config.apply(arr[segment_idx], val, segment_len);
            return;
        }
        // PARTIAL OVERLAP;
        push(segment_idx, segment_left_bound, segment_right_bound);
        int mid_point = (segment_left_bound + segment_right_bound) >> 1;
        int left_segment_idx = 2 * segment_idx + 1, right_segment_idx = 2 * segment_idx + 2;
        update(left_segment_idx, segment_left_bound, mid_point, left, right, val);
        update(right_segment_idx, mid_point, segment_right_bound, left, right, val);
        // pull
        arr[segment_idx] = config.merge(arr[left_segment_idx], arr[right_segment_idx]);
    }

    int64 range_query(int left, int right) {
        return range_query(0, 0, size, left, right);
    }

    int64 range_query(int segment_idx, int segment_left_bound, int segment_right_bound, int left, int right) {
        // NO OVERLAP
        if (right <= segment_left_bound || segment_right_bound <= left) return config.neutral;
        // COMPLETE OVERLAP
        if (left <= segment_left_bound && segment_right_bound <= right) {
            return arr[segment_idx];
        }
        // PARTIAL OVERLAP
        push(segment_idx, segment_left_bound, segment_right_bound);
        int mid_point = (segment_left_bound + segment_right_bound) >> 1;
        int left_segment_idx = 2 * segment_idx + 1, right_segment_idx = 2 * segment_idx + 2;
        int64 left_res = range_query(left_segment_idx, segment_left_bound, mid_point, left, right);
        int64 right_res = range_query(right_segment_idx, mid_point, segment_right_bound, left, right);
        return config.merge(left_res, right_res);
    }
};
LazySegmentTree::Configuration sumAddOps{
    /*neutral*/ 0LL,
    /*noop*/    0LL,
    /*merge*/    [](int64 a, int64 b){ return a + b; },
    /*apply*/   [](int64 nodeVal, int64 add, int len){ return nodeVal + add * 1LL * len; },
    /*compose*/ [](int64 oldTag, int64 newTag){ return oldTag + newTag; } // first old, then new
};
class Solution {
public:
    vector<int64> countSubarrays(vector<int>& nums, vector<vector<int>>& queries) {
        int N = nums.size(), M = queries.size();
        vector<int64> ans(M, 0);
        vector<vector<pair<int, int>>> reformed_queries(N, vector<pair<int, int>>());
        LazySegmentTree seg(N, sumAddOps);
        vector<State> arr, next_arr;
        for (int i = 0; i < M; ++i) {
            int l = queries[i][0], r = queries[i][1];
            reformed_queries[r].emplace_back(l, i);
        }
        for (int i = 0; i < N; ++i) {
            next_arr.clear();
            for (auto [a, g, c] : arr) {
                a &= nums[i];
                g = gcd(g, nums[i]);
                if (!next_arr.empty() && next_arr.back()[0] == a && next_arr.back()[1] == g) {
                    next_arr.back()[2] += c;
                } else {
                    next_arr.emplace_back(State{a, g, c});
                }
            }
            swap(arr, next_arr);
            if (!arr.empty() && arr.back()[0] == nums[i] && arr.back()[1] == nums[i]) {
                arr.back()[2]++;
            } else {
                arr.emplace_back(State{nums[i], nums[i], 1});
            }
            int left = 0;
            for (const auto &[a, g, c] : arr) {
                if (a == g) {
                    seg.update(left, left + c, 1);
                }
                left += c;
            }
            for (const auto &[l, idx] : reformed_queries[i]) {
                ans[idx] = seg.range_query(l, i + 1);
            }
        }
        return ans;
    }
};
```

## Leetcode Weekly Contest 525

## Q1

### Solution 1: bit counting, arithmetic

```cpp
class Solution {
public:
    int calculateScore(int a, int b) {
        int s1 = __builtin_popcount(a), s2 = __builtin_popcount(b);
        if (s1 >= s2) return s1 * s2;
        return s2 / s1;
    }
};
```

## Q2

### Solution 1: digit sorting, greedy

```cpp
using int64 = long long;
class Solution {
private:
    int64 calc(int x) {
        string cx = to_string(x);
        sort(cx.rbegin(), cx.rend());
        return stoll(cx) - x;
    }
public:
    int64 maximizeSum(vector<int>& nums, int k) {
        int64 ans = 0;
        int N = nums.size();
        vector<int64> gains(N, 0);
        for (int i = 0; i < N; ++i) {
            ans += nums[i];
            gains[i] = calc(nums[i]);
        }
        sort(gains.rbegin(), gains.rend());
        for (int i = 0; i < k; ++i) {
            ans += gains[i];
        }
        return ans;
    }
};
```

## Q3 and Q4

### Solution 1: occurrence lists, ordered set, triangular numbers

```cpp
const int MAXN = 1e5 + 5;

class Solution {
public:
    int countStaircase(vector<int>& nums) {
        int N = nums.size(), ans = 0;
        vector<vector<int>> occ(MAXN);
        vector<int> idx(N);
        set<int> firsts;
        // Precompute occurrence positions.
        for (int i = 0; i < N; ++i) {
            int x = nums[i];
            idx[i] = occ[x].size();
            if (occ[x].empty()) {
                firsts.emplace(i);
            }
            occ[x].emplace_back(i);
        }

        for (int l = 0; l < N; ++l) {
            int k = 0, need = -1;
            // Distinct values in first-appearance order.
            for (int p : firsts) {
                ++k;
                int r = l + k * (k + 1) / 2 - 1;
                if (r >= N) break;
                int x = nums[p];
                // Find the kth occurrence of x
                // starting from position p.
                int j = idx[p] + k - 1;
                if (j >= occ[x].size()) break;
                need = max(need, occ[x][j]);
                if (need == r) {
                    ans++;
                }
            }
            // Advance the left boundary.
            firsts.erase(l);
            int x = nums[l];
            int j = idx[l] + 1;
            if (j < occ[x].size()) {
                firsts.emplace(occ[x][j]);
            }
        }
        return ans;
    }
};
```
