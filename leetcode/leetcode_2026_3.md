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
