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
