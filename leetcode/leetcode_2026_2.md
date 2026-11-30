# Leetcode 2026 Part 2

# Leetcode Biweekly Contest 169

## 3738. Longest Non-Decreasing Subarray After Replacing at Most One Element

### Solution 1: dynamic programming, prefix/suffix run length

Find the maximum length of a contiguous subarray that can be made weakly increasing by modifying at most one element.

```cpp
class Solution {
public:
    int longestSubarray(vector<int>& nums) {
        int N = nums.size();
        vector<int> left(N, 1), right(N, 1);
        for (int i = 1; i < N; ++i) {
            if (nums[i] >= nums[i - 1]) left[i] = left[i - 1] + 1;
        }
        for (int i = N - 2; i >= 0; --i) {
            if (nums[i] <= nums[i + 1]) right[i] = right[i + 1] + 1;
        }
        int ans = min(N, *max_element(left.begin(), left.end()) + 1);
        for (int i = 1; i + 1 < N; ++i) {
            if (nums[i - 1] <= nums[i + 1]) ans = max(ans, left[i - 1] + 1 + right[i + 1]);
        }
        return ans;
    }
};
```

## 3739. Count Subarrays With Majority Element II
 
### Solution 1: fenwick tree, coordinate compressions, inversion counting, prefix sum

```cpp
using int64 = long long;
template <typename T>
struct FenwickTree {
    vector<T> nodes;
    T neutral;

    FenwickTree() : neutral(T(0)) {}

    void init(int n, T neutral_val = T(0)) {
        neutral = neutral_val;
        nodes.assign(n + 1, neutral);
    }

    void update(int idx, T val) {
        while (idx < (int)nodes.size()) {
            nodes[idx] += val;
            idx += (idx & -idx);
        }
    }

    T query(int idx) {
        T result = neutral;
        while (idx > 0) {
            result += nodes[idx];
            idx -= (idx & -idx);
        }
        return result;
    }

    T query(int left, int right) {
        return right >= left ? query(right) - query(left - 1) : T(0);
    }
};
class Solution {
public:
    int64 countMajoritySubarrays(vector<int>& nums, int target) {
        int N = nums.size();
        for (int i = 0; i < N; ++i) {
            if (nums[i] == target) nums[i] = 1;
            else nums[i] = -1;
            if (i > 0) nums[i] += nums[i - 1];
        }
        nums.insert(nums.begin(), 0);
        vector<int> values = nums;
        sort(values.begin(), values.end());
        values.erase(unique(values.begin(), values.end()), values.end());
        FenwickTree<int> seg;
        seg.init(N);
        int64 ans = 0;
        for (int x : nums) {
            int i = lower_bound(values.begin(), values.end(), x) - values.begin() + 1;
            ans += seg.query(i - 1);
            seg.update(i, 1);
        }
        return ans;
    }
};
```

# Leetcode Weekly Contest 508

## Q1. Maximum Total Sum of K Selected Elements

### Solution 1: greedy, sorting

Sort descending and take the k largest. The multiplier starts at `mul` and decreases by one per pick, so for each chosen element add `max(nums[i], mul * nums[i])` — applying the multiplier only when it helps (it can hurt once `mul` drops to 0 or for negative values), since the biggest values pair with the biggest multipliers.

```cpp
class Solution {
public:
    long long maxSum(vector<int>& nums, int k, int mul) {
        sort(nums.rbegin(), nums.rend());
        long long ans = 0;
        for (int i = 0; i < k; ++i, --mul) {
            ans += max<long long>(nums[i], 1LL * mul * nums[i]);
        }
        return ans;
    }
};
```

## Q2. Filter Occupied Intervals

### Solution 1: line sweep, events, intervals

Sweep over coordinate events: `+1` coverage at each occupied interval's left endpoint and `-1` just past its right endpoint (encoded so opening events sort before closing at the same coordinate). Clip everything to `[freeStart, freeEnd]` and emit a result interval for every maximal run where the active coverage count is zero, i.e. the gaps inside the free window not covered by any occupied interval.

```cpp
class Solution {
public:
    vector<vector<int>> filterOccupiedIntervals(vector<vector<int>>& occupiedIntervals, int freeStart, int freeEnd) {
        vector<vector<int>> ans;
        vector<pair<int, int>> events;
        for (const auto &p : occupiedIntervals) {
            int l = p[0], r = p[1];
            events.emplace_back(l, -1);
            events.emplace_back(r + 1, 1);
        }
        events.emplace_back(freeStart, -1);
        events.emplace_back(freeEnd + 1, 1);
        sort(events.begin(), events.end());
        int cnt = 0, start = -1;
        for (const auto &[e, i] : events) {
            if (e == freeStart) {
                if (cnt > 0 && start < e) {
                    ans.push_back({start, e - 1});
                }
                start = freeEnd + 1;
            }
            if (cnt == 0 && start < e) {
                start = e;
            }
            cnt -= i;
            if (cnt == 0 && start < e) {
                ans.push_back({start, e - 1});
            }
        }
        return ans;
    }
};
```

## Q3. Maximum Subarray Sum After Multiplier

### Solution 1: dynamic programming, Kadane's algorithm

A modified Kadane where exactly one contiguous middle segment of the chosen subarray is transformed (each element `x` becomes `k*x` in one pass, `x/k` in the other), and the two outer parts use the original values. Three rolling DP states track the best subarray sum ending at the current index that is, respectively, entirely *before* the transformed segment, currently *inside* it, or already *after* it; transitions only move forward through these phases. Run it once for multiply and once for divide and take the max.

```cpp
using int64 = long long;
const int64 INF = numeric_limits<int64>::max();
class Solution {
private:
    int64 calc(bool mult, int k, const vector<int> &nums) {
        int64 before = -INF, cur = -INF, after = -INF, ans = -INF;
        for (int x : nums) {
            int64 y = mult ? 1LL * k * x : x / k;
            int64 new_before = max<int64>(x, before == -INF ? -INF : before + x);
            int64 new_cur = max({y, before == -INF ? -INF : before + y, cur == -INF ? -INF : cur + y});
            int64 new_after = max(cur == -INF ? -INF : cur + x, after == -INF ? -INF : after + x);
            swap(before, new_before);
            swap(cur, new_cur);
            swap(after, new_after);
            ans = max({ans, cur, after});
        }
        return ans;
    }
public:
    int64 maxSubarraySum(vector<int>& nums, int k) {
        return max(calc(true, k, nums), calc(false, k, nums));
    }
};
```

## Q4. Minimum Time to Reach Target With Limited Power

### Solution 1: Dijkstra, shortest path, state-space search

Dijkstra over an expanded state `(node, power_remaining)`. Each traversal out of `u` spends `cost[u]` power (prune if it would go negative) and `w` time; `dp[node][power]` stores the best time to reach that state. The priority queue is ordered by time so the first time we settle the target gives the minimum time, and among equal-time arrivals we keep the one with the most remaining power as the tie-break.

```cpp
using int64 = long long;
const int64 INF = numeric_limits<int64>::max();
class Solution {
public:
    vector<int64> minTimeMaxPower(int n, vector<vector<int>>& edges, int power, vector<int>& cost, int source, int target) {
        vector<vector<int64>> dp(n, vector<int64>(power + 1, INF));
        priority_queue<tuple<int64, int, int>, vector<tuple<int64, int, int>>, greater<tuple<int64, int, int>>> minheap;
        vector<vector<pair<int, int>>> adj(n, vector<pair<int, int>>());
        for (const auto &edge : edges) {
            int u = edge[0], v = edge[1], w = edge[2];
            adj[u].emplace_back(v, w);
        }
        minheap.emplace(0, power, source);
        int64 minTime = INF, maxPower = -INF;
        while (!minheap.empty()) {
            auto [time, pow, u] = minheap.top();
            minheap.pop();
            if (u == target) {
                if (make_pair(time, -pow) < make_pair(minTime, -maxPower)) {
                    minTime = time;
                    maxPower = pow;
                }
            }
            for (const auto &[v, w] : adj[u]) {
                int npower = pow - cost[u];
                if (npower < 0) continue;
                int64 ncost = time + w;
                if (ncost < dp[v][npower]) {
                    dp[v][npower] = ncost;
                    minheap.emplace(ncost, npower, v);
                }
            }
        }
        if (minTime == INF) return {-1, -1};
        return {minTime, maxPower};
    }
};
```

# Leetcode Biweekly Contest 170

## Q1. Unique Middle Element

### Solution 1: 

```cpp
class Solution {
public:
    bool isMiddleElementUnique(vector<int>& nums) {
        int N = nums.size();
        for (int i = 0; i < N; ++i) {
            if (i == N / 2) continue;
            if (nums[i] == nums[N / 2]) return false;
        }
        return true;
    }
};
```

## Q2. Maximum Valid Pair Sum

### Solution 1: 

```cpp
class Solution {
public:
    int maxValidPairSum(vector<int>& nums, int k) {
        int N = nums.size(), pmax = 0, ans = 0;
        for (int i = 0; i < N; ++i) {
            if (i >= k) {
                pmax = max(pmax, nums[i - k]);
                ans = max(ans, pmax + nums[i]);
            }
        }
        return ans;
    }
};
```

## Q3. Minimum Operations to Transform Binary String

### Solution 1: 

```cpp
class Solution {
public:
    int minOperations(string s1, string s2) {
        int ans = 0, N = s1.size();
        for (int i = 1; i < N; ++i) {
            if (s1[i - 1] == '1' && s1[i] == '1' && s2[i - 1] == '0' && s2[i] == '0') {
                ans++;
                s1[i - 1] = '0';
                s1[i] = '0';
            }
        }
        for (int i = 1; i < N; ++i) {
            if (s2[i - 1] == '0' && s2[i] == '0' && (s1[i - 1] == '1' || s1[i] == '1')) {
                ans += 2;
                s1[i - 1] = '0';
                s1[i] = '0';
            }
        }
        for (int i = 0; i < N; ++i) {
            if (i > 0 && s1[i - 1] == '1' && s1[i] == '1' && s2[i] == '0') {
                s1[i - 1] = '0';
                s1[i] = '0';
                ans++;
            } else if (i + 1 < N && s1[i + 1] == '1' && s1[i] == '1' && s2[i] == '0') {
                s1[i + 1] = '0';
                s1[i] = '0';
                ans++;
            } else if (i > 0 && s1[i - 1] == '0' && s1[i] == '1' && s2[i] == '0') {
                s1[i] = '0';
                ans += 2;
            } else if (i + 1 < N && s1[i + 1] == '0' && s1[i] == '1' && s2[i] == '0') {
                s1[i] = '0';
                ans += 2;
            }
        }
        
        for (int i = 0; i < N; ++i) {
            if (s1[i] == '0' && s2[i] == '1') {
                ans++;
                s1[i] = '1';
            }
        }
        return s1 == s2 ? ans : -1;
    }
};
```

## Q4. Count Distinct Ways to Form Target from Two Strings

### Solution 1: 

```cpp
const int MOD = 1e9 + 7;
class Solution {
public:
    int interleaveCharacters(string word1, string word2, string target) {
        int N = word1.size(), M = word2.size(), K = target.size();
        vector<vector<int>> dp(N + 1, vector<int>(M + 1, 0)), ndp(N + 1, vector<int>(M + 1, 0));
        dp[0][0] = 1;
        for (const char ch : target) {
            ndp.assign(N + 1, vector<int>(M + 1, 0));
            for (int i = 0; i <= N; ++i) {
                int cnt = 0;
                for (int j = 1; j <= M; ++j) {
                    cnt = (cnt + dp[i][j - 1]) % MOD;
                    if (word2[j - 1] == ch) {
                        ndp[i][j] = (ndp[i][j] + cnt) % MOD;
                    }
                }
            }
            for (int j = 0; j <= M; ++j) {
                int cnt = 0;
                for (int i = 1; i <= N; ++i) {
                    cnt = (cnt + dp[i - 1][j]) % MOD;
                    if (word1[i - 1] == ch) {
                        ndp[i][j] = (ndp[i][j] + cnt) % MOD;
                    }
                }
            }
            swap(dp, ndp);
        }
        int ans = 0;
        for (int i = 1; i <= N; ++i) {
            for (int j = 1; j <= M; ++j) {
                ans = (ans + dp[i][j]) % MOD;
            }
        }
        return ans;
    }
};
```

# Leetcode Weekly Contest 509

## Q2. Subsequence After One Replacement

### Solution 1: greedy, prefix, suffix matching

```cpp
class Solution {
public:
    bool canMakeSubsequence(string s, string t) {
        int N = s.size(), M = t.size();
        // greedy from the front
        vector<int> pref(M, 0), suf(M, 0);
        vector<bool> prefTaken(M, false), sufTaken(M, false);
        for (int i = 0, j = 0; i < M; ++i) {
            if (i > 0) pref[i] = pref[i - 1];
            if (j < N && t[i] == s[j]) {
                pref[i] = ++j;
                prefTaken[i] = true;
            }
        }
        for (int i = M - 1, j = N - 1; i >= 0; --i) {
            if (i + 1 < M) suf[i] = suf[i + 1];
            if (j >= 0 && t[i] == s[j]) {
                suf[i] = N - j--;
                sufTaken[i] = true;
            }
        }
        
        for (int i = 0; i < M; ++i) {
            if (pref[i] == N) return true;
            if (prefTaken[i] && sufTaken[i]) continue;
            if (pref[i] + suf[i] == N) return true;
            if (pref[i] + suf[i] == N - 1 && !prefTaken[i] && !sufTaken[i]) return true;
        }
        return false;
    }
};
```

## Q3. Divisible Game

### Solution 1: kadane's algorithm, enumerate over divisors

```cpp
using int64 = long long;
const int64 INF = numeric_limits<int64>::max();
const int MOD = 1e9 + 7;
class Solution {
private:
    int64 kadane(const vector<int>& nums, int k) {
        int64 ans = -INF, cur = 0;
        for (int x : nums) {
            int val = x % k == 0 ? x : -x;
            cur = max<int64>(cur + val, val);
            ans = max(ans, cur);
        }
        return ans;
    }
public:
    int divisibleGame(vector<int>& nums) {
        int N = nums.size();
        set<int> candidates;
        candidates.emplace(2);
        for (int x : nums) {
            for (int i = 1; i * i <= x; ++i) {
                if (x % i) continue;
                candidates.emplace(i);
                candidates.emplace(x / i);
            }
        }
        candidates.erase(1);
        int64 best = -INF, bestK = -1;
        for (int k : candidates) {
            int64 sum = kadane(nums, k);
            if (sum > best) {
                best = sum;
                bestK = k;
            }
        }
        if (best < 0) best += MOD;
        best %= MOD;
        int64 ans = best * bestK % MOD;
        return ans;
    }
};
```

## Q4. Palindromic Subarray Sum

### Solution 1: prefix sum, manacher's algorithm

```cpp
using int64 = long long;
const int SEP   = -2;      // separator between elements  (the "#")
const int LEFT  = -1;  // left boundary guard         (the "$")
const int RIGHT =  0;  // right boundary guard        (the "^")
class Solution {
private:
    vector<int> manacher_odd(vector<int> s) {
        int N = s.size();
        s.insert(s.begin(), LEFT);
        s.push_back(RIGHT);
        vector<int> P(N + 2, 0);
        int l = 1, r = 1;
        for (int i = 1; i <= N; i++) {
            P[i] = max(0, min(r - i, P[l + (r - i)]));
            while (s[i - P[i]] == s[i + P[i]]) {
                P[i]++;
            }
            if (i + P[i] > r) {
                l = i - P[i];
                r = i + P[i];
            }
        }
        return vector<int>(P.begin() + 1, P.end() - 1);
    }
    vector<int> manacher(const vector<int>& s) {
        vector<int> t;
        t.push_back(SEP);
        for (int x : s) {
            t.push_back(x);
            t.push_back(SEP);
        }
        return manacher_odd(t);
    }
    int64 rangeSum(const vector<int64> &psum, int l, int r) {
        if (l > r) return 0;
        int64 ans = psum[r];
        if (l > 0) ans -= psum[l - 1];
        return ans;
    }
public:
    int64 getSum(vector<int>& nums) {
        int N = nums.size();
        vector<int> arr = manacher(nums);
        int M = arr.size();
        vector<int64> psum(M, 0);
        for (int i = 1; i < M; ++i) {
            psum[i] = psum[i - 1];
            if (i & 1) {
                psum[i] += nums[i / 2];
            }
        }
        int64 ans = 0;
        for (int i = 0; i < M; ++i) {
            int64 cand = rangeSum(psum, i - arr[i] + 1, i + arr[i] - 1);
            ans = max(ans, cand);
        }
        return ans;
    }
};
```

# Leetcode Weekly Contest 477

## Q2. Find Maximum Balanced XOR Subarray Length

### Solution 1: prefix xor, prefix balance, hashmap of states

Track two running quantities as prefixes: the XOR of all elements (`pxor`) and a balance counter that adds 1 for even numbers and subtracts 1 for odd numbers (`bal`). A subarray `(l, r]` is balanced exactly when both prefixes match at index `l` and `r`, so the state `(pxor, bal)` is identical at both endpoints. Store the earliest index at which each state first appears; whenever a state repeats, the distance to its first occurrence is a candidate answer, so keeping only the earliest index maximizes each subarray length.

```cpp
class Solution {
public:
    int maxBalancedSubarray(vector<int>& nums) {
        int N = nums.size(), pxor = 0, bal = 0;
        map<pair<int, int>, int> seen;
        seen[{pxor, bal}] = -1;
        int ans = 0;
        for (int i = 0; i < N; ++i) {
            if (nums[i] % 2 == 0) bal++;
            else bal--;
            pxor ^= nums[i];
            pair<int, int> state = {pxor, bal};
            if (seen.find(state) != seen.end()) {
                ans = max(ans, i - seen[state]);
            } else {
                seen[state] = i;
            }
        }
        return ans;
    }
};
```

## Q3. Concatenate Non-Zero Digits and Multiply by Sum II

### Solution 1: prefix sum, base-10 prefix (rolling number), powers of 10, modular arithmetic

Each query needs two things over `s[l..r]`: the digit sum, and the number formed by concatenating the non-zero digits. The digit sum comes from a plain prefix sum `psum`. For the concatenation, build a prefix `pref` where `pref[k]` is the number formed by the first `k` non-zero digits (mod p), plus `cnt` counting non-zero digits and `pow10` for powers of ten. The concatenated value of a range's non-zero digits is `pref[y] - pref[x] * 10^(y-x)`, where `x = cnt[l]` and `y = cnt[r+1]` — i.e. strip the leading prefix by shifting it left past the range. Multiply that by the digit sum, all under the modulus.

```cpp
using int64 = long long;
const int MOD = 1e9 + 7;
class Solution {
public:
    vector<int> sumAndMultiply(string s, vector<vector<int>>& queries) {
        int N = s.size(), M = queries.size();
        vector<int> ans(M);
        vector<int> psum(N + 1, 0), cnt(N + 1, 0), pow10(N + 1, 1);
        vector<int64> pref = {0};
        for (int i = 0; i < N; ++i) {
            psum[i + 1] = s[i] - '0' + psum[i];
            cnt[i + 1] = cnt[i] + (s[i] != '0');
            pow10[i + 1] = (1LL * pow10[i] * 10) % MOD;
            if (s[i] != '0') {
                pref.emplace_back((pref.back() * 10 + s[i] - '0') % MOD);
            }
        }
        for (int i = 0; i < M; ++i) {
            int l = queries[i][0], r = queries[i][1];
            int sum = psum[r + 1] - psum[l];
            int x = cnt[l], y = cnt[r + 1];
            int len = y - x;
            int64 res = pref[y] - pref[x] * pow10[len] % MOD;
            if (res < 0) res += MOD;
            res *= sum;
            res %= MOD;
            ans[i] = res;
        }
        return ans;
    }
};
```

## Q4. Number of Effective Subsequences

### Solution 1: SOS dp (sum over subsets), inclusion-exclusion over submasks, bitmask, powers of two

Count subsequences by treating values as bitmasks and letting `endMask` be the OR of all elements. `dp[mask]` starts as the frequency of each value, then a standard SOS (sum-over-subsets) DP transforms it so `dp[mask]` becomes the count of elements whose bits are a subset of `mask`. To count subsequences that OR to exactly `endMask`, apply inclusion-exclusion over every submask of `endMask`: any subset of the `dp[submask]` elements can be chosen (`2^dp[submask]` ways), signed by the parity of how many bits are missing from `endMask`. This gives the number of subsequences that do **not** reach the full OR, and subtracting from the total `2^N` yields the effective count.

```cpp
const int MOD = 1e9 + 7, LOG = 20;
class Solution {
public:
    int countEffective(vector<int>& nums) {
        int N = nums.size();
        int endMask = 0;
        for (int x : nums) {
            endMask |= x;
        }
        vector<int> pow2(N + 1, 1);
        for (int i = 1; i <= N; ++i) {
            pow2[i] = 1LL * pow2[i - 1] * 2 % MOD;
        }
        vector<int> dp(endMask + 1, 0);
        for (int x : nums) {
            dp[x]++;
        }
        for (int i = 0; i < LOG; ++i) { // iterate over bits
            for (int mask = 0; mask <= endMask; ++mask) { // iterate over all masks
                if ((mask >> i) & 1) dp[mask] += dp[mask ^ (1 << i)]; // subset
            }
        }
        int ans = 0;
        int num_bits = __builtin_popcount(endMask);
        for (int submask = endMask; submask >= 0; submask = (submask - 1) & endMask) {
            int submask_bits = __builtin_popcount(submask);
            int sz = num_bits - submask_bits;
            int cand = pow2[dp[submask]];
            if (sz & 1) {
                ans -= cand;
                if (ans < 0) ans += MOD;
            } else {
                ans += cand;
                ans %= MOD;
            }
            if (submask == 0) break;
        }
        ans = pow2[N] - ans;
        if (ans < 0) ans += MOD;
        return ans;
    }
};
```

# Leetcode Weekly Contest 510

## Q2. Minimum Total Cost to Process All Elements

### Solution 1: math, triangular numbers, modular arithmetic

The answer depends only on the total sum of `nums`. Costs accumulate like a staircase: as the running total climbs, every time it crosses another multiple of `k` the per-step cost goes up by one, so the number of completed "levels" is `need = floor((total - 1) / k)` and the total cost is the sum `1 + 2 + ... + need`, i.e. the triangular number `need*(need+1)/2`, taken mod `1e9 + 7`.

```cpp
using int64 = long long;
const int MOD = 1e9 + 7;
class Solution {
private:
    int64 calc(int64 n) {
        return n * (n + 1) / 2;
    }
public:
    int minimumCost(vector<int>& nums, int k) {
        int64 total = accumulate(nums.begin(), nums.end(), 0LL);
        int64 need = (total - 1) / k;
        need %= MOD;
        int64 cost = calc(need);
        return cost % MOD;
    }
};
```

## Q3. Create Grid With Exactly K Paths I

### Solution 1: backtracking, DFS, path-counting dynamic programming, constructive

Only the top-left `min(4, R) x min(4, C)` block needs to be shaped; everything outside it is forced to `#` except the block's last row and last column, which are opened as a straight corridor to funnel every path down to the bottom-right corner. Because a single corridor admits exactly one way through, extending it does not multiply the path count, so the number of paths reaching the corner is preserved. Inside the small block (at most 16 cells) we brute-force each cell in row-major order, trying open (`.`) then blocked (`#`) and maintaining the standard path-count DP `dp[r][c] = dp[r-1][c] + dp[r][c-1]`. The source and target corners are always kept open, and once the DP at the block's corner equals `k` we have a valid grid.

```cpp
class Solution {
private:
    vector<string> grid;
    vector<vector<int>> dp;
    int R, C, row, col;
    bool check(int r, int c) {
        return (r == 0 && c == 0) || (r == row - 1 && c == col - 1);
    }
    bool dfs(int r, int c, int k) {
        if (r == row) {
            return dp[row - 1][col - 1] == k;
        }
        int next_r = r, next_c = c;
        if (next_c + 1 < col) {
            next_c++;
        } else {
            next_c = 0;
            next_r++;
        }
        // set to '.'
        grid[r][c] = '.';
        if (r == 0 && c == 0) {
            dp[r][c] = 1;
        } else {
            if (r > 0) dp[r][c] += dp[r - 1][c];
            if (c > 0) dp[r][c] += dp[r][c - 1];
        }
        if (dfs(next_r, next_c, k)) return true;
        // set to '#'
        if (!check(r, c)) {
            grid[r][c] = '#';
            dp[r][c] = 0;
            if (dfs(next_r, next_c, k)) return true;
        }
        grid[r][c] = '#';
        dp[r][c] = 0;
        return false;
    }
public:
    vector<string> createGrid(int m, int n, int k) {
        R = m, C = n;
        row = min(4, R), col = min(4, C);
        grid.assign(R, string(C, '#'));
        dp.assign(row, vector<int>(col, 0));
        if (!dfs(0, 0, k)) {
            return {};
        }
        for (int i = col- 1; i < C; ++i) {
            grid[row - 1][i] = '.';
        }
        for (int i = row - 1; i < R; ++i) {
            grid[i][C - 1] = '.';
        }
        return grid;
    }
};
```

## Q4. Maximum Consistent Columns in a Grid

### Solution 1: dynamic programming, longest increasing subsequence pattern

Treat each column as a node; an earlier column `c1` can extend to a later column `c2` when they are *consistent* — every row's absolute difference `|grid[r][c2] - grid[r][c1]|` is within `limit`. This is a longest-chain DP over columns in index order, analogous to longest increasing subsequence: `dp[c2]` is the length of the longest consistent chain ending at column `c2`, taken as `dp[c1] + 1` over every earlier compatible column `c1`. Each compatibility check scans all `R` rows, giving `O(C^2 R)` overall, and the answer is the maximum entry of `dp`.

```cpp
class Solution {
public:
    int maxConsistentColumns(vector<vector<int>>& grid, int limit) {
        int R = grid.size(), C = grid[0].size();
        vector<int> dp(C, 1);
        for (int c2 = 1; c2 < C; ++c2) {
            for (int c1 = 0; c1 < c2; ++c1) {
                bool compatible = true;
                for (int r = 0; r < R; ++r) {
                    if (abs(grid[r][c2] - grid[r][c1]) > limit) {
                        compatible = false;
                        break;
                    }
                }
                if (compatible) {
                    dp[c2] = max(dp[c2], dp[c1] + 1);
                }
            }
        }
        return *max_element(dp.begin(), dp.end());
    }
};
```

# Leetcode Biweekly Contest 187

## Q2. Maximum Value of an Alternating Sequence

### Solution 1: greedy construction, closed form, O(1) math

The optimum is an alternating pattern anchored on the base value `s`: the "peak" positions are pushed up to the largest allowed value `m` and the interleaved "valley" positions are pulled down to the minimum, contributing `-1` each to the alternating total. There are `floor(n/2)` peaks worth `m` apiece and `floor(n/2) - 1` interior valleys, so the whole thing collapses to the closed form `s + floor(n/2) * m - (floor(n/2) - 1)`, with a single-element sequence (`n == 1`) being just `s`. The two parity branches happen to reduce to the same expression, so it evaluates in `O(1)`.

```cpp
using int64 = long long;
class Solution {
public:
    int64 maximumValue(int n, int s, int m) {
        if (n == 1) return s;
        if (n & 1) {
            return s + 1LL * n / 2 * m - (n / 2 - 1);
        }
        return s + 1LL * n / 2 * m - ((n + 1) / 2 - 1);
    }
};
```

## Q3. Minimum Adjacent Swaps to Partition Array

### Solution 1: greedy, two-pass adjacent-swap counting, prefix count of crossings, modular arithmetic

Partition the array with adjacent swaps so that every "small" element (`< a`) ends up on the left and every "large" element (`> b`) ends up on the right, with the middle band left in place. The minimum number of adjacent swaps to gather a marked subsequence to one end while preserving its relative order equals the sum of gaps between each marked element's current index and its destination slot. First pass (right-to-left) sends each large element to the rightmost free slots `j = N-1, N-2, ...`, adding `j - i`. Second pass (left-to-right) sends each small element to the leftmost free slots `j = 0, 1, ...`, adding `i - j`. The two passes are counted independently, but a small element that has large elements sitting to its left must cross each of them, and that single crossing swap is charged by both passes — so subtract `psum`, the number of large elements seen before the current small element, to remove the double count. Everything is kept mod `1e9 + 7`.

```cpp
const int MOD = 1e9 + 7;
class Solution {
public:
    int minAdjacentSwaps(vector<int>& nums, int a, int b) {
        int ans = 0, N = nums.size(), psum = 0;
        for (int i = N - 1, j = N - 1; i >= 0; --i) {
            if (nums[i] > b) {
                ans += j - i;
                ans %= MOD;
                j--;
            }
        }
        for (int i = 0, j = 0; i < N; ++i) {
            if (nums[i] < a) {
                ans += i - j;
                ans %= MOD;
                ans = (ans - psum + MOD) % MOD;
                j++;
            } else if (nums[i] > b) {
                psum++;
            }
        }
        return ans;
    }
};
```

## Q4. Minimum Cost to Convert String III

### Solution 1: dynamic programming over prefixes, wildcard pattern matching, interval cover

`dp[i]` is the minimum cost to transform the first `i` characters of `source` into the first `i` of `target`. Two kinds of transitions extend a prefix. The free identity move keeps a character when `source[i] == target[i]`, giving `dp[i + 1] = dp[i]`. A rule `(pattern, replacement)` covers a fixed-length window; applied so it ends at index `i` (starting at `x = i - len + 1`) it is valid only when, at every offset, `replacement` matches `target` there and every non-`*` character of `pattern` matches `source` there — a `*` is a wildcard that matches any source character. Its cost is `costs[j]` plus the number of wildcards `A[j]` in the pattern (each `*` adds one), so `dp[i + 1] = min(dp[i + 1], dp[x] + costs[j] + A[j])`. The answer is `dp[N]`, or `-1` if it stays `INF`.

```cpp
const int INF = numeric_limits<int>::max();
class Solution {
private:
    bool isValid(const string &pattern, const string &replacement, const string &source, const string &target, int start) {
        int N = pattern.size();
        for (int i = 0; i < N; ++i) {
            if (replacement[i] != target[start + i]) return false;
            if (pattern[i] == '*') continue;
            if (pattern[i] != source[start + i]) return false;
        }
        return true;
    }
public:
    int minCost(string source, string target, vector<vector<string>>& rules, vector<int>& costs) {
        int N = source.size(), M = rules.size();
        vector<int> A(M, 0);
        for (int i = 0; i < M; ++i) {
            A[i] = count(rules[i][0].begin(), rules[i][0].end(), '*');
        }
        vector<int> dp(N + 1, INF);
        dp[0] = 0;
        for (int i = 0; i < N; ++i) {
            if (source[i] == target[i]) {
                dp[i + 1] = dp[i];
            }
            for (int j = 0; j < M; ++j) {
                string pat = rules[j][0], replacement = rules[j][1];
                int len = pat.size();
                int x = i - len + 1;
                if (x < 0) continue;
                if (dp[x] == INF) continue;
                if (!isValid(pat, replacement, source, target, x)) continue;
                int cost = costs[j] + A[j];
                dp[i + 1] = min(dp[i + 1], dp[x] + cost);
            }
        }
        return dp[N] != INF ? dp[N] : -1;
    }
};
```

# Leetcode Weekly Contest 511

## Q1. Even Number of Knight Moves

### Solution 1: BFS, level-order traversal, parity, bipartite graph

Level-by-level BFS from the start square, toggling a parity bit after each layer, and only testing the target on even layers (zero moves included, so start == target is immediately true). The knight's move graph on a chessboard is bipartite — every move flips the square's color — so each square is only ever reachable at one parity of move count; that is what makes a single shared `vis` array safe even though it is only marked for squares discovered from even layers (the odd-parity squares). Once every odd-parity square has been marked the queue drains, and the target was reachable in an even number of moves exactly when it appeared on an even layer, i.e. when it lies in the start's color class. The board is fixed 8x8, so the whole search is O(1).

```cpp
static const int dr[8] = {2, 2, -2, -2, 1, 1, -1, -1};
static const int dc[8] = {1, -1, 1, -1, 2, -2, 2, -2};
class Solution {
private:
    bool vis[8][8];
    bool inBounds(int r, int c) {
        return r >= 0 && r < 8 && c >= 0 && c < 8;
    }
public:
    bool canReach(vector<int>& start, vector<int>& target) {
        fill(&vis[0][0], &vis[0][0] + 8 * 8, false);
        queue<pair<int, int>> q;
        q.emplace(start[0], start[1]);
        int step = 0;
        while (!q.empty()) {
            int sz = q.size();
            for (int k = 0; k < sz; ++k) {
                auto [r, c] = q.front();
                q.pop();
                if (step == 0 && r == target[0] && c == target[1]) {
                    return true;
                }
                for (int i = 0; i < 8; ++i) {
                    int nr = r + dr[i], nc = c + dc[i];
                    if (!inBounds(nr, nc)) continue;
                    if (vis[nr][nc]) continue;
                    q.emplace(nr, nc);
                    if (step == 0) {
                        vis[nr][nc] = true;
                    }
                }                
            }
            step ^= 1;
        }
        return false;
    }
};
```

## Q2. Count Dominant Nodes in a Binary Tree

### Solution 1: postorder DFS, subtree maximum, binary tree

A node is dominant when its value is at least the maximum of its left subtree and at least the maximum of its right subtree — equivalently, when it is the maximum of its own subtree. A single postorder DFS returns a pair per subtree: the count of dominant nodes inside it and its maximum value. At each node, sum the children's counts, add one if `val >= lmax && val >= rmax` (empty children report max 0, which never blocks since values are positive), and pass up `max(lmax, rmax, val)`. O(n) time, one pass.

```cpp
class Solution {
private:
    pair<int, int> dfs(TreeNode* root) {
        int ans = 0;
        if (!root) return {0, 0};
        auto [lans, lmax] = dfs(root -> left);
        auto [rans, rmax] = dfs(root -> right);
        int val = root -> val;
        ans += lans + rans;
        if (val >= lmax && val >= rmax) ans++;
        int mx = max({lmax, rmax, val});
        return {ans, mx};
    }
public:
    int countDominantNodes(TreeNode* root) {
        auto [ans, _] = dfs(root);
        return ans;
    }
};
```

## Q3. Transform Binary String Using Subsequence Sort

### Solution 1: greedy, prefix counts, binary string, wildcard assignment, exchange argument

Sorting a subsequence of a binary string can only move zeros leftward and ones rightward, so a concrete target `t` is reachable from `s` exactly when it has the same number of ones and every prefix of `t` contains at most as many ones as the same prefix of `s`. With `?` wildcards, `needed = stotal - total` extra ones must be assigned to question marks, and the best strategy is to push them as far right as possible to keep the target's prefix one-counts minimal: a `?` is turned into a one only when it is forced, i.e. when the question marks remaining after it could no longer absorb all `needed` ones. One left-to-right scan per query string maintains the prefix one-counts of `s` and of the greedily-resolved target, failing if the target's prefix count ever exceeds `s`'s or if `needed` ones could not all be placed (too many ones in the target is caught by the final prefix comparison). O(N) per string, O(N * M) overall.

```cpp
class Solution {
public:
    vector<bool> transformStr(string s, vector<string>& strs) {
        int N = s.size(), M = strs.size();
        vector<bool> ans(M, true);
        int stotal = count(s.begin(), s.end(), '1');
        for (int i = 0; i < M; ++i) {
            string target = strs[i];
            int total = count(target.begin(), target.end(), '1');
            int pref_target = 0, pref = 0;
            int questionsRemained = count(target.begin(), target.end(), '?');
            int needed = stotal - total;
            for (int j = 0; j < N; ++j) {
                if (s[j] == '1') pref++;
                if (target[j] == '1') {
                    pref_target++;
                } else if (target[j] == '?') {
                    questionsRemained--;
                    if (needed > questionsRemained) {
                        pref_target++;
                        needed--;
                    }
                }
                if (pref_target > pref) {
                    ans[i] = false;
                }
            }
            if (needed > 0) {
                ans[i] = false;
            }
        }
        return ans;
    }
};
```

## Q4. Minimum Number of String Groups Through Transformations

### Solution 1: rolling hash, minimal rotation, canonical form, cyclic strings, even-odd decomposition

Two words belong to the same group exactly when the subsequence of characters at even indices and the subsequence at odd indices are each cyclic rotations of the other word's corresponding subsequence, so grouping reduces to counting distinct canonical forms of the pair (even subsequence, odd subsequence) up to rotation. The canonical fingerprint is computed with a rolling hash: `calcHash` doubles the string `s + s`, hashes the first window of length `m`, then slides the window one position at a time (multiply by `p`, subtract the departing character times `p^m`, add the arriving character) to visit all `m` rotations in O(m), returning the minimum hash as the rotation-invariant signature. Each word contributes the pair `(minRotHash(even), minRotHash(odd))` to a set, and the answer is the set's size. Single hash mod 1e9+7, so collisions are technically possible but unlikely; O(total length) overall.

```cpp
using int64 = long long;
const int p = 31, MOD = 1e9 + 7;
class Solution {
private:
    int64 exponentiation(int64 b, int64 p, int64 m) {
        int64 res = 1;
        while (p > 0) {
            if (p & 1) res = (res * b) % m;
            b = (b * b) % m;
            p >>= 1;
        }
        return res;
    }
    int64 calcHash(string &s) {
        int m = s.size();
        string doubled = s + s;
        int64 curHash = 0;
        int64 mul = exponentiation(p, m, MOD);
        for (int i = 0; i < m; ++i) {
            curHash = (curHash * p + (doubled[i] - 'a')) % MOD;
        }
        int64 minHash = curHash;
        for (int i = 1; i < m; ++i) {
            curHash = (curHash * p) % MOD;
            int64 subtract = ((doubled[i - 1] - 'a') * mul) % MOD;
            curHash = (curHash - subtract + MOD) % MOD;
            curHash = (curHash + (doubled[i + m - 1] - 'a')) % MOD;
            minHash = min(minHash, curHash);
        }
        return minHash;
    }
public:
    int minimumGroups(vector<string>& words) {
        set<pair<int, int>> seen;
        for (const string& word : words) {
            string even, odd;
            int N = word.size();
            for (int i = 0; i < N; ++i) {
                if (i % 2 == 0) {
                    even += word[i];
                } else {
                    odd += word[i];
                }
            }
            // get min hash of these doubled. 
            int64 evenHash = calcHash(even);
            int64 oddHash = calcHash(odd);
            seen.emplace(evenHash, oddHash);
        }
        return seen.size();
    }
};
```


## 1081. Smallest Subsequence of Distinct Characters

### Solution 1: monotonic stack, greedy, last occurrence index, character used flag

```cpp
class Solution {
public:
    string smallestSubsequence(string s) {
        string ans;
        int N = s.size();
        vector<int> last(26);
        for (int i = 0; i < N; ++i) {
            last[s[i] - 'a'] = i;
        }
        vector<bool> used(26, false);
        for (int i = 0; i < N; ++i) {
            int x = s[i] - 'a';
            if (used[x]) continue;
            while (!ans.empty() && s[i] < ans.back() && last[ans.back() - 'a'] > i) {
                used[ans.back() - 'a'] = false;
                ans.pop_back();
            }
            used[x] = true;
            ans.push_back(s[i]);
        }
        return ans;
    }
};
```

# Leetcode Weekly Contest 512

##

### Solution 1: 

```cpp

```

##

### Solution 1: 

```cpp

```

##

### Solution 1: 

```cpp

```

##

### Solution 1: 

```cpp

```

# Leetcode Weekly Contest 518

## Q1. Count Rotations With Exactly K Equal Adjacent Pairs

### Solution 1: simulation

```cpp
class Solution {
public:
    int countRotations(string s, int k) {
        int N = s.size();
        vector<int> A(N, 0);
        for (int i = 1; i < N; ++i) {
            if (s[i - 1] == s[i]) {
                A[i - 1] = 1;
            }
        }
        char last = s.back();
        int ans = 0;
        for (int i = 0; i < N; ++i) {
            if (i > 0 && s[i - 1] == s[i]) {
                A[i - 1] = 0;
            }
            if (i > 0 && last == s[i - 1]) {
                A.back()++;
            }
            if (i > 0) last = s[i - 1];
            int cur = accumulate(A.begin(), A.end(), 0);
            if (cur == k) ans++;
        }
        return ans;
    }
};
```

## Q2. Count Good Cyclic Rotations

### Solution 1: precomputed sums
```

# Leetcode Biweekly Contest 188

##

### Solution 2: 

```cpp

```

##

### Solution 2: 

```cpp

```

##

### Solution 2: 

```cpp

```

# Leetcode Weekly Contest 513

## Q3. Count of Unfinished Tasks After Each Shift

### Solution 1: 

```cpp
using int64 = long long;
class Solution {
public:
    int countGoodRotations(vector<int>& nums) {
        int N = nums.size();
        int64 pref = 0, suf = 0;
        for (int i = 0; i < N; ++i) {
            if (i < N / 2) {
                pref += nums[i];
            } else {
                suf += nums[i];
            }
        }
        int ans = 0;
        if (pref > suf) ans++;
        for (int i = 0; i + 1 < N; ++i) {
            pref -= nums[i];
            suf += nums[i];
            int idx = (i + N / 2) % N;
            pref += nums[idx];
            suf -= nums[idx];
            if (pref > suf) ans++;
    vector<int> countTasks(vector<int>& tasks, vector<int>& shifts) {
        int N = tasks.size(), M = shifts.size();
        vector<int64> pref(N + 1, 0);
        for (int i = 0; i < N; ++i) {
            pref[i + 1] = pref[i] + tasks[i];
        }
        vector<int> ans(M);
        int64 totalWork = accumulate(tasks.begin(), tasks.end(), 0LL);
        int64 cur = 0;
        for (int i = 0; i < M; ++i) {
            cur += shifts[i];
            if (cur >= totalWork) {
                ans[i] = 0;
                cur = 0;
                continue;
            }
            int j = upper_bound(pref.begin(), pref.end(), cur) - pref.begin() - 1;
            ans[i] = N - j;
        }
        return ans;
    }
};
```

## Q4. Count Subarrays With Even Odd Ratio II

### Solution 1: 

```cpp
using int64 = long long;
template <typename T>
struct FenwickTree {
    vector<T> nodes;
    T neutral;

    FenwickTree() : neutral(T(0)) {}

    void init(int n, T neutral_val = T(0)) {
        neutral = neutral_val;
        nodes.assign(n + 1, neutral);
    }

    void update(int idx, T val) {
        while (idx < (int)nodes.size()) {
            nodes[idx] += val;
            idx += (idx & -idx);
        }
    }

    T query(int idx) {
        T result = neutral;
        while (idx > 0) {
            result += nodes[idx];
            idx -= (idx & -idx);
        }
        return result;
    }

    T query(int left, int right) {
        return right >= left ? query(right) - query(left - 1) : T(0);
    }

    // Returns the index of the k-th element in the fenwick tree, where k is 1-indexed.
    int kth(int k) const {
        int n = nodes.size() - 1;
        int idx = 0;

        int step = 1;
        while ((step << 1) <= n) step <<= 1;

        while (step > 0) {
            int next = idx + step;

            if (next <= n && nodes[next] < k) {
                idx = next;
                k -= nodes[next];
            }

            step >>= 1;
        }

        return idx + 1;
    }
};
class Solution {
public:
    int64 countRatioSubarrays(vector<int>& nums, int a, int b) {
        int N = nums.size();
        vector<int64> pref(N + 1, 0);
        for (int i = 0; i < N; ++i) {
            pref[i + 1] = pref[i];
            if (nums[i] % 2 == 0) {
                pref[i + 1] += b;
            } else {
                pref[i + 1] -= a;
            }
        }
        vector<int64> compressed = pref;
        sort(compressed.begin(), compressed.end());
        compressed.erase(unique(compressed.begin(), compressed.end()), compressed.end());
        int M = compressed.size();
        FenwickTree<int64> seg;
        seg.init(M);
        int64 ans = 0;
        for (int64 x : pref) {
            int i = upper_bound(compressed.begin(), compressed.end(), x) - compressed.begin();
            ans += seg.query(i, M);
            seg.update(i, 1);
        }
        return ans;
    }
};
```

## Q3. Count Robot Groups

### Solution 1: greedy, two pointers

```cpp
class Solution {
public:
    int countGroups(vector<int>& position, vector<int>& speed, int distance) {
        vector<int> A;
        int N = position.size();
        vector<bool> unmerged(N, true);
        int last = speed.back();
        for (int i = N - 2; i >= 0; --i) {
            if (position[i + 1] - position[i] <= distance) {
                unmerged[i] = false;
            }
            if (speed[i] > last) {
                unmerged[i] = false;
            }
            if (unmerged[i]) {
                last = speed[i];
            }
        }
        int ans = accumulate(unmerged.begin(), unmerged.end(), 0);
        return ans;
    }
};
```

## Q4. Minimum Cost Path With At Most K Turns

### Solution 1: dynamic programming, grid, shortest path

```cpp
const int INF = numeric_limits<int>::max();
class Solution {
private:
    int K, R, C;
    vector<vector<int>> grid;
    vector<vector<vector<vector<int>>>> dp;
    int dr[4] = {0, 1, 0, -1};
    int dc[4] = {1, 0, -1, 0};
    int dfs(int r, int c, int t, int d) {
        if (r == R - 1 && c == C - 1) return 0;
        if (dp[r][c][t][d] != -1) return dp[r][c][t][d];
        int ans = INF;
        for (int nd = 0; nd < 4; ++nd) {
            int nr = r + dr[nd];
            int nc = c + dc[nd];
            if (nr < 0 || nr >= R || nc < 0 || nc >= C) continue;
            int newTurn = t + (d != 4 && nd != d);
            if (newTurn > K) continue;
            int next = dfs(nr, nc, newTurn, nd);
            if (next == INF) continue;
            ans = min(ans, grid[nr][nc] + next);
        }
        return dp[r][c][t][d] = ans;
    }
public:
    int minCost(vector<vector<int>>& A, int k) {
        grid = A;
        R = grid.size(), C = grid[0].size(), K = k;
        dp.assign(R, vector<vector<vector<int>>>(C, vector<vector<int>>(k + 1, vector<int>(5, -1))));
        int ans = dfs(0, 0, 0, 4);
        if (ans == INF) return -1;
        return ans + grid[0][0];
    }
};
```
# Leetcode Weekly Contest 526

## Q2. Minimize the Maximum Value of GCD-Connected Array

### Solution 1: 

```cpp

class Solution {
public:
    long long minimumMaxValue(int n, int index, int value) {
        if (value == 1) return -1;

        // Find the smallest prime factor of value.
        int p = value;
        for (int i = 2; 1LL * i * i <= value; i++) {
            if (value % i == 0) {
                p = i;
                break;
            }
        }

        // Check whether enough elements can exist
        // before nums[index].
        if (2LL * index > value - p) {
            return -1;
        }

        // Number of elements after nums[index].
        long long right = n - index - 1LL;

        if (right == 0) return value;

        // First successor is value + p.
        // Every subsequent element increases by 2.
        return 1LL * value + p + 2 * (right - 1);
    }
};
```

## Q3. Minimum Operations to Sort With Locked Indices

### Solution 1: 

```cpp
class Solution {
public:
    int minOperations(vector<int>& nums, vector<int>& locked, int k) {
        int n = nums.size();

        // Step 1: Identify indices that must be unlocked.
        vector<bool> need(n, false);
        int maxSeen = 0;

        for (int i = 0; i < n - 1; i++) {
            maxSeen = max(maxSeen, nums[i]);

            if (maxSeen > i + 1) {
                need[i] = true;
                need[i + 1] = true;
            }
        }

        // Step 2: Count required unlock operations.
        int unlocks = 0;

        for (int i = 0; i < n; i++) {
            if (need[i] && locked[i] == 1) {
                unlocks++;
            }
        }

        if (unlocks > k) return -1;

        // Step 3: Count inversions using a Fenwick Tree.
        vector<int> bit(n + 1, 0);
        int inversions = 0;

        for (int i = 0; i < n; i++) {
            int x = nums[i];

            // Count previously seen values <= x.
            int seen = 0;
            for (int j = x; j > 0; j -= j & -j) {
                seen += bit[j];
            }

            // Previously seen values greater than x.
            inversions += i - seen;

            // Insert x into the Fenwick Tree.
            for (int j = x; j <= n; j += j & -j) {
                bit[j]++;
            }
        }

        return unlocks + inversions;
    }
};
```

## Q4. Minimum Cost Path With Even XOR Parity

### Solution 1: greedy, parity

```cpp

class Solution {
public:
    int minActivationCost(vector<vector<int>>& edges,
                          vector<int>& values) {
        int n = values.size();

        // 0 = even popcount, 1 = odd popcount
        vector<int> parity(n);

        for (int i = 0; i < n; i++) {
            parity[i] = __builtin_popcount(values[i]) % 2;
        }

        // Cheapest edge to a parity-1 neighbor
        // for each parity-0 node.
        vector<long long> best(n, LLONG_MAX);

        long long ans = LLONG_MAX;

        for (const auto& e : edges) {
            int u = e[0], v = e[1];
            long long cost = e[2];

            // Case 1: A balanced path using one edge.
            if (parity[u] == parity[v]) {
                ans = min(ans, cost);
            }
            else {
                // Case 2: A path of parity 1 -> 0 -> 1.
                int center = (parity[u] == 0) ? u : v;

                if (best[center] != LLONG_MAX) {
                    ans = min(ans, best[center] + cost);
                }

                best[center] = min(best[center], cost);
            }
        }

        return ans == LLONG_MAX ? -1 : (int)ans;
    }
};
```

# Leetcode Weekly Contest 527

## Q2

### Solution 1: prefix matching, suffix frequency counts

```cpp
class Solution {
public:
    int countSuffix(vector<int>& nums, vector<int>& target) {
        int N = nums.size();
        map<int, int> delta_freq;
        int diff = 0, ans = 0;
        vector<bool> pref_match(N + 1, false);
        pref_match[0] = true;
        for (int i = 0; i < N && nums[i] == target[i]; ++i) {
            pref_match[i + 1] = true;
        }
        for (int i = N - 1; i >= 0; --i) {
            if (i + 1 < N && target[i] < target[i + 1]) {
                break;
            }
            delta_freq[nums[i]]++;
            if (delta_freq[nums[i]] == 1) {
                diff++;
            } else if (delta_freq[nums[i]] == 0) {
                diff--;
            }
            delta_freq[target[i]]--;
            if (delta_freq[target[i]] == -1) {
                diff++;
            } else if (delta_freq[target[i]] == 0) {
                diff--;
            }
            if (diff == 0 && pref_match[i]) {
                ans++;
            }
        }
        return ans;
    }
};
```

## Q3

### Solution 1: tree dynamic programming, subtree sizes

```cpp
using int64 = long long;
const int64 INF = numeric_limits<int64>::max();
class Solution {
private:
    string colors;
    vector<int> sz;
    vector<int64> dp[3];
    vector<vector<int>> adj;
    void dfs(int u, int p = -1) {
        sz[u] = 1;
        int64 state1 = 0, state01 = 0;
        for (int v : adj[u]) {
            if (v == p) continue;
            dfs(v, u);
            state1 += dp[1][v];
            state01 += min(dp[0][v], dp[1][v]);
            sz[u] += sz[v];
        }
        // red root
        int red_cost = colors[u] != 'R' ? sz[u] : 0;
        int blue_cost = colors[u] != 'B' ? sz[u] : 0;
        dp[0][u] = state01 + red_cost;
        // entire subtree is blue
        dp[1][u] = state1 + blue_cost;
        // blue root, one red component
        for (int v : adj[u]) {
            if (v == p) continue;
            int64 cand = min(dp[0][v], dp[2][v]) + state1 - dp[1][v] + blue_cost;
            dp[2][u] = min(dp[2][u], cand);
        }
    }
public:
    int64 minCost(int n, string color, vector<vector<int>>& edges) {
        colors = color;
        for (int i = 0; i < 3; ++i) {
            dp[i].assign(n, INF);
        }
        sz.assign(n, 0);
        adj.assign(n, vector<int>());
        for (const auto &edge : edges) {
            int u = edge[0], v = edge[1];
            adj[u].emplace_back(v);
            adj[v].emplace_back(u);
        }
        dfs(0);
        return min({dp[0][0], dp[1][0], dp[2][0]});
    }
};
```

## Q4

### Solution 1: Z algorithm, sliding window, frequency counts

```cpp
template <typename T>
vector<int> z_algorithm(const T& s) {
    int n = s.size();
    vector<int> z(n, 0);
    int left = 0, right = 0;

    for (int i = 1; i < n; ++i) {
        if (i > right) {
            left = right = i;

            while (right < n && s[right - left] == s[right]) {
                right++;
            }

            z[i] = right - left;
            right--;
        } else {
            int k = i - left;

            if (z[k] < right - i + 1) {
                z[i] = z[k];
            } else {
                left = i;

                while (right < n && s[right - left] == s[right]) {
                    right++;
                }

                z[i] = right - left;
                right--;
            }
        }
    }

    return z;
}
class Solution {
public:
    vector<int> countSuffix(vector<int>& nums, vector<int>& target) {
        int N = nums.size(), M = target.size();
        int K = M - N + 1;
        vector<int> ans(K, 0);
        vector<int> arr = nums;
        arr.emplace_back(0);
        arr.insert(arr.end(), target.begin(), target.end());
        vector<int> z_arr = z_algorithm(arr);
        map<int, int> delta_freq;
        int diff = 0;
        vector<int> dec(M, 1);
        for (int j = 1; j < M; ++j) {
            if (target[j - 1] >= target[j]) {
                dec[j] = dec[j - 1] + 1;
            }
        }
        auto update = [&](int x, int delta) {
            diff -= (delta_freq[x] != 0);
            delta_freq[x] += delta;
            diff += (delta_freq[x] != 0);
        };
        for (int i = 0; i < N; ++i) {
            update(nums[i], 1);
            update(target[i], -1);
        }
        for (int k = 0; k < K; ++k) {
            if (diff == 0) {
                int pref_i = z_arr[N + 1 + k];
                int suf_i = min(N, dec[N + k - 1]);
                int hi = min(pref_i, N - 1);
                int lo = N - suf_i;
                ans[k] = max(0, hi - lo + 1);
            }
            update(target[k], 1);
            if (N + k < M) update(target[N + k], -1);
        }
        return ans;
    }
};
```

# Leetcode Weekly Contest 528

##

### Solution 1: 

```cpp
const int INF = numeric_limits<int>::max();
class Solution {
private:
    vector<vector<int>> adj;
    vector<int> score, op;
    int N;
    int dfs(int u) {
        int cur = score[u];
        int minval = INF;
        for (int v : adj[u]) {
            int val = dfs(v);
            cur += val;
            minval = min(minval, val);
        }
        if (adj[u].empty()) {
            return cur;
        }
        if (op[u] == 1 || minval < 0) {
            cur -= minval;
        }
        return cur;
    }
public:
    
    int maxScore(vector<int>& parent, vector<int>& A, vector<int>& B) {
        N = parent.size();
        adj.assign(N, vector<int>());
        for (int i = 1; i < N; ++i) {
            adj[parent[i]].emplace_back(i);
        }
        op = A, score = B;
        int ans = dfs(0);
        return ans;
    }
};
```

##

### Solution 1: 

```cpp
using int64 = long long;
const int64 INF = numeric_limits<int64>::max();
class Solution {
private:
    vector<int64> A, dp;
    int64 dfs(int i) {
        int N = A.size();
        if (i >= N) return 0;
        if (dp[i] != -INF) return dp[i];
        int64 ans = -INF;
        // take 1
        int64 take = A[i];
        if (take % 3 == 0) {
            ans = max(ans, take - dfs(i + 1));
        } else {
            ans = max(ans, take + dfs(i + 1));
        }
        // take 2
        if (i + 1 >= N) return dp[i] = ans;
        take += A[i + 1];
        if (take % 3 == 0) {
            ans = max(ans, take - dfs(i + 2));
        } else {
            ans = max(ans, take + dfs(i + 2));
        }
        return dp[i] = ans;
    }
public:
    int64 maxDifference(vector<int>& nums) {
        A = vector<int64>(nums.begin(), nums.end());
        dp.assign(A.size(), -INF);
        dfs(0);
        return dp[0];
    }
};
```

##

### Solution 1: 

```cpp
using int64 = long long;
const int MAXN = 1e6 + 5;
class Solution {
public:
    int64 countConsistent(vector<int>& nums) {
        int N = nums.size();
        int64 ans = 0;
        vector<int> last(MAXN, -1);
        vector<pair<int, int64>> prv, cur;
        for (int i = 0; i < N; ++i) {
            cur.clear();
            int val = nums[i];
            last[val] = i;
            cur.emplace_back(val, 1);
            for (auto &[v, cnt] : prv) {
                val &= v;
                if (val != cur.back().first) {
                    cur.emplace_back(val, cnt);
                } else {
                    cur.back().second += cnt;
                }
            }
            int j = i;
            for (auto &[v, cnt] : cur) {
                int l = j - cnt + 1; // inclusive [l, j]
                int cand = min(j, last[v]) - l + 1;
                ans += max(0, cand);
                j = l - 1;
            }
            swap(prv, cur);
        }
        return ans;
    }
};
```

# Leetcode Biweekly Contest 196

## Q2

### Solution 1: sorting, greedy

Sort the three values so that `a >= b >= c`. The two candidate ranges are the middle value `b` and the difference between the largest and smallest values `a - c`; return the smaller one.

Time complexity: `O(1)`. Space complexity: `O(1)`.

```cpp
class Solution {
public:
    int minRange(int a, int b, int c) {
        if (a < b) swap(a, b);
        if (a < c) swap(a, c);
        if (b < c) swap(b, c);
        return min(b, a - c);
    }
};
```

## Q3

### Solution 1: dynamic programming, prefix minima

Let `dp[i][j]` be the minimum cost to make the prefix ending at index `i` strictly increasing with final value `j`. Scan candidate values in increasing order, maintaining the minimum previous cost over values smaller than `j`. Build `dp2` from right to left in the same way to represent strictly decreasing suffixes starting at value `j`.

Try every interior index and value as the mountain peak. Combine `dp[i][j]` and `dp2[i][j]`, subtracting `abs(nums[i] - j)` because the peak's cost was counted twice. Arrays with fewer than three elements cannot form a mountain.

For `N = nums.size()` and `V = max(nums) + N`, time and space complexity are both `O(N * V)`.

```cpp
const int INF = numeric_limits<int>::max();
class Solution {
public:
    int minOperations(vector<int>& nums) {
        int N = nums.size();
        if (N < 3) return -1;
        int mx = *max_element(nums.begin(), nums.end()) + N;
        vector<vector<int>> dp(N, vector<int>(mx + 1, INF));
        for (int i = 1; i <= mx; ++i) {
            dp[0][i] = abs(nums[0] - i);
        }
        for (int i = 1; i < N; ++i) {
            int best = INF;
            for (int j = 1; j <= mx; ++j) {
                if (best != INF) dp[i][j] = best + abs(nums[i] - j);
                best = min(best, dp[i - 1][j]);
            }
        }
        int ans = INF;
        vector<vector<int>> dp2(N, vector<int>(mx + 1, INF));
        for (int i = 1; i <= mx; ++i) {
            dp2[N - 1][i] = abs(nums[N - 1] - i);
        }
        for (int i = N - 2; i >= 0; --i) {
            int best = INF;
            for (int j = 1; j <= mx; ++j) {
                if (best != INF) dp2[i][j] = best + abs(nums[i] - j);
                best = min(best, dp2[i + 1][j]);
            }
        }
        for (int i = 1; i + 1 < N; ++i) {
            for (int j = 1; j <= mx; ++j) {
                if (dp[i][j] == INF || dp2[i][j] == INF) continue;
                int cand = dp[i][j] + dp2[i][j] - abs(nums[i] - j);
                ans = min(ans, cand);
            }
        }
        return ans;
    }
};
```

## Q4

### Solution 1: sliding window, bitmask compression, SOS DP

Maintain the count of each bit in a sliding window of length `k`. A bit belongs to the window's AND exactly when its count is `k`. If any window has AND zero, return `-1`; otherwise, the selected bits must intersect every window's AND mask.

Compress the bit positions appearing in at least one window mask. Initially mark the window masks in `res`, then propagate marks to supersets using SOS DP. Thus, `res[mask]` indicates whether some window mask is a subset of `mask`. Treat `mask` as the bits to exclude: it is valid exactly when `res[mask]` is false, since no window then loses all its bits. Minimize the number of remaining bits, `M - popcount(mask)`.

For `B = 21` and `M` relevant bit positions, time complexity is `O(N * B + B * 2^M)` and space complexity is `O(N + B + 2^M)`.

```cpp
class Solution {
private:
    int B;
    void update(int x, int delta, vector<int> &dp) {
        for (int b = 0; b < B; ++b) {
            if (x & (1 << b)) {
                dp[b] += delta;
            }
        }
    }
public:
    int minSetBits(vector<int>& nums, int k) {
        int N = nums.size();
        B = 21;
        vector<int> dp(B, 0);
        for (int i = 0; i < k; ++i) {
            update(nums[i], 1, dp);
        }
        vector<int> windows;
        int allBits = 0;
        for (int i = 0; i <= N - k; ++i) {
            int x = 0;
            for (int b = 0; b < B; ++b) {
                if (dp[b] == k) {
                    x |= (1 << b);
                }
            }
            if (!x) return -1;
            windows.emplace_back(x);
            allBits |= x;
            if (i < N - k) {
                update(nums[i], -1, dp);
                update(nums[i + k], 1, dp);
            }
        }
        vector<int> pos;
        for (int b = 0; b < B; ++b) {
            if ((allBits >> b) & 1) {
                pos.emplace_back(b);
            }
        }
        int M = pos.size();
        int total = 1 << M;
        vector<char> res(total, 0);
        for (int x : windows) {
            int mask = 0;
            for (int b = 0; b < M; ++b) {
                if ((x >> pos[b]) & 1) {
                    mask |= (1 << b);
                }
            }
            res[mask] = 1;
        }
        for (int b = 0; b < B; ++b) {
            for (int mask = 0; mask < total; ++mask) {
                if (mask & (1 << b)) {
                    res[mask] |= res[mask ^ (1 << b)];
                }
            }
        }

        int ans = M;

        for (int mask = 0; mask < total; ++mask) {
            if (!res[mask]) {
                int excluded = __builtin_popcount(mask);
                ans = min(ans, M - excluded);
            }
        }
        return ans;
    }
};
```

# Leetcode Weekly Contest 529

## Q2

### Solution 1: greedy, maximal equal runs

Scan the array with two pointers. For each right endpoint `j`, `i` is the start of the contiguous run of equal values ending at `j`. Keeping this run costs `i * nums[i]` to replace the prefix and `(N - j - 1) * nums[j]` to replace the suffix. For a fixed run value, extending the run cannot increase this cost, so considering its longest extent is sufficient. Skip the endpoint cases excluded by the condition and minimize the candidate cost.

Time complexity: `O(N)`. Auxiliary space complexity: `O(1)`; the declared map is unused.

It is a nice example of three algorithmic ideas:
1. Greedy exchange arguments: Proving that complicated operation sequences are unnecessary.
2. Run-length encoding: The answer depends on contiguous groups of equal values, not individual elements.
3. Amortized analysis: Your nested while loop is actually linear time.

```cpp
using int64 = long long;
const int64 INF = numeric_limits<int64>::max();
class Solution {
public:
    int64 minCost(vector<int>& nums) {
        int N = nums.size();
        map<int, vector<int>> buckets;
        int64 ans = INF;
        for (int i = 0, j = 0; j < N; ++j) {
            while (i < j && nums[i] != nums[j]) {
                i++;
            }
            if (i == j && (i == 0 || i == N - 1)) continue;
            int64 cand = 1LL * i * nums[i] + 1LL * (N - j - 1) * nums[j];
            ans = min(ans, cand);
        }
        return ans;
    }
};
```

## Q3

### Solution 1: event simulation, min-heap

Store the directed edges with their signal delays. A min-heap processes signal arrivals in chronological order, starting with an event at time zero for node `0`. Each arrival reduces the receiving node's remaining signal requirement. When that requirement is met for the first time, record the activation time and schedule one signal along each outgoing edge. Ignore later arrivals for an already activated node. Nodes that never receive enough signals retain activation time `-1`.

For `N = n` and `M = edges.size()`, time complexity is `O(N + M * log(M + 2))` and space complexity is `O(N + M)`. Each node sends its outgoing signals at most once. The implementation modifies `requiredSignals` in place.

```cpp
using int64 = long long;
class Solution {
public:
    vector<int64> earliestActivationTimes(int n, vector<vector<int>>& edges, vector<int>& requiredSignals) {
        vector<vector<pair<int, int>>> adj(n, vector<pair<int, int>>());
        for (const auto &edge : edges) {
            int u = edge[0], v = edge[1], d = edge[2];
            adj[u].emplace_back(v, d);
        }
        vector<int64> ans(n, -1);
        priority_queue<pair<int64, int>, vector<pair<int64, int>>, greater<pair<int64, int>>> minheap;
        minheap.emplace(0, 0);
        requiredSignals[0] = 1;
        while (!minheap.empty()) {
            auto [t, u] = minheap.top();
            minheap.pop();
            requiredSignals[u]--;
            if (requiredSignals[u] > 0 || requiredSignals[u] < 0) continue;
            ans[u] = t;
            for (auto [v, w] : adj[u]) {
                minheap.emplace(t + w, v);
            }
        }
        return ans;
    }
};
```

## Q4

### Solution 1: dynamic programming, parity

The two endpoints contribute the fixed cost `nums[0] + nums[N - 1]`. Among the interior elements, track the minimum sum of a selection with even cardinality in `even` and odd cardinality in `odd`. Initially, selecting nothing gives `even = 0`, while `odd` is unreachable. For each interior value, either skip it and retain the current parity, or select it and switch parity. Compute both transitions from the previous states and guard against adding to `INF`.

Return the minimum even-cardinality interior cost plus the endpoint costs.

Time complexity: `O(N)`. Space complexity: `O(1)`.

The main algorithmic takeaway: Dijkstra is not fundamentally about finding paths. Its deeper idea is processing irreversible events in increasing order of time or cost. When the events have nonnegative delays and activation conditions are monotonic, that same technique can solve much richer propagation problems.

```cpp
using int64 = long long;
const int64 INF = numeric_limits<int64>::max();
class Solution {
public:
    int64 minCost(vector<int>& nums) {
        int N = nums.size();
        int64 even = 0, odd = INF;
        for (int i = 1; i + 1 < N; ++i) {
            int64 new_even = min(even, odd != INF ? odd + nums[i] : INF);
            int64 new_odd = min(odd, even + nums[i]);
            even = min(even, new_even);
            odd = min(odd, new_odd);
        }
        return even + nums[0] + nums[N - 1];
    }
};
```
