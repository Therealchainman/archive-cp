# Atcoder 2026 Part 2

# Atcoder Beginner Contest 464

## C - Plumage Palette

### Solution 1: 

```cpp
int N, M;

void solve() {
    cin >> N >> M;
    vector<vector<int>> colorChange(M + 1, vector<int>());
    vector<int> A(N), D(N), B(N), freq(N + 1, 0);
    int ans = 0;
    for (int i = 0; i < N; ++i) {
        cin >> A[i] >> D[i] >> B[i];
        colorChange[D[i]].emplace_back(i);
        freq[A[i]]++;
        if (freq[A[i]] == 1) {
            ans++;
        }
    }
    for (int i = 1; i <= M; ++i) {
        for (int j : colorChange[i]) {
            freq[A[j]]--;
            if (freq[A[j]] == 0) {
                ans--;
            }
            freq[B[j]]++;
            if (freq[B[j]] == 1) {
                ans++;
            }
        }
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

## D - Celester

### Solution 1: 

```cpp
string S;
int N;
vector<int64> X, Y;

void solve() {
    cin >> N >> S;
    X.assign(N, 0);
    Y.assign(N - 1, 0);
    for (int i = 0; i < N; ++i) {
        cin >> X[i];
    }
    for (int i = 0; i < N - 1; ++i) {
        cin >> Y[i];
    }
    vector<int64> dp0(N, 0), dp1(N, 0); // dp0 -> 'S', dp1 -> 'R'
    for (int i = 0; i < N; ++i) {
        int64 costS = S[i] != 'S' ? X[i] : 0;
        int64 costR = S[i] != 'R' ? X[i] : 0;
        dp0[i] = -costS;
        dp1[i] = -costR;
        if (i > 0) {
            dp0[i] = max(dp0[i], dp0[i - 1] - costS);
            dp0[i] = max(dp0[i], dp1[i - 1] - costS + Y[i - 1]);
            dp1[i] = max(dp1[i], dp0[i - 1] - costR);
            dp1[i] = max(dp1[i], dp1[i - 1] - costR);
        }
    }
    int64 ans = max(dp0[N - 1], dp1[N - 1]);
    cout << ans << endl;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    int T;
    cin >> T;
    while (T--) {
        solve();
    }
    return 0;
}
```

## E - Fill-Rect Query

### Solution 1: 2D suffix maximum

Queries are stored at their bottom-right corners.

        c →
      0   1   2   3   4
r   +---+---+---+---+---+
↓ 0 |   |   |   |   |   |
    +---+---+---+---+---+
  1 |   | ? | ← | ← | q5|
    +---+---+---+---+---+
  2 |   | ↑ |   |   |   |
    +---+---+---+---+---+
  3 |   | ↑ |   | q8|   |
    +---+---+---+---+---+
  4 |   | ↑ |   |   |q12|
    +---+---+---+---+---+

For cell ?, look at every query endpoint southeast of it.

best[1][1] = max(
    seed[1][1],
    best[2][1],  // row beneath
    best[1][2]   // column to the right
)

```cpp
int R, C, Q;
vector<vector<char>> grid;

void solve() {
    cin >> R >> C >> Q;
    grid.assign(R, vector<char>(C, 'A'));
    vector<vector<int>> best(R + 1, vector<int>(C + 1, -1));
    vector<char> qvalues(Q, 'A');
    for (int i = 0; i < Q; ++i) {
        int r, c;
        char ch;
        cin >> r >> c >> ch;
        --r, --c;
        best[r][c] = i;
        qvalues[i] = ch;
    }
    for (int r = R - 1; r >= 0; --r) {
        for (int c = C - 1; c >= 0; --c) {
            best[r][c] = max(best[r][c], best[r + 1][c]);
            best[r][c] = max(best[r][c], best[r][c + 1]);
        }
    }
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            if (best[r][c] == -1) cout << 'A';
            else cout << qvalues[best[r][c]];
        }
        cout << endl;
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

## F - Random Vault Heist

### Solution 1: Expected value, combinatorics, random permutation trick, meet-in-the-middle subset-sum counting

A stopped random permutation process solved by conditional expectation over prefix states, with meet-in-the-middle to aggregate valid subsets.

The important reusable pattern is:

Random sequential choice from remaining items
    -> random permutation

Expected final value
    -> sum of expected contributions

Stopping condition based on prefix sum
    -> count valid prefix sets

N <= 40 and subset sums involved
    -> meet-in-the-middle


onditional expectation is used when you do not know the exact value yet, but you know some partial information.

Here, the partial information is:

The robber has already stolen set S.

Once you know that, the next amount is still random, because the robber still chooses one of the remaining safes uniformly.

So instead of saying:

probability * exact value

you say:

probability of reaching this situation * average value from this situation

That average value is the conditional expectation.

What conditional expectation normally means

Normal expectation is:

E[Y] = sum over outcomes:
    P(outcome) * value(outcome)

Conditional expectation is:

E[Y | event happened]

which means:

the expected value of Y, assuming we already know some event happened

for each valid stolen-so-far set S:
    add expected value of the next safe

Given prefix set S, what is the expected next contribution?

The correction is that the editorial does not compute contribution per individual safe. It computes contribution per valid prefix set S, using the expected next amount from the remaining safes.

```cpp
const int64 MOD = 998244353;

int64 exponentiation(int64 b, int64 p, int64 m) {
    int64 res = 1;
    while (p > 0) {
        if (p & 1) res = (res * b) % m;
        b = (b * b) % m;
        p >>= 1;
    }
    return res;
}

int64 inv(int64 i, int64 m) {
    return exponentiation(i, m - 2, m);
}

int64 norm_mod(int64 x) {
    x %= MOD;
    if (x < 0) x += MOD;
    return x;
}

// res[k] = all subset sums using exactly k elements from a.
vector<vector<int64>> generate_subset_sums_by_size(const vector<int64>& a) {
    int n = (int)a.size();
    vector<vector<int64>> res(n + 1);
    res[0].push_back(0);
    for (int64 x : a) {
        for (int k = n - 1; k >= 0; --k) {
            int old_size = (int)res[k].size();
            for (int i = 0; i < old_size; ++i) {
                res[k + 1].push_back(res[k][i] + x);
            }
        }
    }
    return res;
}

void solve() {
    int N;
    int64 X;
    cin >> N >> X;

    vector<int64> A(N);
    int64 total_sum = 0;
    for (int i = 0; i < N; ++i) {
        cin >> A[i];
        total_sum += A[i];
    }

    int h = N / 2;
    vector<int64> left(A.begin(), A.begin() + h);
    vector<int64> right(A.begin() + h, A.end());

    auto left_sums = generate_subset_sums_by_size(left);
    auto right_sums = generate_subset_sums_by_size(right);

    // combinations C(N, k) mod MOD
    vector<vector<int64>> comb(N + 1, vector<int64>(N + 1, 0));
    for (int n = 0; n <= N; ++n) {
        comb[n][0] = 1;
        for (int k = 1; k <= n; ++k) {
            comb[n][k] = (comb[n - 1][k - 1] + comb[n - 1][k]) % MOD;
        }
    }

    // q[k] = 1 / ((N - k) * C(N, k)) for valid prefix size k (k < N)
    vector<int64> q(N + 1, 0);
    for (int k = 0; k < N; ++k) {
        int64 denom = (int64)(N - k) % MOD * comb[N][k] % MOD;
        q[k] = inv(denom, MOD);
    }

    int64 total_sum_mod = norm_mod(total_sum);
    int64 ans = 0;

    for (int right_count = 0; right_count < (int)right_sums.size(); ++right_count) {
        auto& rs = right_sums[right_count];
        sort(rs.begin(), rs.end());

        // prefix sums of sorted right subset sums (mod MOD)
        vector<int64> pref(rs.size() + 1, 0);
        for (int i = 0; i < (int)rs.size(); ++i) {
            pref[i + 1] = (pref[i] + norm_mod(rs[i])) % MOD;
        }

        for (int left_count = 0; left_count < (int)left_sums.size(); ++left_count) {
            int total_count = left_count + right_count;
            if (total_count >= N) continue;

            for (int64 left_sum : left_sums[left_count]) {
                int64 limit = X - left_sum;
                // count right sums sr with sl + sr < X, i.e. sr < limit
                int c = lower_bound(rs.begin(), rs.end(), limit) - rs.begin();
                if (c == 0) continue;

                int64 c_mod = c % MOD;
                int64 left_sum_mod = norm_mod(left_sum);
                // sum over valid S of (A_all - sum(S)) = c*(A_all - sl) - sum(sr)
                int64 numerator_sum =
                    (c_mod * norm_mod(total_sum_mod - left_sum_mod) % MOD - pref[c]) % MOD;
                numerator_sum = norm_mod(numerator_sum);

                ans = (ans + q[total_count] * numerator_sum) % MOD;
            }
        }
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

## G - Celester 2

### Solution 1: 

Why? You can move zeros using:

01 <-> 10

Then once two zeros become adjacent, use:

00 -> 11

So each paired zero-pair increases the number of 1s by 2, which increases happiness by 1.

Therefore:

To increase happiness by x, choose x disjoint pairs of zeros with minimum total distance.

In terms of D, choose x elements, but no two chosen elements can be adjacent, because adjacent distances share a zero.

4. Greedy with priority queue and linked list

Naively this looks like DP on a path, but we need answers for all k, and N is up to 1e6.

The editorial uses a known greedy for minimum-cost matching on a line.

Each D[i] is an edge between two neighboring zeros.

Repeatedly:

Pick the smallest alive D[i].
Add its cost to the operation count.
Increase happiness by 1.
Remove D[i-1], D[i], D[i+1].
Insert a replacement value:
D[i-1] + D[i+1] - D[i]

The replacement is the clever part.

If you picked the middle pair first, but later want to instead use the two outer pairs, the new cost lets you “undo” the earlier choice correctly.

Example:

D = [2, 1, 2]

Pick 1.

Cost so far:

1

Replacement:

2 + 2 - 1 = 3

If you later pick replacement 3, total cost becomes:

1 + 3 = 4

That equals choosing the two outer pairs:

2 + 2 = 4

So the greedy can safely make the locally cheapest choice while still preserving future alternatives.

Really you need to solve for the minimum operations to achieve each additional happiness, so +1, +2, +3, etc.

reduction into this problem. 

You are given `M` elements placed on a 1D number line in increasing order.

Instead of giving the coordinates directly, you are given an array `D`, where:

```text
D[i] = distance between element i and element i + 1
```

You may choose disjoint pairs of elements. Each element can be used in at most one pair.

The cost of choosing a pair is the distance between the two elements on the number line.

For each budget `k = 0, 1, ..., N`, determine the maximum number of disjoint pairs that can be chosen with total cost at most `k`.

ALTERNATIVE:

You are given a weighted path graph with `M` vertices. The edge weight `D[i]` is the distance between vertex `i` and vertex `i + 1`.

A valid selection is a matching: a set of edges such that no two selected edges share an endpoint.

For each budget `k`, find the maximum number of edges that can be selected with total weight at most `k`.


```cpp
void solve() {
    const int INF = 100000000;

    int N;
    string S;
    cin >> N >> S;

    // Pad with a leading 'S' and trailing 'R' so boundary pairs are handled.
    string A = "S" + S + "R";

    // Count "different" adjacent pairs (which already contribute), and record
    // positions where adjacent chars are the same.
    int diffCount = 0;
    vector<int> samePositions;
    for (int i = 0; i <= N; i++) {
        if (A[i] == A[i + 1]) {
            samePositions.emplace_back(i);
        } else {
            diffCount++;
        }
    }

    int happiness = diffCount / 2;

    // Build the gap array D between consecutive "same" positions, padded with
    // INF sentinels on both ends so the greedy never pairs across the border.
    vector<int> D;
    D.emplace_back(INF);
    D.emplace_back(INF);
    for (int i = 1; i < samePositions.size(); i++) {
        D.emplace_back(samePositions[i] - samePositions[i - 1]);
    }
    D.emplace_back(INF);
    D.emplace_back(INF);

    int M = D.size();

    // Doubly linked list over edges + min-heap on cost, with lazy deletion.
    vector<int> nxt(M), prv(M);
    vector<bool> alive(M, true);
    priority_queue<pair<int, int>, vector<pair<int, int>>, greater<pair<int, int>>> minheap;
    for (int i = 0; i < M; i++) {
        prv[i] = i - 1;
        nxt[i] = i + 1;
        minheap.emplace(D[i], i);
    }

    vector<int> ans(N + 1, 0);
    int usedOps = 0;
    ans[0] = happiness;

    int maxHappiness = N / 2;

    // Greedily realize the cheapest improvement; each picked edge merges with
    // its neighbors (slope-trick style D[idx] = D[l] + D[r] - D[idx]).
    while (happiness < maxHappiness) {
        auto [cost, idx] = minheap.top();
        minheap.pop();

        if (!alive[idx]) continue;

        usedOps += cost;
        happiness++;

        ans[usedOps] = max(ans[usedOps], happiness);

        int l = prv[idx];
        int r = nxt[idx];

        D[idx] = D[l] + D[r] - D[idx];
        minheap.emplace(D[idx], idx);

        // Erase both neighbors l and r from the doubly linked list.
        alive[l] = false;
        prv[nxt[l]] = prv[l];
        nxt[prv[l]] = nxt[l];

        alive[r] = false;
        prv[nxt[r]] = prv[r];
        nxt[prv[r]] = nxt[r];
    }

    // Take prefix maximum so ans[k] is the best achievable using at most k ops.
    for (int k = 1; k <= N; k++) {
        ans[k] = max(ans[k], ans[k - 1]);
    }

    for (int k = 0; k <= N; k++) {
        cout << ans[k] << ' ';
    }
    cout << endl;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    int T;
    cin >> T;
    while (T--) {
        solve();
    }
    return 0;
}
```

# Atcoder Beginner Contest 465

## C - Reverse Permutation

### Solution 1: 

```cpp
int N;
string S;
vector<int> ans;

void solve() {
    cin >> N >> S;
    ans.resize(N + 1);
    int idx = N, incr = 0;
    for (int i = N - 1; i >= 0; --i) {
        if (S[i] == 'o') {
            if (incr) {
                idx++;
                idx += i;
            } else {
                idx--;
                idx -= i;
            }
            incr = !incr;
        } else {
            if (incr) {
                idx++;
            } else {
                idx--;
            }
        }
        ans[idx] = i + 1;
    }
    for (int i = 0; i < N; ++i) {
        cout << ans[i] << " ";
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

## D - X to Y

### Solution 1: implicit tree, lca, division.

The key is to draw out it becomes a tree, and you move up or down a branch via dividing by K.
If you write it out correctly you can see it is about finding LCA in a tree.

```cpp
int64 X, Y, K;

void solve() {
    cin >> X >> Y >> K;
    int ans = 0;
    while (X != Y) {
        if (X < Y) {
            swap(X, Y);
        }
        X /= K;
        ans++;
    }
    cout << ans << endl;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    int T;
    cin >> T;
    while (T--) {
        solve();
    }
    return 0;
}
```

## E - Digit Circus

### Solution 1: digit dp, bitmask, remainder modulo 3

```cpp
const int MOD = 998244353;
string N;
// track index, track digits taken, remainder modulo 3, tight bound, zero
int dp[501][1024][3][2][2];

int dfs(int idx, int mask, int rem, int tight, int zero) {
    if (idx == N.size()) {
        if (zero) return 0; // if we have not taken any digit, we cannot form a valid number
        // will do this in a minute.
        bool mul3 = rem == 0;
        bool contains3 = (mask >> 3) & 1;
        bool contains3Digits = __builtin_popcount(mask) == 3;
        int cnt = mul3 + contains3 + contains3Digits;
        return cnt == 1;
    }
    if (dp[idx][mask][rem][tight][zero] != -1) return dp[idx][mask][rem][tight][zero];
    int ans = 0;
    int cur_digit = N[idx] - '0';
    for (int d = 0; d < 10; ++d) {
        if (tight && d > cur_digit) break;
        if (zero && d == 0) {
            ans = (ans + dfs(idx + 1, mask, rem, tight && (d == cur_digit), 1)) % MOD;
            continue;
        }
        int new_mask = mask | (1 << d);
        int new_rem = (rem * 10 + d) % 3;
        int new_tight = tight && (d == cur_digit);
        int new_zero = zero && (d == 0);
        ans = (ans + dfs(idx + 1, new_mask, new_rem, new_tight, new_zero)) % MOD;
    }
    return dp[idx][mask][rem][tight][zero] = ans;
}

void solve() {
    cin >> N;
    fill(&dp[0][0][0][0][0], &dp[500][1024][3][2][2], -1);
    int ans = dfs(0, 0, 0, 1, 1);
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

## F - Sjeltzer

### Solution 1: Inclusion-exclusion principle, 6d prefix sum, flatten 6d to integer coordinate, static 6D range sum query

```cpp
const int MAXN = 1e6 + 5;
int N, Q;
int64 pref[MAXN];
int pow10[6] = {1, 10, 100, 1000, 10000, 100000};

int64 rangeSum(const vector<int>& corners) {
    int idx = 0;
    for (const int d : corners) {
        if (d < 0) return 0;
        idx = idx * 10 + d;
    }
    return pref[idx];
}

int digit(int idx, int dim) {
    return (idx / pow10[5 - dim]) % 10;
}

void solve() {
    cin >> N;
    for (int i = 0; i < N; ++i) {
        string s;
        int v;
        cin >> s >> v;
        int idx = 0;
        for (const char ch : s) {
            idx = idx * 10 + (ch - '0');
        }
        pref[idx] += v;
    }

    // build the 6d prefix sum
    for (int d = 0; d < 6; ++d) {
        for (int i = 1; i < MAXN; ++i) {
            if (digit(i, d) > 0) {
                pref[i] += pref[i - pow10[5 - d]];
            }
        }
    }
    cin >> Q;
    while (Q--) {
        string x, y;
        cin >> x >> y;
        int64 ans = 0;
        bool invalid = false;
        for (int i = 0; i < 6; ++i) {
            if (x[i] > y[i]) {
                invalid = true;
            }
        }
        if (invalid) {
            cout << 0 << endl;
            continue;
        }
        for (int mask = 0; mask < (1 << 6); ++mask) {
            vector<int> corners(6);
            for (int d = 0; d < 6; ++d) {
                if ((mask >> d) & 1) {
                    corners[d] = y[d] - '0';
                } else {
                    corners[d] = x[d] - '0' - 1;
                }
            }
            int64 cand = rangeSum(corners);
            if (__builtin_popcount(mask) % 2 == 0) {
                ans += cand;
            } else {
                ans -= cand;
            }
        }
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

## G - Sum of Mex of Mod of Linear

### Solution 1: dynamic segment tree, modular arithmetic, extended Euclidean algorithm

Change the variable you're summing over.
Instead of following values forward, ask where a target came from.
Use gcd + modular inverse instead of simulation.
Replace many local values with maximal runs.

The hardest insight is realizing that

mex after shifting

is exactly the same thing as

the consecutive run length starting at (-Ck mod M)

Once you see that equivalence, the rest of the solution becomes a data structure problem rather than a modular arithmetic problem.

```cpp
int N, Q;
int64 M, C, K, g;
vector<int64> A;

int64 normMod(int64 x, int64 mod) {
    x %= mod;
    if (x < 0) x += mod;
    return x;
}

int64 extendedEuclidean(int64 a, int64 b, int64 &x, int64 &y) {
    if (b == 0) {
        x = 1;
        y = 0;
        return a;
    }
    int64 x1, y1;
    int64 d = extendedEuclidean(b, a % b, x1, y1);
    x = y1;
    y = x1 - y1 * (a / b);
    return d;
}

// Counts k in [0, K-1] such that C * k ≡ rhs (mod M).
int64 countKForRhs(int64 rhs) {
    rhs = normMod(rhs, M);
    if (rhs % g != 0) return 0;

    int64 C2 = C / g;
    int64 M2 = M / g;
    int64 rhs2 = rhs / g;

    int64 inv, y;
    extendedEuclidean(C2, M2, inv, y);
    inv = normMod(inv, M2);

    // Smallest nonnegative solution modulo M2.
    int64 k0 = (int128)inv * rhs2 % M2;

    // Solutions are k0, k0 + M2, k0 + 2*M2, ...; count how many are < K.
    if (k0 >= K) return 0;
    return (K - 1 - k0) / M2 + 1;
}

// c_x = number of k in [0, K-1] with Ck + x ≡ 0 (mod M), i.e. Ck ≡ -x (mod M).
int64 weightForStart(int64 x) {
    return countKForRhs(-x);
}

struct DynamicSegmentTree {
    struct Node {
        int left = 0;
        int right = 0;
        // Multiplicity of this exact residue (only meaningful at leaves).
        int cnt = 0;
        // Length of consecutive present prefix of this interval.
        int64 left_len = 0;
        // Sum of c_x over consecutive present suffix of this interval.
        int64 right_weight_sum = 0;
        // Sum of c_x * linear_run_length(x) inside this interval.
        int64 res = 0;
    };

    int64 M;
    vector<Node> pool;

    DynamicSegmentTree(int64 M_, int reserveNodes) : M(M_) {
        pool.reserve(max(2, reserveNodes));
        pool.emplace_back(); // index 0, null neutral node
        pool.emplace_back(); // index 1, root
    }

    int newNode() {
        pool.emplace_back();
        return int(pool.size()) - 1;
    }

    void add(int64 pos, int delta) {
        update(1, 0, M - 1, pos, delta);
    }

    void update(int node, int64 lo, int64 hi, int64 pos, int delta) {
        if (lo == hi) {
            Node &cur = pool[node];
            cur.cnt += delta;
            if (cur.cnt > 0) {
                int64 cx = weightForStart(lo);
                cur.left_len = 1;
                cur.right_weight_sum = cx;
                cur.res = cx;
            } else {
                cur.left_len = 0;
                cur.right_weight_sum = 0;
                cur.res = 0;
            }
            return;
        }

        int64 mid = lo + (hi - lo) / 2;
        if (pos <= mid) {
            if (!pool[node].left) pool[node].left = newNode();
            update(pool[node].left, lo, mid, pos, delta);
        } else {
            if (!pool[node].right) pool[node].right = newNode();
            update(pool[node].right, mid + 1, hi, pos, delta);
        }
        pull(node, lo, mid, hi);
    }

    void pull(int node, int64 lo, int64 mid, int64 hi) {
        int L = pool[node].left;
        int R = pool[node].right;

        int64 leftSize = mid - lo + 1;
        int64 rightSize = hi - mid;

        Node &cur = pool[node];
        Node &leftNode = pool[L];
        Node &rightNode = pool[R];

        // Consecutive present prefix of parent.
        cur.left_len = leftNode.left_len;
        if (leftNode.left_len == leftSize) {
            cur.left_len += rightNode.left_len;
        }

        // Weighted consecutive present suffix of parent.
        cur.right_weight_sum = rightNode.right_weight_sum;
        if (rightNode.left_len == rightSize) {
            cur.right_weight_sum += leftNode.right_weight_sum;
        }

        // Internal contribution: children's res plus runs crossing the boundary.
        cur.res = leftNode.res + rightNode.res;
        cur.res += leftNode.right_weight_sum * rightNode.left_len;
    }

    int64 answer() {
        Node &root = pool[1];
        // All residues present: every shifted set is {0,..,M-1}, so mex = M.
        if (root.left_len == M) {
            return root.right_weight_sum * M;
        }
        // Linear answer plus circular wrap correction.
        return root.res + root.left_len * root.right_weight_sum;
    }
};

void solve() {
    cin >> N >> M >> C >> K;
    g = std::gcd(C, M);

    A.resize(N);
    for (int i = 0; i < N; ++i) {
        cin >> A[i];
    }

    cin >> Q;
    vector<pair<int, int64>> queries(Q);
    for (int q = 0; q < Q; ++q) {
        int idx;
        int64 x;
        cin >> idx >> x;
        --idx;
        queries[q] = {idx, x};
    }

    // At most N + Q distinct touched coordinates; sparse depth ~ log2(M) <= ~32.
    int reserveNodes = int((N + Q + 5) * 32LL);
    DynamicSegmentTree seg(M, reserveNodes);

    for (int i = 0; i < N; ++i) {
        seg.add(A[i], +1);
    }

    for (auto [idx, x] : queries) {
        seg.add(A[idx], -1);
        A[idx] = x;
        seg.add(A[idx], +1);
        cout << seg.answer() << endl;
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

# Atcoder Beginner Contest 466

## C - Count Close Pairs

### Solution 1: interactive, two pointers, monotonicity

For each left endpoint `i`, extend the right pointer `j` as long as the query for `(i, j)` returns "Yes". "Close" is monotonic in `j`, so once a pair stops being close it never becomes close again; therefore `j` only moves forward across all `i`, giving O(N) total queries. The number of close pairs with left endpoint `i` is `j - i - 1`.

```cpp
int N;

bool query(int i, int j) {
    cout << "? " << i << " " << j << endl;
    cout.flush();
    string res;
    cin >> res;
    return res == "Yes";
}

void answer(int x) {
    cout << "! " << x << endl;
    cout.flush();
}

void solve() {
    cin >> N;
    int ans = 0;
    for (int i = 1, j = 1; i <= N; ++i) {
        j = max(j, i + 1);
        while (j <= N && query(i, j)) {
            j++;
        }
        ans += j - i - 1;
    }
    answer(ans);
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## D - Placing Rooks

### Solution 1: simulation, last-occurrence tracking

Process the placements in order and record, for each row and column, the index of the last query to touch it (`row[r]`, `col[c]`). A rook placed by query `i` survives only if it is the last placement in both its row and its column, i.e. `row[r] <= i` and `col[c] <= i` (equivalently `row[r] == i` and `col[c] == i`). Count those surviving rooks.

```cpp
int N, M;
vector<int> row, col;

void solve() {
    cin >> N >> M;
    row.assign(N, -1);
    col.assign(N, -1);
    vector<pair<int, int>> queries;
    for (int i = 0; i < M; ++i) {
        int r, c;
        cin >> r >> c;
        --r, --c;
        row[r] = i;
        col[c] = i;
        queries.emplace_back(r, c);
    }
    int ans = 0;
    for (int i = 0; i < M; ++i) {
        auto [r, c] = queries[i];
        if (row[r] <= i && col[c] <= i) ans++;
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

## E - Range Flip

### Solution 1: dynamic programming, segment/state-machine DP, knapsack on K

Start from the baseline sum of all `A[i]` and choose at most `K` disjoint segments to flip, each flip adding `gain = B[i] - A[i]` per covered element. Two rolling states per count `k`: `opened[k]` is the best value while currently inside the `k`-th segment, and `closed[k]` is the best value having finished `k` segments. Each element either extends the open segment or opens a new one (`closed[k-1] + gain`); iterate `k` from high to low so each element is used once. The answer is the best `closed` state plus the baseline.

```cpp
int N, K;
vector<int> A, B;

void solve() {
    cin >> N >> K;
    A.resize(N), B.resize(N);
    for (int i = 0; i < N; ++i) {
        cin >> A[i] >> B[i];
    }
    vector<int64> opened(K + 1, 0), closed(K + 1, 0);
    for (int i = 0; i < N; ++i) {
        int gain = B[i] - A[i];
        for (int k = K; k >= 1; --k) {
            opened[k] = max(opened[k] + gain, closed[k - 1] + gain);
            closed[k] = max(closed[k], opened[k]);
        }
    }
    int64 ans = *max_element(closed.begin(), closed.end());
    ans += accumulate(A.begin(), A.end(), 0LL);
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

## F - Many Mod Calculation

### Solution 1: priority queue, bucketed remainders, harmonic/small-to-large

Maintain the multiset of running values as `(value, count)` buckets in a max-heap, seeded with `(X + 1, 1)`. For each `A[i]`, every bucket whose value exceeds `A[i]` is reduced modulo `A[i]`: a value `v` splits into `v / A[i] * cnt` copies that land exactly on `A[i]` plus, if `v % A[i] != 0`, `cnt` copies at `v % A[i]`. Buckets sharing a value are merged as they surface. Because each reduction at least halves a value, the total work is bounded harmonically. The final answer sums the surviving counts (minus the seed).

```cpp
int N;
int64 X;
vector<int64> A;

void solve() {
    cin >> N >> X;
    A.assign(N, 0);
    for (int i = 0; i < N; ++i) {
        cin >> A[i];
    }
    priority_queue<pair<int64, int64>> maxheap;
    maxheap.emplace(X + 1, 1);
    for (int64 x : A) {
        while (!maxheap.empty() && maxheap.top().first > x) {
            auto [val, cnt] = maxheap.top();
            maxheap.pop();
            while (!maxheap.empty() && maxheap.top().first == val) {
                cnt += maxheap.top().second;
                maxheap.pop();
            }
            maxheap.emplace(x, val / x * cnt);
            if (val % x != 0) {
                maxheap.emplace(val % x, cnt);
            }
        }
    }
    int64 ans = -1;
    while (!maxheap.empty()) {
        auto [val, cnt] = maxheap.top();
        maxheap.pop();
        ans += cnt;
    }
    cout << ans << endl;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    int T;
    cin >> T;
    while (T--) {
        solve();
    }
    return 0;
}
```

# Atcoder Beginner Contest 467

## C - Adjacent Sums (easy)

### Solution 1: 

```cpp
int N, M;
vector<int> A, B;

void solve() {
    cin >> N >> M;
    A.resize(N);
    B.resize(N - 1);
    for (int i = 0; i < N; ++i) {
        cin >> A[i];
    }
    for (int i = 0; i < N - 1; ++i) {
        cin >> B[i];
    }
    int x = 0, ans = 0;
    for (int i = 0; i < N - 1; ++i) {
        int d = A[i] ^ A[i + 1] ^ B[i];
        x ^= d;
        ans += x;
    }
    cout << min(ans, N - ans) << endl;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## D - Concentric Circles

### Solution 1: 

```cpp
int64 px, py, qx, qy, rx, ry, sx, sy;

void solve() {
    cin >> px >> py >> qx >> qy >> rx >> ry >> sx >> sy;
    int64 dx1 = qx - px;
    int64 dy1 = qy - py;
    int64 dx2 = sx - rx;
    int64 dy2 = sy - ry;
    int64 cross = dx1 * dy2 - dy1 * dx2;
    if (cross != 0) {
        cout << "Yes" << endl;
        return;
    }
    int64 midpoint_dx = (rx + sx) - (px + qx);
    int64 midpoint_dy = (ry + sy) - (py + qy);
    int64 dot = dx1 * midpoint_dx + dy1 * midpoint_dy;
    if (dot == 0) {
        cout << "Yes" << endl;
    } else {
        cout << "No" << endl;
    }
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    int T;
    cin >> T;
    while (T--) {
        solve();
    }
    return 0;
}
```

## E - Adjacent Sums (hard)

### Solution 1: 

```cpp
const int64 INF = numeric_limits<int64>::max();
int N, M;
vector<int> A, B;

void solve() {
    cin >> N >> M;
    A.resize(N);
    B.resize(N - 1);
    for (int i = 0; i < N; ++i) {
        cin >> A[i];
    }
    for (int i = 0; i < N - 1; ++i) {
        cin >> B[i];
    }

    vector<int64> C(N - 1);
    for (int i = 0; i < N - 1; ++i) {
        C[i] = (B[i] - A[i] - A[i + 1]) % M;
        if (C[i] < 0) {
            C[i] += M;
        }
    }
    vector<int64> D(N);
    D[0] = 0;
    for (int i = 0; i < N - 1; ++i) {
        D[i + 1] = (C[i] - D[i]) % M;
        if (D[i + 1] < 0) {
            D[i + 1] += M;
        }
    }
    int64 sum = accumulate(D.begin(), D.end(), 0LL);
    vector<pair<int64, int64>> events;
    events.emplace_back(0, 0);
    for (int i = 0; i < N; ++i) {
        if (i % 2 == 0) {
            events.emplace_back(M - D[i], M);
        } else {
            events.emplace_back(D[i], 0);
            events.emplace_back(D[i] + 1, -M);
        }
    }
    sort(events.begin(), events.end());
    int64 ans = INF;
    for (const auto &[x, correction] : events) {
        sum -= correction;
        int64 currentCost = sum + static_cast<int64>(N % 2) * x;
        ans = min(ans, currentCost);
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

# Atcoder Beginner Contest 485

[Problems](https://atcoder.jp/contests/abc485/tasks)

## A - Same Side

### Solution 1: sign check

```cpp
#include <bits/stdc++.h>
using namespace std;

int a, b;

void solve() {
    cin >> a >> b;
    if (a * b > 0) {
        cout << "Yes" << "\n";
    } else {
        cout << "No" << "\n";
    }
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## B - Faucets and Drains

### Solution 1: grid scan, simulation

```cpp
#include <bits/stdc++.h>
using namespace std;

int N, M;

void solve() {
    cin >> N >> M;
    bool isDrain = true;
    int ans = 0;
    for (int i = 0; i < N; ++i) {
        string s;
        cin >> s;
        if (all_of(s.begin(), s.end(), [](char c){ return c == 'x'; })) {
            isDrain = false;
            ans = i + 1;
        }
        for (int j = 0; j < M; ++j) {
            if (isDrain && s[j] == 'x') {
                ans = j + 1;
            }
        }
    }
    if (isDrain) {
        cout << "Drain" << " " << ans << "\n";
    } else {
        cout << "Faucet" << " " << ans << "\n";
    }
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## C - Different Neighbor

### Solution 1: two directional scans, consecutive runs

```cpp
#include <bits/stdc++.h>
using namespace std;

const int INF = numeric_limits<int>::max();
int N;
vector<int> A, ans;

void calc() {
    int prevValue = A[0], cnt = -1;
    for (int i = 0; i < N; ++i) {
        if (A[i] != prevValue) {
            cnt = 0;
            prevValue = A[i];
        }
        if (cnt != -1) {
            ans[i] = min(ans[i], ++cnt);
        }
    }
}

void solve() {
    cin >> N;
    A.resize(N);
    for (int i = 0; i < N; ++i) {
        cin >> A[i];
    }
    ans.assign(N, INF);
    calc();
    reverse(A.begin(), A.end());
    reverse(ans.begin(), ans.end());
    calc();
    reverse(ans.begin(), ans.end());
    for (int i = 0; i < N; ++i) {
        cout << ans[i] << " ";
    }
    cout << "\n";
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## D - ABC|ABC|ABC

### Solution 1: prefix and suffix boundaries, two pointers, sliding window

```cpp
#include <bits/stdc++.h>
using namespace std;
using int64 = long long;

int N;
string S;

void solve() {
    cin >> N >> S;
    int suffix = N - 1;
    vector<bool> vis(3, false);
    while (suffix >= 0) {
        int idx = S[suffix] - 'A';
        vis[idx] = true;
        if (all_of(vis.begin(), vis.end(), [](bool b) { return b; })) break;
        --suffix;
    }
    vis.assign(3, false);
    int prefix = 0;
    while (prefix < N && any_of(vis.begin(), vis.end(), [](bool b) { return !b; })) {
        int idx = S[prefix] - 'A';
        vis[idx] = true;
        ++prefix;
    }
    int64 ans = 0;
    vector<int> count(3, 0);
    for (int i = prefix, j = prefix; i < suffix; ++i) {
        while (j <= suffix && any_of(count.begin(), count.end(), [](int c) { return c == 0; })) {
            int idx_j = S[j] - 'A';
            ++count[idx_j];
            ++j;
        }
        if (any_of(count.begin(), count.end(), [](int c) { return c == 0; })) break;
        int idx_i = S[i] - 'A';
        --count[idx_i];
        ans += suffix - j + 1;
    }
    cout << ans << "\n";
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## E - Colorful Route

### Solution 1: breadth-first search, incoming-color states

```cpp
#include <bits/stdc++.h>
using namespace std;

int N, M;
vector<vector<pair<int, int>>> adj;

int bfs(int src, int dst) {
    queue<pair<int, int>> q;
    q.emplace(src, 0);
    vector<int> firstColor(N, -1);
    vector<bool> vis(N, false);
    int step = 0;
    while (!q.empty()) {
        int sz = q.size();
        while (sz--) {
            auto [u, c] = q.front();
            q.pop();
            if (u == dst) return step;
            if (firstColor[u] == -1) {
                firstColor[u] = c;
                for (auto [v, w] : adj[u]) {
                    if (w == c) continue;
                    q.emplace(v, w);
                }
            } else if (!vis[u] && firstColor[u] != c) {
                vis[u] = true;
                for (auto [v, w] : adj[u]) {
                    if (w == c) continue;
                    q.emplace(v, w);
                }
            }
        }
        ++step;
    }
    return -1;
}

void solve() {
    cin >> N >> M;
    adj.resize(N);
    for (int i = 0; i < M; ++i) {
        int u, v, w;
        cin >> u >> v >> w;
        --u; --v;
        adj[u].emplace_back(v, w);
    }
    int ans = bfs(0, N - 1);
    cout << ans << "\n";
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## F - Big Bridge

### Solution 1: incomplete implementation

The local code only reads the input; the solution is unfinished.

```cpp
#include <bits/stdc++.h>
using namespace std;

int N, M;
vector<pair<int, int>> A;

void solve() {
    cin >> N >> M;
    A.resize(N);
    for (int i = 0; i < N; ++i) {
        cin >> A[i].first >> A[i].second;
    }
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

# Atcoder Beginner Contest 486

[Problems](https://atcoder.jp/contests/abc486/tasks)

## A - Phonetic Alphabet

### Solution 1: character mapping

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

int N;
string S;

void solve() {
    cin >> N >> S;
    for (char c : S) {
        if (c == 'A') {
            cout << "Alpha ";
        } else if (c == 'B') {
            cout << "Bravo ";
        } else {
            cout << "Charlie ";
        }
    }
    cout << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## B - Player Substitution

### Solution 1: simulation, membership array

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

const int MAXN = 101;
int N, M;
bool field[MAXN];

void solve() {
    cin >> N >> M;
    for (int i = 0; i < N; ++i) {
        int x;
        cin >> x;
        field[x] = true;
    }
    for (int i = 0; i < M; ++i) {
        int x, y;
        cin >> x >> y;
        field[x] = false;
        field[y] = true;
    }
    for (int i = 1; i < MAXN; ++i) {
        if (field[i]) {
            cout << i << " ";
        }
    }
    cout << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## C - Skip Lighting

### Solution 1: greedy, simulation

```cpp
#include <bits/stdc++.h>
using namespace std;

int N, K;
string S;
vector<bool> on;

void solve() {
    cin >> N >> K >> S;
    on.assign(N, false);
    int ans = 0;
    for (int i = 0; i < N; ++i) {
        if (S[i] == '.' || on[i]) continue;
        ans++;
        for (int j = i; j < N && S[j] == 'o' && !on[j]; j += K) {
            on[j] = true;
        }
    }
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## D - Monsters

### Solution 1: dynamic programming, minimum cost by level

```cpp
#include <bits/stdc++.h>
using namespace std;
using int64 = long long;

const int64 INF = numeric_limits<int64>::max();
int N;

void solve() {
    cin >> N;
    vector<int64> dp(N, INF);
    dp[0] = 0;
    for (int i = 0; i < N - 1; ++i) {
        int level, strength;
        cin >> level >> strength;
        level--;
        for (int j = N - 1; j > level; --j) {
            if (dp[j - 1] == INF) continue;
            dp[j] = min(dp[j], dp[j - 1] + strength);
        }
    }
    int64 ans = INF;
    int level, strength;
    cin >> level >> strength;
    level--;
    for (int j = level; j < N; ++j) {
        if (dp[j] == INF) continue;
        ans = min(ans, dp[j] + strength);
    }
    if (ans == INF) ans = -1;
    cout << ans << "\n";
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## E - Increasing Walk

### Solution 1: dynamic programming, sorting edges, batched equal-weight updates

```cpp
#include <bits/stdc++.h>
using namespace std;
using int64 = long long;

int N, M;

void solve() {
    cin >> N >> M;
    vector<int64> dp(N, 0), ndp(N, 0);
    vector<tuple<int, int, int>> edges;
    for (int i = 0; i < M; ++i) {
        int u, v, w;
        cin >> u >> v >> w;
        u--; v--;
        edges.emplace_back(w, u, v);
    }
    sort(edges.begin(), edges.end());
    int64 last_w = 0;
    vector<int> nodes;
    for (const auto &[w, u, v] : edges) {
        if (w > last_w) {
            for (int n : nodes) {
                dp[n] = max(dp[n], ndp[n]);
            }
            nodes.clear();
            last_w = w;
        }
        ndp[u] = max(ndp[u], dp[v] + w);
        ndp[v] = max(ndp[v], dp[u] + w);
        nodes.emplace_back(u);
        nodes.emplace_back(v);
    }
    for (int n : nodes) {
        dp[n] = max(dp[n], ndp[n]);
    }
    int64 ans = *max_element(dp.begin(), dp.end());
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int T;
    cin >> T;
    while (T--) {
        solve();
    }
    return 0;
}
```

## F - Increasing Diversity

### Solution 1: greedy, stack, arithmetic progressions, binary search

```cpp
#include <bits/stdc++.h>
using namespace std;
using int64 = long long;
using int128 = __int128_t;

int N;
int64 M;

void solve() {
    cin >> N >> M;
    vector<pair<int64, int64>> items(N);
    for (int i = 0; i < N; ++i) {
        int a, b;
        cin >> a >> b;
        items[i] = {a, b};
    }
    sort(items.begin(), items.end());
    vector<pair<int64, int64>> st;
    vector<pair<int64, int64>> costs;
    auto fill = [&](int64 pos, int64 k) {
        while (k > 0 && !st.empty()) {
            auto &[a, cnt] = st.back();

            int64 take = min(k, cnt);
            int64 cost = pos - a;

            costs.emplace_back(cost, cost + take - 1);

            pos += take;
            k -= take;
            cnt -= take;

            if (cnt == 0)
                st.pop_back();
        }
    };
    int64 totalExtra = 0;
    for (int i = 0; i < N; ++i) {
        auto [a, b] = items[i];

        if (b > 1) {
            st.emplace_back(a, b - 1);
            totalExtra += b - 1;
        }

        if (i + 1 < N) {
            int64 gap = items[i + 1].first - a - 1;
            fill(a + 1, gap);
        } else {
            fill(a + 1, totalExtra);
        }
    }
    // Return {sum of costs <= x, number of costs <= x}.
    auto calc = [&](int64 x) {
        int128 sum = 0;
        int64 cnt = 0;

        for (auto [l, r] : costs) {
            int64 t = min(r, x);

            if (t < l)
                continue;

            int64 k = t - l + 1;

            sum += (int128)(l + t) * k / 2;
            cnt += k;
        }

        return make_pair(sum, cnt);
    };

    int64 lo = 0, hi = M;

    while (lo < hi) {
        int64 mid = lo + (hi - lo + 1) / 2;

        if (calc(mid).first <= M)
            lo = mid;
        else
            hi = mid - 1;
    }

    auto [spent, cnt] = calc(lo);

    int64 remaining = M - (int64)spent;

    int64 available = calc(lo + 1).second - cnt;

    cnt += min(available, remaining / (lo + 1));

    cout << N + cnt << '\n';

}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int T;
    cin >> T;
    while (T--) {
        solve();
    }
    return 0;
}
```

# Atcoder Beginner Contest 487

[Contest problems](https://atcoder.jp/contests/abc487/tasks)

## A - Inch

### Solution 1: integer comparison

Compare `254 * A` and `100 * B` to convert inches to centimeters with integer arithmetic. Time and space are both `O(1)`.

```cpp
#include <bits/stdc++.h>
using namespace std;

void solve() {
    int a, b;
    cin >> a >> b;
    cout << (254 * a > 100 * b ? 'A' : 'B') << '\n';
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

## B - D/vided by 2

### Solution 1: geometric series, simulation

The sum approaches `2A`, so a target of `2A` or more is impossible. Otherwise, keep adding slices until the sum reaches `B`. With integer inputs the positive gap `2A - B` is at least one, so the simulation takes `O(log A)` time and `O(1)` space.

```cpp
#include <bits/stdc++.h>
using namespace std;

void solve() {
    long double a, b;
    cin >> a >> b;
    if (b >= 2 * a) {
        cout << -1 << '\n';
        return;
    }

    long double total = 0;
    int slices = 0;
    while (total < b) {
        total += a;
        a /= 2;
        ++slices;
    }
    cout << slices << '\n';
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

## C - Melonpan

### Solution 1: breadth-first search, checkerboard parity

Every move flips the parity of `r + c`, so a cell's coordinates determine whether the next cell must be softer or harder. Run BFS over those directed moves. The first visit to the destination gives the minimum number of cells eaten, counting the starting cell. Time and space are both `O(N^2)`.

```cpp
#include <bits/stdc++.h>
using namespace std;

void solve() {
    int n;
    cin >> n;
    vector<vector<int>> hardness(n, vector<int>(n));
    for (auto &row : hardness) {
        for (int &value : row) cin >> value;
    }

    const int dr[] = {-1, 1, 0, 0};
    const int dc[] = {0, 0, -1, 1};
    vector<vector<int>> distance(n, vector<int>(n));
    queue<pair<int, int>> pending;
    distance[0][0] = 1;
    pending.emplace(0, 0);

    while (!pending.empty()) {
        auto [r, c] = pending.front();
        pending.pop();
        if (r == n - 1 && c == n - 1) {
            cout << distance[r][c] << '\n';
            return;
        }

        for (int d = 0; d < 4; ++d) {
            int nr = r + dr[d], nc = c + dc[d];
            if (nr < 0 || nr >= n || nc < 0 || nc >= n) continue;
            if (distance[nr][nc] != 0) continue;
            if ((r + c) % 2 == 0 && hardness[nr][nc] >= hardness[r][c]) continue;
            if ((r + c) % 2 == 1 && hardness[nr][nc] <= hardness[r][c]) continue;
            distance[nr][nc] = distance[r][c] + 1;
            pending.emplace(nr, nc);
        }
    }
    cout << -1 << '\n';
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

## D - Two stamps

### Solution 1: lexicographic extremes, sorted set union

Translation preserves lexicographic order. The smallest target cell must be the smallest stamp cell plus one offset, and the largest target cell must be the largest stamp cell plus the other offset. If one translated stamp provides both extremes, the offsets coincide and any distinct translation must extend beyond one extreme. Compute the two offsets and check that their union equals the target. Sorting takes `O(N log N + M log M)` time, and the sorted union takes `O(N + M)` space and linear time.

```cpp
#include <bits/stdc++.h>
using namespace std;

using Point = pair<int, int>;

void solve() {
    int n, m;
    cin >> n >> m;
    vector<Point> stamp(n), target(m);
    for (auto &[r, c] : stamp) cin >> r >> c;
    for (auto &[r, c] : target) cin >> r >> c;
    sort(stamp.begin(), stamp.end());
    sort(target.begin(), target.end());

    Point first = {
        target.front().first - stamp.front().first,
        target.front().second - stamp.front().second
    };
    Point last = {
        target.back().first - stamp.back().first,
        target.back().second - stamp.back().second
    };

    vector<Point> left, right, painted;
    left.reserve(n);
    right.reserve(n);
    painted.reserve(2 * n);
    for (auto [r, c] : stamp) {
        left.emplace_back(r + first.first, c + first.second);
        right.emplace_back(r + last.first, c + last.second);
    }
    set_union(left.begin(), left.end(), right.begin(), right.end(), back_inserter(painted));

    if (painted != target) {
        cout << -1 << '\n';
        return;
    }
    cout << (first == last ? 1 : 2) << '\n';
    cout << first.first << ' ' << first.second << '\n';
    if (first != last) cout << last.first << ' ' << last.second << '\n';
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

## E - D//v//sible

### Solution 1: multiplicative order, modular exponentiation

An `L`-digit all-nine number equals `10^L - 1`. If a divisor shares a factor with 10, it can never divide this number. Otherwise, the valid lengths are the multiples of its multiplicative order of 10. If the orders for `A` and `B` are `a` and `b`, then among the lengths `a, 2a, 3a, ...` every `b / gcd(a, b)`-th entry is excluded. For an exclusion interval `q > 1`, the `K`-th retained entry has index `K + (K - 1) / (q - 1)`. Finding both orders by repeated multiplication and evaluating the final power takes `O(A + B + log(KA))` time and `O(1)` space.

```cpp
#include <bits/stdc++.h>
using namespace std;

using int64 = long long;
constexpr int64 mod = 998244353;

int64 order_of_ten(int64 divisor) {
    if (gcd(divisor, 10LL) != 1) return 0;

    int64 length = 1;
    int64 value = 10 % divisor;
    while (value != 1) {
        value = value * 10 % divisor;
        ++length;
    }
    return length;
}

int64 power_of_ten(int64 exponent) {
    int64 result = 1, base = 10;
    while (exponent > 0) {
        if (exponent % 2 != 0) result = result * base % mod;
        base = base * base % mod;
        exponent /= 2;
    }
    return result;
}

void solve() {
    int64 a, b, k;
    cin >> a >> b >> k;

    int64 order_a = order_of_ten(a);
    if (order_a == 0) {
        cout << -1 << '\n';
        return;
    }

    int64 order_b = order_of_ten(b);
    int64 index = k;
    if (order_b != 0) {
        int64 interval = order_b / gcd(order_a, order_b);
        if (interval == 1) {
            cout << -1 << '\n';
            return;
        }
        index += (k - 1) / (interval - 1);
    }
    cout << (power_of_ten(index * order_a) + mod - 1) % mod << '\n';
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

## F - Uninchet

### Solution 1: tree DP, sorted cost differences

Assign each edge to the endpoint that paints it. A vertex assigned `x` edges costs `C[v] * ceil(x / K)`. For each subtree, keep two costs according to whether its root paints the edge to its parent. Start by assigning each child edge to the child. If the current vertex takes exactly `x` child edges, the best choices are the `x` smallest changes in subtree cost. Sort those changes and scan their prefix sums for both parent-edge states. The total time is `O(N log N)` and space is `O(N)`.

```cpp
#include <bits/stdc++.h>
using namespace std;

using int64 = long long;

void solve() {
    int n, k;
    cin >> n >> k;
    vector<vector<int>> tree(n);
    for (int i = 0; i < n - 1; ++i) {
        int u, v;
        cin >> u >> v;
        --u;
        --v;
        tree[u].push_back(v);
        tree[v].push_back(u);
    }
    vector<int64> cost(n);
    for (int64 &value : cost) cin >> value;

    vector<int> parent(n, -1), order{0};
    for (int i = 0; i < n; ++i) {
        int v = order[i];
        for (int u : tree[v]) {
            if (u == parent[v]) continue;
            parent[u] = v;
            order.push_back(u);
        }
    }

    vector<array<int64, 2>> dp(n);
    for (int i = n - 1; i >= 0; --i) {
        int v = order[i];
        int64 subtotal = 0;
        vector<int64> changes;
        for (int u : tree[v]) {
            if (u == parent[v]) continue;
            subtotal += dp[u][1];
            changes.push_back(dp[u][0] - dp[u][1]);
        }
        sort(changes.begin(), changes.end());

        dp[v] = {subtotal, subtotal + cost[v]};
        int count = 0;
        for (int64 change : changes) {
            subtotal += change;
            ++count;
            dp[v][0] = min(dp[v][0], subtotal + cost[v] * ((count + k - 1) / k));
            dp[v][1] = min(dp[v][1], subtotal + cost[v] * ((count + k) / k));
        }
    }
    cout << dp[0][0] << '\n';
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

## G - D///v///s///ble

### Solution 1: Hall's theorem, subset zeta transform, binary search

For a length `L`, match `B[i]` copies of each value `A[i]` to distinct positions divisible by `A[i]`. Hall's theorem reduces feasibility to checking that each subset of values has at least as many eligible positions in its union as copies in its total demand. For each nonempty subset, the size of its intersection is `floor(L / lcm)`.

Give each intersection its inclusion-exclusion sign, positive for odd subset size and negative for even subset size. A subset zeta transform sums these contributions over every subset to produce all union sizes at once. Binary search the smallest feasible `L`. The upper bound `U = sum(A[i] * B[i])` follows by assigning each set of copies to a consecutive block of `A[i] * B[i]` positions. The feasibility checks take `O(N * 2^N * log U)` total time, and space is `O(2^N)`.

```cpp
#include <bits/stdc++.h>
using namespace std;

using int64 = long long;

void solve() {
    int n;
    cin >> n;
    vector<int64> a(n), b(n);
    int64 upper = 0;
    for (int i = 0; i < n; ++i) {
        cin >> a[i] >> b[i];
        upper += a[i] * b[i];
    }

    const int masks = 1 << n;
    vector<int64> multiple(masks), demand(masks), covered(masks);
    vector<int> sign(masks);
    multiple[0] = 1;
    sign[0] = -1;
    for (int mask = 1; mask < masks; ++mask) {
        int bit = __builtin_ctz(static_cast<unsigned>(mask));
        int rest = mask ^ (1 << bit);
        int64 factor = a[bit] / gcd(multiple[rest], a[bit]);
        multiple[mask] = multiple[rest] <= upper / factor
            ? multiple[rest] * factor
            : upper + 1;
        demand[mask] = demand[rest] + b[bit];
        sign[mask] = -sign[rest];
    }

    auto feasible = [&](int64 length) {
        for (int mask = 1; mask < masks; ++mask) {
            covered[mask] = sign[mask] * (length / multiple[mask]);
        }

        for (int step = 1; step < masks; step *= 2) {
            for (int block = 0; block < masks; block += 2 * step) {
                for (int i = block; i < block + step; ++i) {
                    covered[i + step] += covered[i];
                }
            }
        }

        for (int mask = 1; mask < masks; ++mask) {
            if (covered[mask] < demand[mask]) return false;
        }
        return true;
    };

    int64 lower = demand.back();
    while (lower < upper) {
        int64 mid = lower + (upper - lower) / 2;
        if (feasible(mid)) {
            upper = mid;
        } else {
            lower = mid + 1;
        }
    }
    cout << lower << '\n';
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

# Atcoder Beginner Contest 488

[Contest problems](https://atcoder.jp/contests/abc488/tasks)

## A - AB

### Solution 1: character checks

Check whether the first character of `U` occurs in `S` and the second occurs in `T`. The choices are independent, so both checks must pass. Time and space are `O(1)`.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

string s, t, u;

void solve() {
    cin >> s >> t >> u;
    bool a = s[0] == u[0] || s[1] == u[0];
    bool b = t[0] == u[1] || t[1] == u[1];
    if (a && b) {
        cout << "Yes" << endl;
    } else {
        cout << "No" << endl;
    }
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## B - Abstract

### Solution 1: sorting, deduplication

Sort the string to group equal letters. Use `unique` to keep one copy of each letter and erase the remaining suffix. For a string of length `N`, sorting takes `O(N log N)` time and uses `O(log N)` stack space.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

string s;

void solve() {
    cin >> s;
    sort(s.begin(), s.end());
    s.erase(unique(s.begin(), s.end()), s.end());
    cout << s << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## C - Swap to Gather 2

### Solution 1: sliding window

Let `k` be the number of ones. For any target window of length `k`, each zero inside has a matching one outside. One swap fixes exactly one such zero, so the minimum number of swaps is the smallest zero count over all windows. Slide the window in `O(N)` time with `O(1)` extra space.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

int N;
string s;

void solve() {
    cin >> N >> s;
    int wsize = count_if(s.begin(), s.end(), [](char c) { return c == '1'; });
    int ans = N, zeros = 0;
    for (int i = 0; i < N; ++i) {
        zeros += s[i] == '0';
        if (i >= wsize) zeros -= s[i - wsize] == '0';
        if (i >= wsize - 1) {
            ans = min(ans, zeros);
        }
    }
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## D - Moving Rooms

### Solution 1: functional graph, topological sorting, cycle positions

Label each person by the cycle vertex they would occupy at a common time that is a sufficiently large multiple of every cycle length. Two people meet exactly when their labels match, since they always move together after meeting.

Peel vertices of indegree zero to isolate the cycles. Each cycle vertex labels itself. Process the peeled vertices in reverse order. Since `u` reaches `P[u]` one step later, its label is the cycle predecessor of the label of `P[u]`. Each group of size `c` contributes `c * (c - 1) / 2` pairs. Time and space are `O(N)`.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;
using int64 = long long;

int N;
vector<int> P, group, prv, indeg;

int64 calc(int x) {
    return 1LL * x * (x - 1) / 2;
}

void solve() {
    cin >> N;
    P.resize(N);
    indeg.assign(N, 0);
    for (int i = 0; i < N; ++i) {
        cin >> P[i];
        P[i]--;
        indeg[P[i]]++;
    }
    group.resize(N);
    prv.resize(N);
    queue<int> q;
    vector<int> order;
    for (int i = 0; i < N; ++i) {
        if (indeg[i] == 0) {
            q.emplace(i);
        }
    }
    while (!q.empty()) {
        int u = q.front();
        q.pop();
        order.emplace_back(u);
        int v = P[u];
        indeg[v]--;
        if (indeg[v] == 0) {
            q.emplace(v);
        }
    }
    for (int i = 0; i < N; ++i) {
        if (indeg[i] > 0) {
            group[i] = i;
            prv[P[i]] = i;
        }
    }
    reverse(order.begin(), order.end());
    for (int u : order) {
        int v = P[u];
        int gv = group[v];
        int gu = group[prv[gv]];
        group[u] = gu;
    }
    vector<int> cnt(N, 0);
    for (int i = 0; i < N; ++i) {
        cnt[group[i]]++;
    }
    int64 ans = 0;
    for (int i = 0; i < N; ++i) {
        ans += calc(cnt[i]);
    }
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## E - High Average Segments

### Solution 1: binary search, prefix sums, Fenwick tree

Subtract a candidate integer `x` from each element. A segment has average strictly below `x` exactly when its ending prefix sum is smaller than its starting prefix sum. Count these inversions with coordinate compression and a Fenwick tree, excluding equal sums.

Binary search for the largest `x` with fewer than `K` inversions. This is the floor of the K-th smallest average. Each check takes `O(N log N)` time, giving `O(N log N log V)` total time for `V = 10^9` and `O(N)` space.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;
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

int N;
int64 K;
vector<int> A;

int64 count_inversions(const vector<int64>& arr) {
    int n = arr.size();
    FenwickTree<int64> seg;
    seg.init(n);
    vector<int64> sorted_arr = arr;
    sort(sorted_arr.begin(), sorted_arr.end());
    sorted_arr.erase(unique(sorted_arr.begin(), sorted_arr.end()), sorted_arr.end());
    int64 inv_count = 0;
    for (int i = n - 1; i >= 0; --i) {
        int idx = lower_bound(sorted_arr.begin(), sorted_arr.end(), arr[i]) - sorted_arr.begin() + 1;
        inv_count += seg.query(idx - 1);
        seg.update(idx, 1);
    }
    return inv_count;
}

int64 count_less(int x) {
    vector<int64> pref(N + 1, 0);
    for (int i = 0; i < N; ++i) {
        pref[i + 1] = pref[i] + A[i] - x;
    }
    return count_inversions(pref);
}

void solve() {
    cin >> N >> K;
    A.resize(N);
    for (int i = 0; i < N; ++i) {
        cin >> A[i];
    }
    int lo = 1, hi = 1e9;
    while (lo < hi) {
        int mid = lo + (hi - lo + 1) / 2;
        if (count_less(mid) < K) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    cout << lo << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## F - Visible Numbers

### Solution 1: indicator variables, variance, covariance

Let `q[i]` be the probability that value `i` is absent. Each card with `i` on one side halves this probability, while a card with `i` on both sides sets it to zero. With `p[i] = 1 - q[i]`, the expected number of visible values is `sum = Σ p[i]`.

Start with `sum² + Σ p[i]q[i]` for the squared mean and individual variances. Values on disjoint sets of cards are independent. Two values sharing a card cannot both be absent, so their absence indicators have covariance `-q[i]q[j]`. Complementing both indicators preserves the covariance. Sort and deduplicate the unordered pairs to subtract `2q[i]q[j]` exactly once per pair. Time is `O(N log N)` and space is `O(N)`.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;
using int64 = long long;

const int MOD = 998244353;
const int INV2 = 499122177;
int N;
vector<int64> q;
vector<pair<int, int>> pairs;

void solve() {
    cin >> N;
    q.assign(2 * N + 1, 1);
    pairs.reserve(N);
    for (int i = 0; i < N; ++i) {
        int a, b;
        cin >> a >> b;
        if (a == b) {
            q[a] = 0;
            continue;
        }
        if (a > b) swap(a, b);
        q[a] = q[a] * INV2 % MOD;
        q[b] = q[b] * INV2 % MOD;
        pairs.emplace_back(a, b);
    }
    int64 sum = 0, var = 0;
    for (int i = 1; i <= 2 * N; ++i) {
        int64 p = (1 - q[i] + MOD) % MOD;
        sum = (sum + p) % MOD;
        var = (var + p * q[i]) % MOD;
    }
    int64 ans = (sum * sum + var) % MOD;
    sort(pairs.begin(), pairs.end());
    pairs.erase(unique(pairs.begin(), pairs.end()), pairs.end());
    // Two values sharing a card cannot both be absent.
    for (auto [a, b] : pairs) {
        ans = (ans - 2 * q[a] * q[b] % MOD + MOD) % MOD;
    }
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

# Atcoder Beginner Contest 489

[Contest problems](https://atcoder.jp/contests/abc489/tasks)

## A

### Solution 1: arithmetic

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

int D;

void solve() {
    cin >> D;
    int ans = 24 - D;
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## B

### Solution 1: sorting, deduplication

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

int N, M;
vector<pair<int, int>> A;

void solve() {
    cin >> N >> M;
    A.reserve(M);
    for (int i = 0; i < M; i++) {
        int x, y;
        cin >> x >> y;
        if (x > y) swap(x, y);
        A.emplace_back(x, y);
    }
    sort(A.begin(), A.end());
    A.erase(unique(A.begin(), A.end()), A.end());
    int ans = A.size();
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## C

### Solution 1: offline queries, sorting, two pointers

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

int N, Q;
vector<int> L, R;
vector<pair<int, int>> S, E;

void solve() {
    cin >> N >> Q;
    L.resize(N);
    R.resize(N);
    S.resize(Q);
    E.resize(Q);
    for (int i = 0; i < N; i++) {
        cin >> L[i] >> R[i];
    }
    for (int i = 0; i < Q; i++) {
        cin >> S[i].first >> E[i].first;
        S[i].second = i;
        E[i].second = i;
    }
    sort(S.begin(), S.end());
    sort(R.begin(), R.end());
    vector<int> ans(Q, 0);
    for (int i = 0, j = 0; i < Q; ++i) {
        while (j < N && R[j] <= S[i].first) {
            j++;
        }
        ans[S[i].second] += j;
    }
    sort(E.rbegin(), E.rend());
    sort(L.rbegin(), L.rend());
    for (int i = 0, j = 0; i < Q; ++i) {
        while (j < N && L[j] >= E[i].first) {
            j++;
        }
        ans[E[i].second] += j;
    }
    for (int x : ans) {
        cout << x << endl;
    }
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## D

### Solution 1: functional graph, cycle detection

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

int N;
vector<int> A;
vector<bool> vis;

int search(int u) {
    int res = 0;
    map<int, int> par;
    par[u] = -1;
    bool isCycle = false;
    while (!vis[u]) {
        vis[u] = true;
        int v = A[u];
        if (par.count(v)) {
            isCycle = true;
            break;
        }
        if (vis[v]) break;
        par[v] = u;
        u = v;
    }
    if (isCycle) {
        int critPoint = par[A[u]];
        while (u != critPoint) {
            res++;
            u = par[u];
        }
    }
    return res;
}

void solve() {
    cin >> N;
    A.resize(N);
    for (int i = 0; i < N; i++) {
        cin >> A[i];
        A[i]--;
    }
    vis.assign(N, false);
    int ans = 0;
    for (int i = 0; i < N; i++) {
        if (!vis[i]) {
            ans += search(i);
        }
    }
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## E

### Solution 1: circular intervals, sweep line, Fenwick tree

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;
using int64 = long long;

int N, M;
vector<pair<int, int>> A, B;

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

void solve() {
    cin >> N >> M;
    for (int i = 0; i < N; i++) {
        int S, L;
        cin >> S >> L;
        A.emplace_back(S, S + L);
        A.emplace_back(S + M, S + M + L);
        B.emplace_back(S + L, S + M);
    }
    sort(A.begin(), A.end());
    sort(B.begin(), B.end());
    FenwickTree<int> seg;
    seg.init(2 * M);
    int64 ans = 0;
    int j = 0;
    for (const auto &[l, r] : B) {
        while (j < 2 * N && A[j].first <= l) {
            seg.update(A[j].second, 1);
            j++;
        }
        ans += j - seg.query(r - 1);
    }
    ans /= 2;
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

# Atcoder Beginner Contest 490

[Contest problems](https://atcoder.jp/contests/abc490/tasks)

## A

### Solution 1: arithmetic

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

int A, B, X, Y;

void solve() {
    cin >> A >> B >> X >> Y;
    int ans = A * X + B * Y;
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## B

### Solution 1: brute force, cyclic shifts

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

int N;
vector<int> A, B;

void solve() {
    cin >> N;
    A.resize(N);
    B.resize(N);
    for (int i = 0; i < N; i++) cin >> A[i];
    for (int i = 0; i < N; i++) cin >> B[i];
    int ans = 0;
    for (int i = 0; i < N; ++i) {
        int cand = 0;
        for (int j = 0; j < N; ++j) {
            if (A[j] == B[(i + j) % N]) {
                cand++;
            }
        }
        ans = max(ans, cand);
    }
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## C

### Solution 1: bitmask dynamic programming

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

int N;
vector<string> grid;

void solve() {
    cin >> N;
    grid.resize(2);
    cin >> grid[0] >> grid[1];
    vector<int> dp = {0, -1, -1}, ndp(3, 0);
    for (int i = 0; i < N; ++i) {
        ndp.assign(3, -1);
        int blocked = 0;
        if (grid[0][i] == '#') blocked |= 1;
        if (grid[1][i] == '#') blocked |= 2;
        for (int j = 0; j < 3; ++j) {
            if (dp[j] == -1) continue;
            for (int k = 0; k < 3; ++k) {
                if (j & k) continue;
                if (blocked & k) continue;
                ndp[k] = max(ndp[k], dp[j] + __builtin_popcount(k));
            }
        }
        swap(dp, ndp);
    }
    int ans = *max_element(dp.begin(), dp.end());
    cout << ans << endl; 
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## D

### Solution 1: subset enumeration, breadth-first search

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;

const int INF = numeric_limits<int>::max();
int N, M, Y;
vector<int> P;
vector<tuple<int, int, int>> edges;
vector<vector<int>> adj;

int bfs(int src) {
    vector<bool> vis(N, false);
    queue<int> q;
    q.emplace(src);
    vis[src] = true;
    int steps = 0;
    while (!q.empty()) {
        int sz = q.size();
        while (sz--) {
            int u = q.front();
            q.pop();
            if (u == N - 1) {
                return steps;
            }
            for (int v : adj[u]) {
                if (!vis[v]) {
                    vis[v] = true;
                    q.emplace(v);
                }
            }
        }
        steps++;
    }
    return INF;
}

void solve() {
    cin >> N >> M >> Y;
    P.resize(8);
    for (int i = 0; i < 8; ++i) cin >> P[i];
    for (int i = 0; i < M; ++i) {
        int u, v, c;
        cin >> u >> v >> c;
        u--, v--, c--;
        edges.emplace_back(u, v, c);
    }
    int ans = INF;
    for (int mask = 0; mask < (1 << 8); ++mask) {
        int cost = 0;
        for (int i = 0; i < 8; ++i) {
            if ((mask >> i) & 1) {
                cost += P[i];
            }
        }
        if (cost > Y) continue;
        adj.assign(N, vector<int>());
        for (const auto &[u, v, c] : edges) {
            if ((mask >> c) & 1) {
                adj[u].emplace_back(v);
                adj[v].emplace_back(u);
            }
        }
        int cand = bfs(0);
        ans = min(ans, cand);
    }
    if (ans == INF) {
        cout << -1 << endl;
    } else {
        cout << ans << endl;
    }
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## E

### Solution 1: greedy, deque

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;
using int64 = long long;

int N, K;
vector<int> A;

void solve() {
    cin >> N >> K;
    A.resize(N);
    for (int i = 0; i < N; ++i) cin >> A[i];
    int64 ans = 0, cur = 0;
    deque<pair<int, int>> dq;
    for (int i = 0; i < N; ++i) {
        while (!dq.empty() && dq.front().first <= i - K) {
            cur -= dq.front().second;
            dq.pop_front();
        }
        while (!dq.empty() && cur > A[i]) {
            int64 delta = cur - A[i];
            int take = min(delta, 1LL * dq.front().second);
            dq.front().second -= take;
            cur -= take;
            if (dq.front().second == 0) dq.pop_front();
        }
        int take = max(0LL, A[i] - cur);
        dq.emplace_back(i, take);
        cur += take;
        ans += take;
    }
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```
