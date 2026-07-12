# Two Pointers

# Step 1

## A. Merging Arrays

### Solution 1: 

```cpp
int N, M;
vector<int> A, B;

void solve() {
    cin >> N >> M;
    A.resize(N);
    B.resize(M);
    for (int i = 0; i < N; ++i) {
        cin >> A[i];
    }
    for (int i = 0; i < M; ++i) {
        cin >> B[i];
    }
    for (int i = 0, j = 0; i < N || j < M;) {
        if (i == N) {
            cout << B[j++] << " ";
        } else if (j == M) {
            cout << A[i++] << " ";
        } else if (A[i] < B[j]) {
            cout << A[i++] << " ";
        } else {
            cout << B[j++] << " ";
        }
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

## B. Number of Smaller

### Solution 1: 

```cpp
int N, M;
vector<int> A, B;

void solve() {
    cin >> N >> M;
    A.resize(N);
    B.resize(M);
    for (int i = 0; i < N; ++i) {
        cin >> A[i];
    }
    for (int i = 0; i < M; ++i) {
        cin >> B[i];
    }
    for (int i = 0, j = 0; i < M; ++i) {
        while (j < N && A[j] < B[i]) {
            j++;
        }
        cout << j << " ";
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

## C. Number of Equal

### Solution 1: 

```cpp
int N, M;
vector<int> A, B;

void solve() {
    cin >> N >> M;
    A.resize(N);
    B.resize(M);
    for (int i = 0; i < N; ++i) {
        cin >> A[i];
    }
    for (int i = 0; i < M; ++i) {
        cin >> B[i];
    }
    int64 ans = 0;
    for (int i = 0, j = 0, k = 0; i < N; ++i) {
        while (j < M && B[j] < A[i]) {
            j++;
        }
        while (k < M && B[k] <= A[i]) {
            k++;
        }
        ans += k - j;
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

# Step 2

## A. Segment with Small Sum

### Solution 1: 

```cpp
int N;
int64 S;

void solve() {
    cin >> N >> S;
    vector<int64> a(N);
    for (int i = 0; i < N; i++) {
        cin >> a[i];
    }
    int l = 0;
    int ans = 0;
    int64 sum = 0;
    for (int r = 0; r < N; r++) {
        sum += a[r];
        while (l <= r && sum > S) {
            sum -= a[l];
            l++;
        }
        ans = max(ans, r - l + 1);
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

## B. Segment with Big Sum

### Solution 1: 

```cpp
void solve() {
    int n;
    int64 s;
    cin >> n >> s;

    vector<int64> a(n);
    for (int i = 0; i < n; i++) {
        cin >> a[i];
    }

    int l = 0;
    int ans = n + 1;
    int64 sum = 0;

    for (int r = 0; r < n; r++) {
        sum += a[r];
        while (l <= r && sum >= s) {
            ans = min(ans, r - l + 1);
            sum -= a[l];
            l++;
        }
    }

    cout << (ans == n + 1 ? -1 : ans) << endl;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## C. Number of Segments with Small Sum

### Solution 1: 

```cpp
void solve() {
    int n;
    int64 s;
    cin >> n >> s;

    vector<int64> a(n);
    for (int i = 0; i < n; i++) {
        cin >> a[i];
    }

    int l = 0;
    int64 sum = 0;
    int64 ans = 0;

    for (int r = 0; r < n; r++) {
        sum += a[r];
        while (l <= r && sum > s) {
            sum -= a[l];
            l++;
        }
        ans += (r - l + 1);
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

## D. Number of Segments with Big Sum

### Solution 1: 

```cpp
void solve() {
    int n;
    int64 s;
    cin >> n >> s;

    vector<int64> a(n);
    for (int i = 0; i < n; i++) {
        cin >> a[i];
    }

    int l = 0;
    int64 sum = 0;
    int64 ans = 0;

    for (int r = 0; r < n; r++) {
        sum += a[r];
        while (l <= r && sum >= s) {
            sum -= a[l];
            l++;
        }
        ans += l;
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

## E. Segments with Small Set

### Solution 1: 

```cpp
void solve() {
    int n, k;
    cin >> n >> k;

    vector<int> a(n);
    for (int i = 0; i < n; i++) {
        cin >> a[i];
    }

    vector<int> freq(100001, 0);
    int l = 0;
    int distinct = 0;
    int64 ans = 0;

    for (int r = 0; r < n; r++) {
        if (freq[a[r]] == 0) {
            distinct++;
        }
        freq[a[r]]++;

        while (distinct > k) {
            freq[a[l]]--;
            if (freq[a[l]] == 0) {
                distinct--;
            }
            l++;
        }

        ans += (r - l + 1);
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

## F. Segments with Small Spread

### Solution 1: 

```cpp
void solve() {
    int n;
    int64 k;
    cin >> n >> k;

    vector<int64> a(n);
    for (int i = 0; i < n; i++) {
        cin >> a[i];
    }

    deque<int> mn, mx;
    int l = 0;
    int64 ans = 0;

    for (int r = 0; r < n; r++) {
        while (!mn.empty() && a[mn.back()] >= a[r]) {
            mn.pop_back();
        }
        mn.emplace_back(r);

        while (!mx.empty() && a[mx.back()] <= a[r]) {
            mx.pop_back();
        }
        mx.emplace_back(r);

        while (!mn.empty() && !mx.empty() && a[mx.front()] - a[mn.front()] > k) {
            if (mn.front() == l) {
                mn.pop_front();
            }
            if (mx.front() == l) {
                mx.pop_front();
            }
            l++;
        }

        ans += (r - l + 1);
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

## G. Coprime Segment

### Solution 1: 

```cpp
template <class T, class Op>
struct SparseTable {
    vector<int> lg;
    vector<vector<T>> st;

    SparseTable() = default;
    explicit SparseTable(const vector<T>& a) {
        build(a);
    }

    void build(const vector<T>& a) {
        int n = (int)a.size();
        lg.assign(n + 1, 0);
        for (int i = 2; i <= n; i++) {
            lg[i] = lg[i / 2] + 1;
        }

        int K = (n == 0 ? 0 : lg[n] + 1);
        st.assign(K, vector<T>(n));
        if (n == 0) {
            return;
        }

        st[0] = a;
        for (int k = 1; k < K; k++) {
            int len = 1 << k;
            int half = len >> 1;
            for (int i = 0; i + len <= n; i++) {
                st[k][i] = Op::combine(st[k - 1][i], st[k - 1][i + half]);
            }
        }
    }

    // Inclusive query on [l, r], with 0 <= l <= r < n.
    T query(int l, int r) const {
        int len = r - l + 1;
        int k = lg[len];
        return Op::combine(st[k][l], st[k][r - (1 << k) + 1]);
    }
};

template <class T>
struct GcdOp {
    static T identity() {
        return T(0);
    }

    static T combine(T a, T b) {
        return gcd(a, b);
    }
};

void solve() {
    int n;
    cin >> n;

    vector<int64> a(n);
    for (int i = 0; i < n; i++) {
        cin >> a[i];
    }

    SparseTable<int64, GcdOp<int64>> st(a);

    int l = 0;
    int ans = n + 1;
    for (int r = 0; r < n; r++) {
        while (l <= r && st.query(l, r) == 1) {
            ans = min(ans, r - l + 1);
            l++;
        }
    }

    cout << (ans == n + 1 ? -1 : ans) << endl;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

# Step 3

## A. Looped Playlist

### Solution 1: 

```cpp
void solve() {
    int n;
    int64 p;
    cin >> n >> p;

    vector<int64> a(n);
    for (auto& x : a) cin >> x;

    const int64 total = accumulate(a.begin(), a.end(), int64{0});

    // Keep the remaining required positivity in [1, total].  Every removed
    // full cycle contributes n songs regardless of the chosen starting song.
    const int64 full_cycles = (p - 1) / total;
    const int64 need = p - full_cycles * total;

    int best_start = 0;
    int best_length = n;
    int left = 0;
    int64 window_sum = 0;

    // Two copies of the array represent every circular segment of length <= n.
    for (int right = 0; right < 2 * n; ++right) {
        window_sum += a[right % n];

        while (left <= right && window_sum - a[left % n] >= need) {
            window_sum -= a[left % n];
            ++left;
        }

        if (left < n && window_sum >= need && right - left + 1 <= n &&
            right - left + 1 < best_length) {
            best_length = right - left + 1;
            best_start = left;
        }
    }

    cout << best_start + 1 << ' '
         << full_cycles * n + best_length << endl;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## B. Total Length

### Solution 1: 

```cpp
void solve() {
    int n;
    int64 s;
    cin >> n >> s;

    vector<int64> a(n);
    for (auto& x : a) cin >> x;

    int left = 0;
    int64 window_sum = 0;
    int64 answer = 0;

    for (int right = 0; right < n; ++right) {
        window_sum += a[right];

        while (window_sum > s) {
            window_sum -= a[left++];
        }

        // All segments [start..right], where left <= start <= right, are good.
        // Their lengths are 1, 2, ..., window_length.
        const int64 window_length = right - left + 1;
        answer += window_length * (window_length + 1) / 2;
    }

    cout << answer << endl;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## C. Che City

### Solution 1: 

```cpp
void solve() {
    int n;
    int64 r;
    cin >> n >> r;

    vector<int64> distance(n);
    for (auto& x : distance) cin >> x;

    int left = 0;
    int64 answer = 0;

    for (int right = 0; right < n; ++right) {
        // Indices before left are more than r meters from 'right'.
        while (left < right && distance[right] - distance[left] > r) {
            ++left;
        }
        answer += left;
    }

    cout << answer << endl;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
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