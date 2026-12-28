# Mathematics

## Josephus Queries

### Solution 1:

```cpp
```

## Exponentiation

### Solution 1: binary exponentiation, modular arithmetic, bit manipulation

Process the exponent one bit at a time, starting with the least significant bit. At bit $i$, the current base is $a^{2^i}$ modulo $10^9 + 7$. If the bit is set, multiply the running result by that power. Square the base to get the power for the next bit and shift the exponent right. Reducing each product modulo $10^9 + 7$ keeps both factors small enough for 64-bit multiplication.

The powers of two at the set bit positions sum to $b$, so multiplying the corresponding powers of $a$ gives $a^b$ modulo $10^9 + 7$. When $b = 0$, the loop is skipped and the result stays at $1$, including for $0^0$. Each query takes $O(1 + \log(b + 1))$ time and $O(1)$ extra space.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;
using int64 = long long;

const int MOD = 1e9 + 7;
int a, b;

int64 exponentiation(int64 b, int64 p, int64 m) {
    int64 res = 1;
    while (p > 0) {
        if (p & 1) res = (res * b) % m;
        b = (b * b) % m;
        p >>= 1;
    }
    return res;
}

void solve() {
    cin >> a >> b;
    int ans = exponentiation(a, b, MOD);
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

## Exponentiation II

### Solution 1: binary exponentiation, modular arithmetic, Fermat's little theorem

Let $M = 10^9 + 7$ and $E = b^c$. The exponent $E$ can be too large to store, so first compute $r = b^c \bmod (M - 1)$ with binary exponentiation. When $a > 0$, the input bound $a \le 10^9 < M$ makes $a$ coprime to $M$. Since $M$ is prime, Fermat's little theorem gives $a^{M-1} \equiv 1 \pmod M$. Writing $E = q(M - 1) + r$ then gives

$$
a^E = (a^{M-1})^q a^r \equiv a^r \pmod M.
$$

A second call to binary exponentiation computes $a^r \bmod M$. Both calls use the same loop. For each set bit of the exponent, multiply the current power into the result. Squaring the base and shifting the exponent right advances to the next bit. Each multiplication is reduced under the modulus supplied to that call.

**Zero base.** For $a = 0$, the answer is $1$ when $E = 0$ and $0$ when $E > 0$. This implementation can use $r$ for this case because, under these bounds, $r = 0$ exactly when $E = 0$:

- If $c = 0$, then $E = 1$, including when $b = 0$.
- If $b = 0$ and $c > 0$, then $E = 0$ and the outer call returns $1$.
- If $b > 0$ and $c > 0$, then $M - 1 = 2 \cdot 500000003$ is a product of two distinct primes. The primality of $500000003$ can be checked by trial division through $22360$. If both primes divided $b^c$, both would divide $b$, making $b$ a positive multiple of $M - 1$. The bound $b \le 10^9 < M - 1$ rules this out.

Each query takes $O(1 + \log(c + 1) + \log M)$ time and $O(1)$ extra space. The inputs and modular factors are at most $M - 1$, so their products fit in signed 64-bit integers.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;
using int64 = long long;

const int MOD = 1e9 + 7;
int a, b, c;

int64 exponentiation(int64 b, int64 p, int64 m) {
    int64 res = 1;
    while (p > 0) {
        if (p & 1) res = (res * b) % m;
        b = (b * b) % m;
        p >>= 1;
    }
    return res;
}

void solve() {
    cin >> a >> b >> c;
    int ans = exponentiation(a, exponentiation(b, c, MOD - 1), MOD);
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

## Counting Divisors

### Solution 1: math, smallest prime factor, sieve, counting divisors, multiplicity of prime factors

![images](images/counting_factors.png)

Use fact that the largest multiplicity is 20 and the largest number of distinct prime factors is 7. So at most there will be 20 iterations for factorization so it's going to be fast enough.

```cpp
const int N = 1e6 + 5;
int spf[N];

// nloglog(n)
void sieve() {
    for (int i = 2; i < N; i++) {
        if (spf[i] != i) continue;
        for (int j = i * i; j < N; j += i) {
            if (spf[j] != j) continue;
            spf[j] = i;
        }
    }
}

// log(x) algorithm with spf
int count_divisors(int x) {
    int res = 1;
    int prev = -1;
    int cnt = 1;
    while (x > 1) {
        if (spf[x] != prev) {
            res *= cnt;
            cnt = 1;
        }
        cnt++;
        prev = spf[x];
        x /= spf[x];
    }
    res *= cnt;
    return res;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    int n, x;
    cin >> n;
    for (int i = 0; i < N; i++) {
        spf[i] = i;
    }
    sieve();
    for (int i = 0; i < n; i++) {
        cin >> x;
        cout << count_divisors(x) << endl;
    }
    return 0;
}
```

## Common Divisors

### Solution 1:  harmonic series, math, sieve, 

The image seems wrong? 
![images](images/common_divisors.png)

```py
const int N = 1e6 + 5;
int freq[N];

int solve() {
    int n, x;
    cin >> n;
    memset(freq, 0, sizeof(freq));
    int max_x = 0;
    for (int i = 0; i < n; i++) {
        cin >> x;
        // increase the frequency and so on
        freq[x]++;
        max_x = max(x, max_x);
    }
    for (int g = max_x; g > 0; g--) {
        int div_count = 0;
        for (int j = g; j <= max_x; j += g) {
            div_count += freq[j];
        }
        if (div_count > 1) return g;
    }
    return 1;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    cout << solve() << endl;
    return 0;
}
```

## Sum of Divisors

### Solution 1:

```cpp
```

## Divisor Analysis

### Solution 1:

```cpp
```

## Prime Multiples

### Solution 1:  inclusion exclusion principle + bitmasks + bit manipulation + subsets

![image](images/prime_multiples.png)

```py
def main():
    n, k = map(int, input().split())
    primes = list(map(int, input().split()))
    res = 0
    for bitmask in range(1, 1 << k):
        num_divisible = n
        num_primes = 0
        for i in range(k):
            if (bitmask >> i) & 1:
                num_divisible //= primes[i]
                num_primes += 1
        res = (res + (num_divisible if num_primes & 1 else -num_divisible))
    print(res)

if __name__ == '__main__':
    main()
```

## Counting Coprime Pairs

### Solution 1:  combinatorics + combinations + inclusion exclusion principle + bitmasks + bit manipulation + prime sieve + gcd + math + factorials

Only the cpp code pass all test cases without TLE

![image](images/counting_coprime_pairs_1.png)
![image](images/counting_coprime_pairs_2.png)
![image](images/counting_coprime_pairs_3.png)

```py
"""
precomputes the prime factorization for each integer from 0 to upper_bound (inclusive)
"""
def prime_sieve(upper_bound):
    prime_factorizations = [[] for _ in range(upper_bound + 1)]
    for i in range(2, upper_bound + 1):
        if len(prime_factorizations[i]) > 0: continue # not a prime
        for j in range(i, upper_bound + 1, i):
            prime_factorizations[j].append(i)
    return prime_factorizations

"""
given upper_bound <= 10^6, the highest count of prime factors for any integer 
in that range is going to be 7
"""
def main():
    n = int(input())
    arr = list(map(int, input().split()))
    upper_bound = max(arr)
    prime_factorizations = prime_sieve(upper_bound)
    # count and size of each pair of primes for each integer
    count = [0] * (upper_bound + 1)
    size = [0] * (upper_bound + 1)
    for num in arr:
        k = len(prime_factorizations[num])
        for bitmask in range(1, 1 << k):
            prod = 1
            num_primes = 0
            for i in range(k):
                if (bitmask >> i) & 1:
                    prod *= prime_factorizations[num][i]
                    num_primes += 1
            count[prod] += 1
            size[prod] = num_primes
    res = 0
    # combinbation formula is n! / (n - k)! * k!
    # but for pairs it is always n * (n - 1) / 2
    for i in range(1, upper_bound + 1):
        if count[i] < 2: continue
        pair_combinations = count[i] * (count[i] - 1) // 2
        res = (res + (pair_combinations if size[i] & 1 else -pair_combinations))
    # solving the complement, the upper bound on the number of combinations of pairs is n choose 2
    upper_value = n * (n - 1) // 2
    print(upper_value - res)

if __name__ == '__main__':
    main()
```

```cpp
vector<vector<int>> prime_sieve(int upper_bound) {
    vector<vector<int>> prime_factorizations(upper_bound + 1);
    vector<bool> vis(upper_bound + 1);
    for (int i = 2; i <= upper_bound; i++) {
        if (vis[i]) continue;
        for (int j = i; j <= upper_bound; j += i) {
            vis[j] = true;
            prime_factorizations[j].push_back(i);
        }
    }
    return prime_factorizations;
}

int32_t main() {
    int n = read();
    vector<int> arr(n);
    for (int i = 0; i < n; i++) {
        arr[i] = read();
    }
    int upper_bound = *max_element(arr.begin(), arr.end());
    vector<vector<int>> prime_factorizations = prime_sieve(upper_bound);
    vector<int> prod_counts(upper_bound + 1);
    vector<int> prod_size(upper_bound + 1);
    for (int num : arr) {
        int k = prime_factorizations[num].size();
        for (int bitmask = 1; bitmask < (1 << k); bitmask++) {
            int prod = 1;
            int num_primes = 0;
            for (int i = 0; i < k; i++) {
                if ((bitmask >> i) & 1) {
                    prod *= prime_factorizations[num][i];
                    num_primes++;
                }
            }
            prod_counts[prod]++;
            prod_size[prod] = num_primes;
        }
    }
    int res = 0;
    for (int i = 0; i <= upper_bound; i++) {
        if (prod_counts[i] < 2) continue;
        int pair_combinations = prod_counts[i] * (prod_counts[i] - 1) / 2;
        res = (res + ((prod_size[i] & 1) ? pair_combinations : -pair_combinations));
    }
    int upper_value = n * (n - 1) / 2;
    int ans = upper_value - res;
    cout << ans << endl;
    return 0;
}
```

## Next Prime

### Solution 1:

```cpp
```

## Binomial Coefficients

### Solution 1: python math module + math.comb

TLE here, but sometimes it can work. 

```py
import math

def main():
    n = int(input())
    mod = int(1e9) + 7
    for _ in range(n):
        a, b = map(int, input().split())
        res = math.comb(a, b) % mod
        print(res)

if __name__ == '__main__':
    main()
```

### Solution 2:  precompute factorial and inverse factorial + O(1) to compute binomial coefficient + O(m) time, where m is the max(n, k)

```py
def mod_inverse(num, mod):
    return pow(num, mod - 2, mod)

def main():
    n = int(input())
    m = int(1e6) + 1
    mod = int(1e9) + 7
    fact = [1]*(m + 1)
    for i in range(1, m + 1):
        fact[i] = (fact[i - 1] * i) % mod
    inv_fact = [1]*(m + 1)
    inv_fact[-1] = mod_inverse(fact[-1], mod)
    for i in range(m - 1, -1, -1):
        inv_fact[i] = (inv_fact[i + 1] * (i + 1)) % mod
    for _ in range(n):
        a, b = map(int, input().split())
        res = fact[a] * inv_fact[b] * inv_fact[a - b] % mod
        print(res)

if __name__ == '__main__':
    main()
```

## Creating Strings II

### Solution 1:  combinatorics + factorials = modular inverse + multinomial coefficient + reduce + string module and count of each lowercase character

![images](images/creating_strings_2.png)

```py
from functools import reduce
import string

def mod_inverse(num, mod):
    return pow(num, mod - 2, mod)

def factorials(n, mod):
    fact = [1]*(n + 1)
    for i in range(1, n + 1):
        fact[i] = (fact[i - 1] * i) % mod
    inv_fact = [1]*(n + 1)
    inv_fact[-1] = mod_inverse(fact[-1], mod)
    for i in range(n - 1, -1, -1):
        inv_fact[i] = (inv_fact[i + 1] * (i + 1)) % mod
    return fact, inv_fact

def main():
    s = input()
    n = len(s)
    mod = int(1e9) + 7
    fact, inv_fact = factorials(n, mod)
    res = (fact[n] * reduce(lambda cur, val: inv_fact[s.count(val)] * cur, string.ascii_lowercase, 1)) % mod
    print(res)

if __name__ == '__main__':
    main()
```

## Distributing Apples

### Solution 1:  factorials + modular inverse + inverse factorials + combinations + binomial coefficient + combinatorics

![image](images/distributing_apples.png)

```py
def mod_inverse(num, mod):
    return pow(num, mod - 2, mod)

def factorials(n, mod):
    fact = [1]*(n + 1)
    for i in range(1, n + 1):
        fact[i] = (fact[i - 1] * i) % mod
    inv_fact = [1]*(n + 1)
    inv_fact[-1] = mod_inverse(fact[-1], mod)
    for i in range(n - 1, -1, -1):
        inv_fact[i] = (inv_fact[i + 1] * (i + 1)) % mod
    return fact, inv_fact

def main():
    n, m = map(int, input().split())
    mod = int(1e9) + 7
    fact, inv_fact = factorials(n + m, mod)
    res = (fact[n + m - 1] * inv_fact[n - 1] * inv_fact[m]) % mod
    print(res)

if __name__ == '__main__':
    main()
```

## Christmas Party

### Solution 1:  inclusion-exclusion principle + math + combinatorics + derangements

![images](images/inclusion_exclusion_principle_derangements.png)

```py
def mod_inverse(num, mod):
    return pow(num, mod - 2, mod)

def main():
    n = int(input())
    mod = int(1e9) + 7
    fact = [1]*(n + 1)
    for i in range(1, n + 1):
        fact[i] = (fact[i - 1] * i) % mod
    inv_fact = [1]*(n + 1)
    inv_fact[-1] = mod_inverse(fact[-1], mod)
    for i in range(n - 1, -1, -1):
        inv_fact[i] = (inv_fact[i + 1] * (i + 1)) % mod
    res = 0
    for i in range(n + 1):
        res = (res + (inv_fact[i] if i % 2 == 0 else -inv_fact[i])) % mod
    res = (res * fact[n]) % mod
    print(res)

if __name__ == '__main__':
    main()
```

## Permutation Order

### Solution 1: permutation unranking/ranking, combinatorics, factorial number system

The first task is basically given n and k find the permutation which is n elements and kth permutation. 

I think this is that algorithm where you pick a number at each step, and you can compute how many permutations there are with that number at the position.  And you have to pick so that it is less than k, and then you decrease k by that and continue the hunt at deciding each number with the same algorithm at each step. 

It is called an unranking algorithm, so let's think about the first task which is unranking. 

The second task is obviously kind of the inverse, where it is ranking algorithm, that is finding the rank of a given permutation.  So you can do the same thing, but instead of skipping blocks, you just add the size of the blocks that you skip.

```cpp
int t, n;
int64 k;
vector<int> P;
vector<int64> fact;

vector<int> unrank(int N, int64 K) {
    vector<int> ans;
    vector<int> arr(N);
    iota(arr.begin(), arr.end(), 1);
    for (int i = 0; i < N; ++i) {
        int64 f = fact[N - i - 1];
        int idx = K / f;
        ans.emplace_back(arr[idx]);
        arr.erase(arr.begin() + idx);
        K -= idx * f;
    }
    return ans;
}

int64 rank_(const vector<int>& P) {
    int N = P.size();
    int64 ans = 0;
    vector<int> arr(N);
    iota(arr.begin(), arr.end(), 1);
    for (int i = 0; i < N; ++i) {
        int idx = lower_bound(arr.begin(), arr.end(), P[i]) - arr.begin();
        ans += idx * fact[N - i - 1];
        arr.erase(arr.begin() + idx);
    }
    return ans + 1;
}

void solve() {
    cin >> t >> n;
    if (t == 1) {
        cin >> k;
        k--;
        vector<int> ans = unrank(n, k);
        for (int x : ans) {
            cout << x << ' ';
        }
        cout << endl;
    } else {
        P.assign(n, 0);
        for (int i = 0; i < n; ++i) {
            cin >> P[i];
        }
        int64 ans = rank_(P);
        cout << ans << endl;
    }
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    fact.assign(20, 1);
    for (int i = 1; i < 20; ++i) {
        fact[i] = fact[i - 1] * i;
    }
    int T;
    cin >> T;
    while (T--) {
        solve();
    }
    return 0;
}
```

## Permutation Rounds

### Solution 1: lowest common multiple, prime factorization, sieve, permutation cycles, functional graph, multiplicity of prime factors

Taking the largest multiplicity of each prime factor across all cycle lengths and then multiplying those primes raised to their respective largest multiplicities will give the LCM of all cycle lengths.

This will work witth the modulo operation to keep the value outside of overflow.

```cpp
const int MAXN = 2e5 + 5, MOD = 1e9 + 7;
int spf[MAXN], N, pm[MAXN];
vector<int> A;

// nloglog(n)
void sieve(int n) {
    for (int i = 0; i < n; i++) {
        spf[i] = i;
    }
    for (int64 i = 2; i < n; i++) {
        if (spf[i] != i) continue;
        for (int64 j = i * i; j < n; j += i) {
            if (spf[j] != j) continue;
            spf[j] = i;
        }
    }
}

map<int, int> factorize(int x) {
    map<int, int> factors;
    while (x > 1) {
        factors[spf[x]]++;
        x /= spf[x];
    }
    return factors;
}

void solve() {
    cin >> N;
    A.resize(N);
    for (int i = 0; i < N; ++i) {
        cin >> A[i];
    }
    sieve(MAXN);
    memset(pm, 0, sizeof(pm));
    for (int i = 0; i < N; ++i) {
        if (!A[i]) continue;
        int u = i, sz = 0;
        while (A[u]) {
            int v = A[u] - 1;
            A[u] = 0;
            u = v;
            sz++;
        }
        map<int, int> pf = factorize(sz);
        for (const auto &[k, v] : pf) {
            pm[k] = max(pm[k], v);
        }
    }
    int64 ans = 1;
    for (int i = 1; i < MAXN; ++i) {
        for (int j = 0; j < pm[i]; ++j) {
            ans = (ans * i) % MOD;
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

## Bracket Sequences I

### Solution 1:

```cpp
```

## Bracket Sequences II

### Solution 1:

```cpp
```

## Counting Necklaces

### Solution 1:

```cpp
const int MOD = 1e9 + 7;
int N, M;
vector<int64> powM;

int64 inv(int i, int64 m) {
  return i <= 1 ? i : m - (m / i) * inv(m % i, m) % m;
}

void solve() {
    cin >> N >> M;
    powM.assign(N + 1, 1);
    for (int i = 1; i <= N; ++i) {
        powM[i] = powM[i - 1] * M % MOD;
    }
    int64 ans = 0;
    for (int i = 1; i <= N; ++i) {
        int g = gcd(N, i);
        ans = (ans + powM[g]) % MOD;
    }
    ans = ans * inv(N, MOD) % MOD;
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

## Counting Grids

### Solution 1:

```cpp
```

## Fibonacci Numbers

### Solution 1: matrix exponentiation, linear recurrence, modular arithmetic

Let $T$ be the matrix with rows $(1, 1)$ and $(1, 0)$. Multiplying the column vector $(F_k, F_{k-1})^{\mathsf T}$ by $T$ gives $(F_{k+1}, F_k)^{\mathsf T}$. Starting from $(F_1, F_0)^{\mathsf T} = (1, 0)^{\mathsf T}$, applying $T$ exactly $N - 1$ times produces $(F_N, F_{N-1})^{\mathsf T}$. Multiplication by $(1, 0)^{\mathsf T}$ selects the first column, so the top-left entry of $T^{N-1}$ is $F_N$.

Binary exponentiation squares the current matrix power and multiplies it into the result whenever the corresponding exponent bit is set. The matrix operations reduce entries modulo $10^9 + 7$. For $N = 1$, the zero power gives the identity matrix and the answer is $1$. The code handles $N = 0$ directly.

Each multiplication uses fixed-size $2 \times 2$ matrices, so the solution takes $O(1 + \log(N + 1))$ time and $O(1)$ extra space.

```cpp
#include <bits/stdc++.h>
#define endl "\n";
using namespace std;
using int64 = long long;

const int MOD = 1e9 + 7;
int64 N;

template <int64 M>
struct ModPlusTimes {
    using T = int64;

    static T zero() { return 0; }
    static T one() { return 1 % M; }
    static T add(T x, T y) { x += y; return x >= M ? x - M : x; }
    static T mul(T x, T y) { return x * y % M; }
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

    Matrix operator*(const Matrix& other) const {
        assert(cols == other.rows);

        Matrix result(rows, other.cols);

        for (int i = 0; i < rows; i++) {
            for (int k = 0; k < cols; k++) {
                if (a[i][k] == S::zero()) continue;

                for (int j = 0; j < other.cols; j++) {
                    result[i][j] = S::add(result[i][j], S::mul(a[i][k], other[k][j]));
                }
            }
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

void solve() {
    cin >> N;
    if (N == 0) {
        cout << 0 << endl;
        return;
    }
    Matrix<ModPlusTimes<MOD>> T(2, 2);
    T[0][0] = 1;
    T[0][1] = 1;
    T[1][0] = 1;
    T[1][1] = 0;
    Matrix<ModPlusTimes<MOD>> result = T.pow(N - 1);
    cout << result[0][0] << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## Throwing Dice

### Solution 1:  linear reccurence relation + matrix exponentiation + linear algebra + matrix

f(n) = f(n - 1) + f(n - 2) + f(n - 3) + f(n - 4) + f(n - 5) + f(n - 6)

![image](images/throwing_dice.PNG)

```py
"""
matrix multiplication with modulus
"""
def mat_mul(mat1: List[List[int]], mat2: List[List[int]], mod: int) -> List[List[int]]:
    result_matrix = []
    for i in range(len(mat1)):
        result_matrix.append([0]*len(mat2[0]))
        for j in range(len(mat2[0])):
            for k in range(len(mat1[0])):
                result_matrix[i][j] += (mat1[i][k]*mat2[k][j])%mod
    return result_matrix

"""
matrix exponentiation with modulus
matrix is represented as list of lists in python
"""
def mat_pow(matrix: List[List[int]], power: int, mod: int) -> List[List[int]]:
    if power<=0:
        print('n must be non-negative integer')
        return None
    if power==1:
        return matrix
    if power==2:
        return mat_mul(matrix, matrix, mod)
    t1 = mat_pow(matrix, power//2, mod)
    if power%2 == 0:
        return mat_mul(t1, t1, mod)
    return mat_mul(t1, mat_mul(matrix, t1, mod), mod)

def main():
    n = int(input())
    mod = 10**9+7
    matrix = [
        [1, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0]
    ]
    base_matrix = [
        [1],
        [0],
        [0],
        [0],
        [0],
        [0]
    ]
    exponentiated_matrix = mat_pow(matrix, n, mod)
    result_matrix = mat_mul(exponentiated_matrix, base_matrix, mod)
    return result_matrix[0][0]

if __name__ == '__main__':
    print(main())
```


## Graph Paths I

### Solution 1:  matrix exponentiation + adjacency matrix + counting walks + (+, *) semiring

Let A be the adjacency matrix where A[u][v] is the number of edges from u to v (multi-edges are counted). Then A^k[u][v] is the number of paths of length exactly k from u to v, because each multiplication step is C[u][w] = sum over v of A[u][v] * B[v][w]: it joins every path u -> v with every path v -> w through every middle node v. So the answer is A^K[0][N - 1], found with binary exponentiation in O(N^3 log K).

```cpp
const int MOD = 1e9 + 7;

template <int64 M>
struct ModPlusTimes {
    using T = int64;

    static T zero() { return 0; }
    static T one() { return 1 % M; }
    static T add(T x, T y) { x += y; return x >= M ? x - M : x; }
    static T mul(T x, T y) { return x * y % M; }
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

    Matrix operator*(const Matrix& other) const {
        assert(cols == other.rows);

        Matrix result(rows, other.cols);

        for (int i = 0; i < rows; i++) {
            for (int k = 0; k < cols; k++) {
                if (a[i][k] == S::zero()) continue;

                for (int j = 0; j < other.cols; j++) {
                    result[i][j] = S::add(result[i][j], S::mul(a[i][k], other[k][j]));
                }
            }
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
int N, M, K;
vector<vector<int>> adj;

void solve() {
    cin >> N >> M >> K;
    adj.assign(N, vector<int>(N, 0));
    for (int i = 0; i < M; ++i) {
        int u, v;
        cin >> u >> v;
        u--, v--;
        adj[u][v]++;
    }
    Matrix<ModPlusTimes<MOD>> T(N, N);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            T[i][j] = adj[i][j];
        }
    }
    Matrix<ModPlusTimes<MOD>> result = T.pow(K);
    int64 ans = result[0][N - 1];
    cout << ans << endl;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    solve();
    return 0;
}
```

## Graph Paths II

### Solution 1:  matrix exponentiation + min-plus semiring + tropical semiring + shortest walk of exactly k edges

Same idea as Graph Paths I, but the matrix product uses (min, +) in place of (+, *): C[u][w] = min over v of A[u][v] + B[v][w]. A[u][v] is the smallest edge weight from u to v, or INF if there is no edge. (min, +) is still associative, so binary exponentiation still works. The identity matrix has 0 on the diagonal and INF everywhere else. A^K[0][N - 1] is the minimum cost of a path with exactly K edges, and if it is INF there is no such path, so print -1. O(N^3 log K).

```cpp
int N, M, K;

struct MinPlus {
    using T = int64;
    static constexpr T INF = numeric_limits<T>::max();

    static T zero() { return INF; }
    static T one() { return 0; }
    static T add(T x, T y) { return min(x, y); }
    static T mul(T x, T y) { return (x == INF || y == INF) ? INF : x + y; }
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

    Matrix operator*(const Matrix& other) const {
        assert(cols == other.rows);

        Matrix result(rows, other.cols);

        for (int i = 0; i < rows; i++) {
            for (int k = 0; k < cols; k++) {
                if (a[i][k] == S::zero()) continue;

                for (int j = 0; j < other.cols; j++) {
                    result[i][j] = S::add(result[i][j], S::mul(a[i][k], other[k][j]));
                }
            }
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

void solve() {
    cin >> N >> M >> K;
    Matrix<MinPlus> T(N, N);
    for (int i = 0; i < M; ++i) {
        int u, v, w;
        cin >> u >> v >> w;
        u--, v--;
        T[u][v] = min(T[u][v], 1LL * w);
    }
    Matrix<MinPlus> result = T.pow(K);
    int64 ans = result[0][N - 1];
    if (ans == MinPlus::INF) {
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

## System of Linear Equations

### Solution 1: Gaussian elimination, finite fields, linear algebra, row echelon form

```cpp
const int64 MOD = 1e9 + 7;
int N, M; // rows, columns
vector<vector<int64>> mat;

int64 inv(int i, int64 m) {
    return i <= 1 ? i : m - (m / i) * inv(m % i, m) % m;
}

void solve() {
    cin >> N >> M;
    mat.assign(N, vector<int64>(M + 1, 0));
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j <= M; ++j) {
            cin >> mat[i][j];
        }
    }
    // forward elimination
    vector<int> pivots;
    for (int c = 0, r = 0; c < M && r < N; ++c) {
        int selectedPivot = -1;
        for (int i = r; i < N; ++i) {
            if (mat[i][c]) {
                selectedPivot = i;
                break;
            }
        }
        if (selectedPivot == -1) continue;
        swap(mat[selectedPivot], mat[r]); // swap
        int64 pinv = inv(mat[r][c], MOD); // normalize pivot to 1
        for (int i = c; i <= M; ++i) {
            mat[r][i] = pinv * mat[r][i] % MOD;
        }
        for (int i = r + 1; i < N; ++i) {
            if (!mat[i][c]) continue;
            int64 factor = mat[i][c];
            for (int j = c; j <= M; ++j) {
                int64 term = factor * mat[r][j] % MOD;
                mat[i][j] = (mat[i][j] - term + MOD) % MOD;
            }
        }
        pivots.emplace_back(c);
        ++r;
    }
    int numPivots = pivots.size();
    // check for any contradiction
    for (int i = numPivots; i < N; ++i) {
        if (mat[i][M]) {
            cout << -1 << endl;
            return;
        }
    }
    // back substition
    vector<int> X(M, 0);
    for (int i = numPivots - 1; i >= 0; --i) {
        int c = pivots[i];
        int64 x = mat[i][M];
        for (int j = c + 1; j < M; ++j) {
            int64 term = mat[i][j] * X[j] % MOD;
            x = (x - term + MOD) % MOD;
        }
        X[c] = x;
    }
    for (int x : X) {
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

## Sum of Four Squares

### Solution 1:

```cpp
```

## Triangle Number Sums

### Solution 1:

```cpp
```

## Dice Probability

### Solution 1:  dynamic programming, probability, reverse iteration, knapsack like dp

The sum is similar to the weight in knapsack dp.  

Dice DP:
dp[i][s] = probability to get a total of s after i throws.

Knapsack DP:
dp[i][w] = maximum value (or number of ways, or feasibility) to fill exactly weight w using the first i items.

```cpp
int N, A, B;

void solve() {
    cin >> N >> A >> B;
    vector<long double> Pr(B + 1, 0);
    Pr[0] = 1;
    for (int i = 0; i < N; ++i) {
        for (int j = B; j >= 0; --j) {
            Pr[j] = 0;
            for (int k = 1; k <= 6; ++k) {
                if (j - k < 0) break;
                Pr[j] += Pr[j - k] / 6;
            }
        }
    }
    long double ans = 0;
    for (int i = A; i <= B; i++) {
        ans += Pr[i];
    }
    cout << fixed << setprecision(6) << ans << endl;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## Moving Robots

### Solution 1: dynamic programming + probability + expectation of indicator random variable

![images](images/moving_robots_indicator_variable.png)

```py
"""
probability cell is empty is 1 - probability of robot existing on cell
"""
from itertools import product

def main():
    k = int(input())
    n = 8
    board = [[[0] * n for _ in range(n)] for _ in range(n * n)]
    neighborhood = lambda r, c: [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
    in_bounds = lambda r, c: 0 <= r < n and 0 <= c < n
    for i in range(n * n):
        r, c = i // n, i % n
        board[i][r][c] = 1
    on_corner = lambda r, c: (r == 0 and c == 0) or (r == 0 and c == n - 1) or (r == n - 1 and c == 0) or (r == n - 1 and c == n - 1)
    on_boundary = lambda r, c: r == 0 or r == n - 1 or c == 0 or c == n - 1
    for _ in range(k):
        nboard = [[[0] * n for _ in range(n)] for _ in range(n * n)]
        for i, r, c in product(range(n * n), range(n), range(n)):
            p = 3 if on_boundary(r, c) else 4
            p = 2 if on_corner(r, c) else p
            for nr, nc in neighborhood(r, c):
                if in_bounds(nr, nc):
                    nboard[i][nr][nc] += board[i][r][c] / p
        board = nboard
    """
    probability that first robot is not in that cell at kth step, 1 - probability robot exists in that cell at kth step
    so it should be multiplied, because you want the probability of the sequence that robot1, robot2, robot3 are all not at that cell
    so how to do this for all.
    low*high = low 
    low*low = low
    high*high = high
    """
    res = [[1] * n for _ in range(n)]
    for i, r, c in product(range(n * n), range(n), range(n)):
        res[r][c] *= (1 - board[i][r][c])
    """
    expectation value is sum of all probabilities of each cell
    using linearity of expectation
    E[x+y] = E[x] + E[y
    that is expecation value of all cells is equal to expectation value of each cell that it is empty
    """
    sum_ = sum(sum(row) for row in res)
    print(f"{sum_:0.6f}")

if __name__ == '__main__':
    main()
```

## Candy Lottery

### Solution 1:  Expected value, difference of CDF to get PMF

```cpp
int N, K;

long double Pr(int x) {
    return pow(static_cast<long double>(x) / K, N);
}

long double round_(long double x) {
    return nearbyint(1e6 * x) / 1e6;
}

void solve() {
    cin >> N >> K;
    long double ans = 0;
    for (int k = 1; k <= K; k++) {
        long double term = k * (Pr(k) - Pr(k - 1));
        ans += term;
    }
    cout << fixed << setprecision(6) << round_(ans) << endl;
}

signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

## Inversion Probability

### Solution 1: expected value, probability, linearity of expectation, indicator random variable

Inversion of weakly increasing order. (could say this is the natural ordering of the sequence)

Use linearity of expectation and instead of solving for the probability of x number of inversions, solve for the probability of each pair being inverted.

Seems lots of folks have trouble getting C++ to work, some kind of rounding error

```cpp
int N;
vector<int> A;
 
long double Pr(int k, int rj, int ri) {
    long double num = max(0, rj - k);
    long double den = rj * ri;
    return num / den;
}
 
void solve() {
    cin >> N;
    A.assign(N, 0);
    for (int i = 0; i < N; i++) {
        cin >> A[i];
    }
    long double ans = 0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < i; ++j) {
            for (int k = 1; k <= A[i]; ++k) {
                ans += Pr(k, A[j], A[i]);
            }
        }
    }
    cout << fixed << setprecision(6) << ans << endl;
}
 
signed main() {
    ios::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    solve();
    return 0;
}
```

The only way I could find to get AC was to use python with Fraction and Decimal module. 

This solution basically iterates over A[i] and then over A[j] where j < i, and then you just need to ask what is the probability that A[j] is greater than A[i].

```py
from decimal import Decimal, ROUND_HALF_EVEN
from fractions import Fraction

def Pr(k, rj, ri):
    return Fraction(rj - k, rj * ri) if k < rj else Fraction(0)
def main():
    N = int(input())
    A = list(map(int, input().split()))
    ans = Fraction(0)
    for i in range(N):
        for j in range(i):
            for k in range(1, A[i] + 1):
                ans += Pr(k, A[j], A[i])
    ans_dec = Decimal(ans.numerator) / Decimal(ans.denominator)
    print(ans_dec.quantize(Decimal('0.000001'), rounding=ROUND_HALF_EVEN))

if __name__ == '__main__':
    main()
```

Also solve the inverse, the probability that A[i] is greater than A[j] for all i < j, which is the same as the probability that A[i] is not less than A[j].

Basicaly you iterate over A[i], and then over A[j] where j > i, and then you just need to ask what is probability that A[j] is not greater than A[i]. 

```py
def Pr(k, ri, rj):
    return Fraction(min(k - 1, rj), rj * ri)
def main():
    N = int(input())
    A = list(map(int, input().split()))
    ans = Fraction(0)
    for i in range(N):
        for j in range(i + 1, N):
            for k in range(1, A[i] + 1):
                ans += Pr(k, A[i], A[j])
    ans_dec = Decimal(ans.numerator) / Decimal(ans.denominator)
    print(ans_dec.quantize(Decimal('0.000001'), rounding=ROUND_HALF_EVEN))

if __name__ == "__main__":
    main()
```

## Stick Game

### Solution 1:

```cpp
```

## Nim Game I

### Solution 1:  grundy numbers + independent sub games for each heap so take the nim sum + grundy number is equal to number of sticks in pile + O(n) time

```py
from functools import reduce
import operator

def main():
    n = int(input())
    heaps = list(map(int, input().split()))
    return 'first' if reduce(operator.xor, heaps) > 0 else 'second'

if __name__ == '__main__':
    T = int(input())
    for _ in range(T):
        print(main())
```

## Nim Game II

### Solution 1:

```cpp
```

## Stair Game

### Solution 1:

```cpp
```

## Grundy's Game

### Solution 1:  grundy numbers + memoization + mex function + independent subgames that are summed up + observe pattern that grundy only equal to 0 for n < 1300 + O(n^2) time complexity

```cpp
#include <bits/stdc++.h>
using namespace std;

int memo[1301];
int thres = 10000;

int grundy(int coins) {
	if (memo[coins] != -1) return memo[coins];
	if (coins <= 2) return 0;
	vector<int> grundy_numbers(thres, 0);
	for (int i = 1; i <= coins/2; i++) {
		if (i == coins - i) continue;
		grundy_numbers[grundy(i) ^ grundy(coins - i)] = 1;
	}
	for (int grundy_number = 0; grundy_number < thres; grundy_number++) {
		if (grundy_numbers[grundy_number] == 0) {
			return memo[coins] = grundy_number;
		}
	}
	return -1;
}

int main() {
	cin.tie(0)->sync_with_stdio(0);
	int n, t;
	cin >> t;
	memset(memo, -1, sizeof(memo));
	grundy(1300);
	while (t--) {
		cin >> n;
		if (n <= 1300) {
			cout << (memo[n] > 0 ? "first" : "second") << endl;
		} else {
			cout << "first" << endl;
		}
	}
	return 0;
}
```

## Another Game

### Solution 1: brute force + expontential time + sprague grundy theorem + use to observe the pattern to derive the simpler solution

```py
from functools import cache
import sys
sys.setrecursionlimit(1_000_000)
sys.stdout = open('output.txt', 'w')

@cache
def coin_game(n, heaps):
    if all(h == 0 for h in heaps):
        return 0
    grundy_numbers = set()
    for mask in range(1, 1 << n):
        nei_heaps = list(heaps)
        below_zero = False
        for i in range(n):
            if (mask>>i)&1:
                if nei_heaps[i] == 0:
                    below_zero = True
                    break
                nei_heaps[i] -= 1
        if not below_zero:
            grundy_numbers.add(coin_game(n, tuple(nei_heaps)))
    # mex function implementation
    grundy_number = 0
    while grundy_number in grundy_numbers:
        grundy_number += 1
    print(heaps, 'g =', grundy_number)
    return grundy_number

if __name__ == '__main__':
    n = 4
    heaps = tuple([8, 8, 8, 8])
    print(coin_game(n, heaps))
    sys.stdout.close
```

### Solution 2:  periodicity observed from using sprague grund's theorem + if all the numbers are even then the grundy number is 0 and a losing state for first player + first player only wins if at least one number is odd

```py
def main():
    n = int(input())
    heaps = list(map(int, input().split()))
    return 'first' if any(h&1 for h in heaps) else 'second'
    
if __name__ == '__main__':
    T = int(input())
    for _ in range(T):
        print(main())
```


