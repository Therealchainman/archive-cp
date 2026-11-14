# Everbody Codes 2026

# Melody Made of Code [ No. 3 ]

# Quest 1: Scales, Bags and a Bit of a Mess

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

# The Lord of the Wings

# Quest 1: The Coneservation

## Part 1

### Solution 1: 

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

### Solution 1: 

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

### Solution 1: 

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

# Quest 2: The Axeperiment

## Part 1

### Solution 1: 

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

### Solution 1: 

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

### Solution 1: 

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

# Quest 3: The ISOlation

## Part 1

### Solution 1: 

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

### Solution 1: 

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

### Solution 1: 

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

# Quest 2: The Axeperiment

## Part 1

### Solution 1: 

```rust

```

## Part 2

### Solution 1: 

```rust

```

## Part 3

### Solution 1: 

```rust

```

# Quest 2: The Axeperiment

## Part 1

### Solution 1: 

```rust

```

## Part 2

### Solution 1: 

```rust

```

## Part 3

### Solution 1: 

```rust

```