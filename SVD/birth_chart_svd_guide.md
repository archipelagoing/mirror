# SVD for Birth Chart Feature Engineering

## Goal

Use singular value decomposition (SVD) to demonstrate dimensionality reduction and latent-factor discovery on encoded birth-chart data.

This project should be framed as an analysis of encoded chart structure. SVD alone does not demonstrate that astrology predicts personality or life outcomes.

## 1. Start with a sign lookup matrix

Represent each zodiac sign with binary element and modality features:

| Sign | Fire | Earth | Air | Water | Cardinal | Fixed | Mutable |
|---|---:|---:|---:|---:|---:|---:|---:|
| Aries | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| Taurus | 0 | 1 | 0 | 0 | 0 | 1 | 0 |
| Gemini | 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| Cancer | 0 | 0 | 0 | 1 | 1 | 0 | 0 |
| Leo | 1 | 0 | 0 | 0 | 0 | 1 | 0 |
| Virgo | 0 | 1 | 0 | 0 | 0 | 0 | 1 |
| Libra | 0 | 0 | 1 | 0 | 1 | 0 | 0 |
| Scorpio | 0 | 0 | 0 | 1 | 0 | 1 | 0 |
| Sagittarius | 1 | 0 | 0 | 0 | 0 | 0 | 1 |
| Capricorn | 0 | 1 | 0 | 0 | 1 | 0 | 0 |
| Aquarius | 0 | 0 | 1 | 0 | 0 | 1 | 0 |
| Pisces | 0 | 0 | 0 | 1 | 0 | 0 | 1 |

This is a 12 x 7 lookup matrix. A dot product counts shared traits. For example, Aries and Leo share Fire, so their dot product is 1.

## 2. Understand the limitation

The 12 x 7 matrix is a good first demonstration, but it is too simple to support a rich machine-learning result. Every sign has exactly one element and one modality, so SVD will mostly rediscover the predefined astrology categories.

The matrix is useful for explaining:

- Numeric feature encoding
- Dot products and similarity
- Matrix factorization
- Singular values and latent dimensions

## 3. Encode each person's planets

Use the lookup matrix to encode every planet in every person's chart. Build a person-by-feature matrix with planet-specific traits:

```text
Person x (Planet x Trait)
6 people x (10 planets x 7 traits) = 6 x 70 matrix
```

Examples:

```text
Kim x Mercury x Water = 1
Kim x Mercury x Mutable = 0
Kim x Venus x Earth = 1
```

This preserves the distinction between, for example, Mercury in Water and Venus in Water instead of collapsing all placements into one overall count.

## 4. Apply SVD

Let `X` be the person-by-feature matrix:

```text
X = U Sigma V^T
```

Interpretation:

- `U`: latent profiles of the six people
- `Sigma`: importance of each latent dimension
- `V^T`: planet-trait combinations driving each dimension

For a compact representation, keep the first `k` singular values and vectors:

```text
X_k = U_k Sigma_k V_k^T
```

Compare the reconstruction error as `k` changes.

## 4A. Full worked example with the six birth charts

This example uses the ten planets in the six verified person-specific CSV files. It creates one row per person and seven binary traits for each planet.

### Step 1: Define the feature order

Keep the feature order fixed so every row means the same thing:

```text
[Sun_Fire, Sun_Earth, Sun_Air, Sun_Water,
 Sun_Cardinal, Sun_Fixed, Sun_Mutable,
 Moon_Fire, Moon_Earth, ...,
 Pluto_Cardinal, Pluto_Fixed, Pluto_Mutable]
```

There are ten planets and seven traits per planet, so the matrix has 70 columns.

### Step 2: Encode one placement

Kim's Mercury is Scorpio. The sign lookup row for Scorpio is:

```text
Scorpio = [0, 0, 0, 1, 0, 1, 0]
```

Therefore Kim's Mercury block is:

```text
[Mercury_Fire, Mercury_Earth, Mercury_Air, Mercury_Water,
 Mercury_Cardinal, Mercury_Fixed, Mercury_Mutable]

[0,             0,              0,            1,
 0,              1,              0]
```

Kim's Mercury contributes `1` to `Mercury_Water` and `Mercury_Fixed`, and `0` to the other five Mercury features.

### Step 3: Build the complete matrix

The six rows are:

```text
Kourtney Kardashian
Kim Kardashian
Khloe Kardashian
Kendall Jenner
Kylie Jenner
Kris Jenner
```

The construction code is:

```python
import csv
from pathlib import Path
import numpy as np

traits = ["fire", "earth", "air", "water",
          "cardinal", "fixed", "mutable"]
planets = ["Sun", "Moon", "Mercury", "Venus", "Mars",
           "Jupiter", "Saturn", "Uranus", "Neptune", "Pluto"]

with open("RefTables/sign_trait_lookup.csv", newline="") as f:
    sign_lookup = {
        row["sign"]: np.array([int(row[t]) for t in traits])
        for row in csv.DictReader(f)
    }

rows = []
people = []
for path in sorted(Path("birthCharts").glob("*.csv")):
    if path.name in {
        "accuracy_grades.csv", "birth_details.csv",
        "chart_points_and_angles.csv", "element_modality_counts.csv",
        "planetary_placements.csv"
    }:
        continue

    with open(path, newline="") as f:
        records = list(csv.DictReader(f))

    placements = {
        row["item"]: row
        for row in records
        if row["category"] == "planet"
    }

    row = []
    for planet in planets:
        sign = placements[planet]["sign"]
        row.extend(sign_lookup[sign])

    people.append(path.stem)
    rows.append(row)

X = np.array(rows, dtype=float)
print(X.shape)       # (6, 70)
```

Each row contains exactly ten active element/modality pairs, one for each planet. Each planet contributes two ones: one element and one modality. Therefore every row has 20 active values and 50 zeros.

### Step 4: Factor the matrix

```python
U, singular_values, Vt = np.linalg.svd(X, full_matrices=False)

print(U.shape)                 # (6, 6)
print(singular_values.shape)   # (6,)
print(Vt.shape)                # (6, 70)

variance = singular_values**2
variance_ratio = variance / variance.sum()
print(variance_ratio)
```

The factorization is:

```text
X = U @ diag(singular_values) @ Vt
```

Because there are only six people, there can be at most six non-zero singular values. The first singular value captures the strongest shared structure across all six charts; later values capture progressively more person-specific differences.

### Step 5: Make a two-dimensional representation

```python
scores = U[:, :2] * singular_values[:2]

for person, point in zip(people, scores):
    print(person, point[0], point[1])
```

The two numbers for each person are coordinates in the first two latent dimensions. People close together in this plot have similar encoded planet-trait profiles under this representation.

### Step 6: Explain each latent dimension

```python
feature_names = [
    f"{planet}_{trait.title()}"
    for planet in planets
    for trait in traits
]

for component in range(2):
    strongest = np.argsort(np.abs(Vt[component]))[::-1][:10]
    print(f"Component {component + 1}")
    for index in strongest:
        print(feature_names[index], Vt[component, index])
```

The largest absolute values in a row of `Vt` identify the planet-trait features most associated with that latent dimension. For example, if `Moon_Water`, `Sun_Water`, and `Venus_Water` have large loadings, that component can be described as a water-emphasis axis in the encoded data. If `Mars_Fixed` and `Pluto_Fixed` dominate another component, it can be described as a fixed-modality axis.

The sign of a loading is arbitrary: multiplying an entire SVD component by `-1` produces an equally valid factorization. Interpret the magnitude and the relative pattern, not the sign by itself.

### Step 7: Reconstruct with fewer dimensions

```python
for k in [1, 2, 3]:
    X_k = (U[:, :k]
           @ np.diag(singular_values[:k])
           @ Vt[:k, :])
    error = np.linalg.norm(X - X_k, ord="fro")
    print(k, error)
```

This shows how much information is lost when the 70-dimensional feature matrix is compressed to one, two, or three dimensions. A useful plot is reconstruction error versus `k`.

### What information this example finds

The SVD can reveal:

1. **Shared chart structure:** which element/modality combinations appear repeatedly across the six people.
2. **Person similarity:** which people have similar planet-specific encodings.
3. **Planet-specific drivers:** whether a latent dimension is driven more by Moon, Sun, Venus, or another planet.
4. **Compression quality:** how many latent dimensions are needed to approximate the original 70-feature matrix.
5. **Outlier structure:** whether one person is far from the others in the reduced representation.

It cannot establish that the latent dimensions correspond to real psychological traits, and six people are far too few for a generalizable predictive model. The result demonstrates unsupervised representation learning and matrix factorization on a small, interpretable dataset.

## 5. Add richer feature blocks

After the first SVD demonstration, add separate feature groups for:

- Houses
- Retrograde status
- Exact degree, represented with sine/cosine values to preserve circularity
- Planet weights
- Aspects

Avoid treating a degree like an ordinary linear number. The difference between 29 degrees and 0 degrees should be considered small, not large.

## 6. Recommended project sequence

1. Validate the 12 x 7 sign lookup matrix.
2. Encode each planet for each person.
3. Build the 6 x 70 person-by-planet-trait matrix.
4. Run SVD and inspect singular values.
5. Plot the people in the first two latent dimensions.
6. Inspect the largest entries in `V^T` to explain each latent dimension.
7. Add houses, retrogrades, degrees, and aspects as later feature blocks.

## 7. Framing the result

Use this claim:

> SVD discovers low-dimensional structure in encoded birth-chart data.

Do not claim that SVD demonstrates astrology's predictive validity. SVD is an unsupervised linear-algebra method for finding structure in the representation that was provided to it.
