# Reference tables for birth-chart SVD

## `sign_trait_lookup.csv`

The canonical 12 x 7 lookup matrix. Each sign has one active element column and one active modality column. `sign_index` gives a stable ordering for modeling and plotting.

The binary columns are:

```text
fire, earth, air, water, cardinal, fixed, mutable
```

## `planet_trait_feature_schema.csv`

The SVD-ready feature ordering for a person-by-feature matrix. It expands the seven sign traits across the ten planets, producing 70 columns:

```text
Person x (Planet x Trait) = 6 x 70
```

Each chart's planet sign can be joined to `sign_trait_lookup.csv`, and each active trait can then be placed into the corresponding `feature_name` column.

Example:

```text
Kim's Mercury = Scorpio
Scorpio -> Water=1, Fixed=1
Mercury_Water=1, Mercury_Fixed=1
all other Mercury trait columns=0
```

This creates a transparent, reproducible input for:

```text
X = U Sigma V^T
```

The table describes the encoding only. It does not make predictive claims about astrology.
