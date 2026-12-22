# OOD-DiskANN Patch Notes

## Problem

The OOD-DiskANN paper defines the RobustVamana entry point as the point closest
to the centroid of the base dataset `X`.

The upstream `ood-queries` implementation instead computed this entry point
over the combined set:

```text
X union Q
```

where `Q` is the sampled query set used during OOD graph construction. This
means the implementation could choose a sampled query vector as the graph entry
point, even though the paper specifies that the entry point should be selected
from the base dataset.

## Fix

We changed `calculate_entry_point()` so that both the centroid computation and
nearest-point search are restricted to the base-vector range:

```text
[0, _nd - _num_query_pts)
```

Here, `_num_query_pts` is the number of sampled query vectors appended to the
base data during OOD construction. Therefore `_nd - _num_query_pts` is the size
of the base dataset `X`.

With this change, the graph entry point is selected from `X`, matching the
paper's RobustVamana definition.

## Scope

This patch only changes build-time entry point selection.

It does not change:

- Vamana graph construction
- RobustPrune
- RobustStitch
- search-time logic

When no sampled query vectors are present, `_num_query_pts` is zero, so the
range remains the full dataset and the original regular DiskANN-style behavior
is preserved.
