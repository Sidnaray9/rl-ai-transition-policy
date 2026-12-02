# Data

Four public US macro series from FRED (Federal Reserve Bank of St. Louis): `UNRATE`, `GDPC1`, `GFDEGDQ188S` and `DGS10`. They are small (about 300 KB in total) and are included so `empirical_ranges.py` runs out of the box.

They are used only for the plausibility check that compares the model's ranges with US history. Nothing in the model is trained or estimated on them.

Series IDs, transformations, coverage and download dates are in [`README_FRED.md`](README_FRED.md), which `empirical_ranges.py` regenerates. To refresh the data, download each series as CSV from `https://fred.stlouisfed.org/series/<SERIES_ID>` into this folder.
