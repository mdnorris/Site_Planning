# Site Planning

Chooses where and when to build LTE network sites by weighing radio interference against financial return. This is the fuller version of the approach in [tower_selection](https://github.com/mdnorris/tower_selection), with county segments and more than one site type.

## How it works

1. Load candidate sites and usage for one segment of a county.
2. Estimate signal strength and signal-to-interference-plus-noise ratio (SINR) from path loss.
3. Calculate net present value (NPV) for build years 2021 to 2030, and assign each site its first viable year.
4. Within each year, test candidates against the sites already selected. Reject those that make a site unprofitable or degrade signal quality too far.
5. Add right-of-entry (ROE) sites where they cover areas that the selected pole sites do not.
6. Merge the segments and calculate the county result.

## Files

| File | Contents |
| --- | --- |
| `site_selection.py` | Site selection for one county segment |
| `seg_merge.py`, `segment_merge.py` | Combine segments and calculate the final NPV |
| `rf_training.py` | Simplified version with generic column names |

Earlier development versions are in [RF_Analysis](https://github.com/mdnorris/RF_Analysis).

## Status

This is archived research code from 2020. The site, usage, financial and LTE input files are not included, so it does not run as is. It also uses `DataFrame.append`, which needs a pandas version below 2.0.

**Stack:** Python, pandas, NumPy
