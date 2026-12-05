# Drift and explainability results

All numbers come from `python -m src.drift`, `python -m src.explain` and the tables in this folder.

## Data drift (Population Stability Index against 2015 to 2019, all 9,487,460 sales)

- Input features hardly drift. Up to the middle of 2025 the largest quarterly PSI of any input (property type, tenure, new build, region, deprivation decile, latitude, longitude) stays below 0.035, well under the usual 0.1 warning level.
- The one input that crosses 0.1 is the new build flag in 2025 Q4 (0.150). This matches the registration lag seen in the exploratory analysis, where new builds fall to 2.7% of recorded sales, so it is a data completeness issue rather than a market change.
- The sale price itself drifts strongly. Its PSI first passes 0.1 in 2021 Q1 (0.158), passes 0.25 in 2025 Q1 (0.284) and is 0.212 for 2025 as a whole.

## Does PSI warn before the model fails?

The static LightGBM model trained on 2015 to 2019 starts at 17.1% MdAPE in 2020 Q1. Its error first goes more than 2 points above that in 2022 Q1 and reaches 23.3% in 2025 Q2. By 2025 Q4 it undervalues the median sale by 18.3%.

- Price PSI went above 0.1 four quarters before the error crossed the 2 point line (2021 Q1 against 2022 Q1).
- Across the 24 test quarters, price PSI is strongly rank correlated with the static model's error (Spearman rho 0.70, p = 0.0001) and with the error in the following quarter (rho 0.69, p = 0.0003).
- The largest input PSI is not related to the error (rho 0.21, p = 0.33; next quarter rho 0.12, p = 0.60).

So the model failed because the relationship between features and price changed (prices rose for the same homes), not because the mix of homes changed. Monitoring input features alone would have missed it. Monitoring the price distribution of new sales gave a usable early warning, but it needs sale prices, which arrive with the registration lag.

## SHAP by market regime

One LightGBM model per regime, each trained on 100,000 sales and explained on 10,000 held out sales, repeated with 3 seeds. TreeSHAP values add up to the model output in every run (largest gap 5e-14). Effects are shown relative to a reference level, as the mean grouped SHAP value converted to a percentage.

| Effect | Pre-COVID | COVID and SDLT holiday | Higher rates |
|---|---|---|---|
| Detached vs terraced | +70.7% | +72.9% | +72.0% |
| Semi-detached vs terraced | +15.8% | +17.0% | +17.4% |
| Flat vs terraced | -10.7% | -8.7% | -10.2% |
| Leasehold vs freehold (seed 1) | -13.7% | -17.9% | -20.7% |
| Least vs most deprived decile | +38.5% | +33.2% | +33.7% |
| London vs North East | +331% | +328% | +317% |
| Wales vs North East | +8.2% | +13.5% | +20.8% |
| North West vs North East | +22.4% | +31.1% | +35.3% |
| West Midlands vs North East | +36.2% | +42.0% | +44.8% |
| South East vs North East | +129.5% | +132.0% | +125.8% |

Seed to seed ranges are mostly within about 1 to 3 percentage points, but up to about 7 for the South East and 10 for London, so the London and South East changes are close to the noise while the shifts for Wales, the North West, the Midlands, tenure and deprivation are clearly larger than it.

- Once location and tenure are held constant, the property type effects are almost stable. The raw gap between flats and houses that opened after 2020 is mostly explained by other features, not by a change in the type premium itself.
- The leasehold discount grew steadily, from about 14% to about 21%, and the importance of tenure rose from 0.057 to 0.085.
- The location premium narrowed: the North West, Midlands, Wales and Yorkshire gained against the North East, while London and the South East may have lost a little (within the seed range). Location stays the most important group but its importance fell from 0.390 to 0.354.
- The deprivation gradient flattened after 2020 (38.5% down to about 33%).
- "Time within regime" importance partly reflects how long each regime is (5.2, 1.8 and 4 years), so it should not be compared directly across regimes.
