# House Prices and Market Drift in England and Wales

This repository holds the code for my MSc project on how well machine learning valuation models generalise across space and across market regimes. I use HM Land Registry Price Paid Data for 2015 to 2025, linked to ONS postcode geography and official deprivation indices.

The project is built in phases. Phase 1 is the data pipeline: it downloads every source, cleans the sales, links them to geography and deprivation, adds the base features, and writes a data quality report. Phase 2 is the exploratory analysis in `notebooks/01_eda.ipynb`. Phase 3 trains the baselines and machine learning models and compares them under four validation designs. Phase 4 measures drift and explains how the drivers of price changed between market regimes. Phase 5 is a Streamlit dashboard that brings it all together.

## Data sources

| Source | What I use it for |
|---|---|
| HM Land Registry Price Paid Data, yearly files 2015 to 2025 | Every residential sale: price, date, postcode, property type, new build flag, tenure |
| ONS Postcode Directory (August 2026) | Coordinates, region, local authority and LSOA (2011) for each postcode |
| English Indices of Deprivation 2019 (MHCLG) | IMD decile for English LSOAs |
| Welsh Index of Multiple Deprivation 2019 (Welsh Government) | WIMD decile for Welsh LSOAs |
| Bank of England Bank Rate history | Rate in force on each sale date |

None of these need registration or an API key. The pipeline downloads them itself.

Contains HM Land Registry data © Crown copyright and database right 2026. This data is licensed under the Open Government Licence v3.0.
Source: Office for National Statistics licensed under the Open Government Licence v3.0. Contains OS data © Crown copyright and database right 2026. Contains Royal Mail data © Royal Mail copyright and database right 2026.
Deprivation data: Ministry of Housing, Communities and Local Government and Welsh Government, Open Government Licence v3.0.
Bank Rate: Source: Bank of England.

## Running it

```
pip install -r requirements.txt
python -m src.pipeline            # all years, about 15 minutes
python -m src.pipeline --years 2024 2025
python -m pytest
python -m src.eda                 # tables in reports/eda, figures in reports/figures
python -m src.experiments         # tuning and all validation designs, about 20 minutes on 4 cores
python -m src.report_models       # figures 7 to 10 and reports/models/results.md
python -m src.drift               # PSI by quarter and year, drift vs error
python -m src.explain             # one LightGBM per regime, TreeSHAP, 3 seeds (about 18 minutes)
python -m src.report_drift        # figures 11 to 17
python -m src.build_app_data      # small aggregated files and the valuation model for the dashboard
streamlit run app/app.py
```

The yearly CSVs are about 170 MB each, so I delete each one once it has been converted to Parquet. Pass `--keep-raw` to keep them.

### What is in this folder

The downloaded and processed data (`data/`, about 640 MB) is not included, because the pipeline downloads it again from the original sources. The large intermediate files are left out too: `reports/models/predictions.parquet` (about 110 MB, made by `src.experiments`) and the per regime SHAP values and models in `reports/drift/` (made by `src.explain`). Everything else is here: all result tables, all figures, the data quality report and `app/data/`.

So two things work straight away without downloading anything:

```
pip install -r requirements.txt
python -m pytest                  # 33 tests, synthetic data only
streamlit run app/app.py          # the dashboard reads app/data/ only
```

To rebuild every result from scratch, run the full list above in order.

## Cleaning decisions

- I keep only standard price paid transactions (category A). Category B covers repossessions, buy to let purchases by companies and other non market transfers, which do not reflect normal house prices.
- I drop the "other" property type, which mixes commercial and unusual properties, and any tenure that is not freehold or leasehold.
- I remove sales below £10,000 and above the 99.9th percentile. I take the percentile within each year so that a decade of price growth does not change which sales count as extreme.
- I drop house number, flat number, street, locality, town, district and county as soon as the file is read. The full postcode is used only for the geography join and is then reduced to postcode district and sector. The output therefore holds no address level information.
- Sales whose postcode is missing or cannot be found in the postcode directory are dropped, and the report counts them.
- Deprivation is used as a decile within each nation, because the English and Welsh indices are ranked separately and are not directly comparable.
- Regimes are labelled as pre COVID (before 23 March 2020), COVID and stamp duty holiday (23 March 2020 to the end of 2021) and higher rates (2022 onwards).

## Output

`data/processed/sales/` is a Parquet dataset partitioned by year with one row per sale:

| Column | Meaning |
|---|---|
| transaction_id | Land Registry identifier |
| date, year, month, quarter, months_since_start | Sale date and time features (months counted from January 2015) |
| price, log_price | Sale price in pounds and its natural log (the modelling target) |
| property_type, new_build, tenure | D, S, T or F; new build flag; F or L |
| postcode_district, postcode_sector | For example WS13 and WS13 6 |
| lsoa11, lad_code, lad_name, region_code, region_name, nation | Area codes and names (Wales is treated as one region) |
| lat, lon | Postcode centroid |
| imd_decile | 1 is most deprived, within nation |
| bank_rate | Bank Rate in force on the sale date |
| regime | pre_covid, covid_sdlt or higher_rates |

`reports/data_quality.md` shows the rows kept at each cleaning step for every year, the postcode match rate, the reference data checks and the result of each quality check.

## Exploratory analysis

`notebooks/01_eda.ipynb` walks through the main patterns with my commentary. The points that shape the modelling are:

- Raw prices are heavily right skewed (skewness about 3.9) while log price is close to symmetric (about 0.1), so I model log price.
- Local authority prices are strongly clustered in space (Moran's I of 0.86 with eight nearest neighbours, p = 0.001), which is why I group spatial cross-validation folds by local authority.
- Flats and houses diverged after 2020, and regions grew at different rates in each regime, so I expect the drivers of price to drift.
- New builds look under-recorded in the last months of 2025, probably because first registrations reach the Land Registry later.

## Models and validation

I train on a fixed random sample of 30,000 sales per year (330,000 in total, seed 42), because fitting five models under four designs on all 9.5 million rows is not practical on a laptop. The models are:

- an area median baseline (median log price of the postcode district and property type in the training data, falling back to local authority, region and type),
- a hedonic regression (ordinary least squares on log price),
- Random Forest, XGBoost and LightGBM.

All learned models get the same features: property type, tenure, new build, region, coordinates, deprivation decile, month, a monthly time index, and smoothed target encodings of postcode sector, postcode district and local authority. The encodings are computed inside each training set only, and out of fold for the training rows, so no sale ever sees its own price. Tree hyperparameters were tuned on a hold-out split of 2015 to 2019.

The four designs are random 5-fold cross-validation, spatial 5-fold cross-validation grouped by local authority, a temporal hold-out (train 2015 to 2019, test each year from 2020 to 2025) and a rolling retrain (train on the five years before each test year).

What came out:

- Under random cross-validation XGBoost and LightGBM reach a median absolute percentage error of about 17%. Under spatial cross-validation the best model is about 27%, and for 67% of sales the spatial error is larger than the random one. Random splits clearly overstate how well a model transfers to an unseen area.
- Trained on 2015 to 2019, the tree models undervalue later sales by about 16% from 2022 onwards, because trees cannot extrapolate the time trend. The hedonic regression extrapolates its linear trend and stays within about 5% of zero bias. Retraining on a rolling window brings LightGBM back to about 17.5% in 2025, against 23% for the static model.
- The ranking of models is not the same under every design, which is the main reason for testing more than one design.

Price Paid Data has no floor area or room count, which limits accuracy for every model. Full tables are in `reports/models/results.md`.

## Drift and explainability

I measure drift with the Population Stability Index against 2015 to 2019, on all sales, by quarter. For explainability I train one LightGBM model per regime on 100,000 sales, explain 10,000 held out sales with TreeSHAP, and repeat this with three seeds so I can tell real shifts from noise. SHAP values are summed into feature groups (location, property type, tenure, new build, deprivation, time).

- The inputs barely drift (largest quarterly PSI under 0.035 until late 2025, where the new build share drops because of registration lag), but the price distribution does (PSI above 0.1 from 2021 Q1, 0.21 for 2025).
- Price PSI moved above 0.1 four quarters before the static model's error rose by more than 2 points, and it is rank correlated with the error (Spearman 0.70). Input PSI is not (0.21, p = 0.33). The failure was concept drift, not a change in the mix of homes.
- With location held constant the property type effects hardly moved. The leasehold discount grew from about 14% to 21%, the location premium of the North West, the Midlands and Wales over the North East grew, and the deprivation gradient flattened.

Details are in `reports/drift/summary.md`.

## Dashboard

`streamlit run app/app.py` opens a dashboard with five tabs:

- **Price trends:** quarterly median price and sales for England and Wales, a nation, region, local authority or postcode district, by property type.
- **Valuation:** enter a postcode, property type, tenure and new build flag to get a LightGBM estimate as at December 2025, an 80% range taken from the model's real errors, and a SHAP breakdown of what pushed the estimate up or down. The model is trained on 150,000 sales from 2021 to 2025, and the page states its typical error.
- **Model drift:** error by test year for any model under the static and rolling designs, quarterly PSI, and the SHAP effects of property type, region, deprivation and tenure in each regime.
- **Map:** local authorities coloured by 2025 median price, growth since 2019, or LightGBM error under random and spatial validation.
- **About and data:** method, privacy, limitations and the data credits.

The dashboard only reads `app/data/` (about 29 MB), which `python -m src.build_app_data` creates from the pipeline outputs. It holds quarterly medians with at least five sales, local authority summaries, a postcode to area lookup, the valuation model and the result tables, and never any individual sale. Screenshots are in `reports/figures/dashboard/`.

### Screenshots

**Price trends**

![Price trends tab](reports/figures/dashboard/trends.png)

**Valuation**

![Valuation tab](reports/figures/dashboard/valuation.png)

**Model drift**

![Model drift tab](reports/figures/dashboard/drift.png)

**Map**

![Map tab](reports/figures/dashboard/map.png)

## Layout

```
src/
  config.py      paths, URLs, thresholds and regime dates
  download.py    downloads with size checks and retries
  ppd.py         reading and cleaning Price Paid Data
  geography.py   postcode directory and deprivation joins
  features.py    time, location, Bank Rate and regime features
  quality.py     data quality checks and the report
  pipeline.py    runs everything
  eda.py         exploratory tables and figures
  model_data.py  sampling, target encoding and the feature matrix
  models.py      baseline, hedonic regression and tree models
  evaluation.py  AVM metrics and paired Wilcoxon tests
  experiments.py tuning and the four validation designs
  report_models.py  result figures and summary
  drift.py       PSI monitoring and drift vs error
  explain.py     per regime models and grouped TreeSHAP
  report_drift.py  drift and SHAP figures
  build_app_data.py  aggregated files and valuation model for the dashboard
  valuation.py   postcode lookup, estimate, range and SHAP breakdown
app/
  app.py         Streamlit dashboard
  data/          files the dashboard reads
notebooks/       exploratory analysis with commentary
tests/           unit tests for the pipeline, models, drift, SHAP and the dashboard
reports/         data quality report, EDA, model, drift and SHAP results and all figures
```
