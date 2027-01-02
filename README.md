# Bike Sharing Demand Analysis

**How do weather and calendar factors relate to daily bike-share rentals,
and how much can we trust the estimates?**

[中文说明](README.zh-CN.md) · [Data dictionary](DATA_DICTIONARY.md) ·
[Data source & licence](data/README.md)

> Personal learning project by Zhou Yuan (applied statistics student).
> Code and documentation were organised with AI assistance; all numbers
> below come from running `src/analysis.py` on the committed data and were
> reviewed by the author. This is an associational analysis of one city's
> 2011–2012 data — not a causal estimate and not a production forecast.

## Key findings (negative binomial main model, other variables held fixed)

| Finding | Estimate | Uncertainty / caveat |
|---|---|---|
| Temperature peak | ≈ **26.4 °C** | 95% CI 25.2–27.7 °C (delta method) |
| Light rain/snow vs clear | **−50.8%** rentals | 95% CI −56.0% to −45.0%; only 21 such days |
| Mist/cloud vs clear | **−8.8%** | 95% CI −12.6% to −4.8% |
| Humidity +10 pp | **−5.1%** | 95% CI −6.7% to −3.6% |
| Wind +10 km/h | **−12.5%** | 95% CI −15.4% to −9.4% |
| Holiday vs not | **−13.7%** | 95% CI −21.9% to −4.7%; only 21 holidays |
| Working day | **+4.2%** | 95% CI +0.5% to +8.0%; weak evidence (p = 0.025) |
| 2012 vs 2011 | **+57.5%** | Absorbs system growth (users/stations/fleet); do not extrapolate as a pure time trend |

Full coefficients with standard errors and CIs:
[`outputs/coefficients_negative_binomial.csv`](outputs/coefficients_negative_binomial.csv).

![Daily rentals](outputs/fig1_time_series.svg)
![Model effects and temperature curve](outputs/fig3_nb_effects.svg)

## Data

- UCI *Bike Sharing* dataset, Capital Bikeshare (Washington, D.C.),
  731 daily records, 2011-01-01 to 2012-12-31, no missing values.
  DOI [10.24432/C5W894](https://doi.org/10.24432/C5W894), CC BY 4.0.
- Outcome `cnt` = daily rentals (mean 4,504, median 4,548, range 22–8,714).
- **Leakage control:** `casual` and `registered` sum exactly to `cnt`, so
  they are excluded as predictors. Feels-like temperature (`atemp`,
  r = 0.992 with temperature) is also dropped to avoid collinearity.
- Season coding was verified against month (1 = winter … 4 = autumn),
  which contradicts the dataset's own readme — see `data/README.md`.
- One implausible record (humidity = 0 on 2011-03-10) is retained and
  flagged; sensitivity checks below cover extreme days.

## Methods

Five models with the same covariates (year, season, holiday, working day,
weather, temperature centred at 20 °C and its square, humidity, wind):
OLS (linear / quadratic temperature), log-OLS (Duan smearing correction),
Poisson, and negative binomial (NB2).

- **Why negative binomial:** the Poisson Pearson dispersion is ≈ **114.3**
  (≫ 1, severe overdispersion), so Poisson standard errors would be far
  too small. NB estimates α = 0.0485 (dispersion ≈ 0.75) and improves AIC
  from 96,958 to **12,030**.
- **Diagnostics:** max VIF 4.74; OLS Breusch–Pagan p < 0.001
  (heteroskedasticity); Durbin–Watson 1.21 and residual lag-1 correlation
  0.395 (positive autocorrelation — see Limitations); max Cook's distance
  0.097 on 2012-10-29 (Hurricane Sandy), retained as a real event.
- **Sensitivity:** excluding the Sandy days or the top-10 Cook's-distance
  days moves the rain estimate from −50.8% to −48.9% / −45.4% and the
  temperature peak stays at 26.3–26.5 °C
  ([`outputs/sensitivity_analysis.csv`](outputs/sensitivity_analysis.csv)).

### Validation: shuffled CV vs time-series CV (important)

| Model | Shuffled 5-fold CV RMSE | Expanding-window CV RMSE |
|---|---|---|
| OLS (linear temp) | 833 | 1,150 |
| OLS (quadratic temp) | 770 | **1,044** |
| log-OLS | 737 | 1,429 |
| Poisson | 685 | 1,168 |
| Negative binomial | 703 | 1,297 |

Shuffled k-fold on time-ordered data leaks neighbouring days across the
train/test boundary and measures *interpolation*, so it is optimistic.
The expanding-window evaluation (train on the past, test on the next
block; test period 2012-03-14 to 2012-12-31, 293 days) is the honest
forward-looking estimate — and it is much worse, mainly because the
2011→2012 level shift (+57.5%) cannot be learned from mostly-2011
training data. Conclusion: this model is defensible for **explaining
conditional associations** (effect sizes with CIs), not for forecasting
future demand levels without recent data and a trend/growth component.
Covariates are same-day weather, so even the time-series CV assumes
weather is known, not forecast.

## Limitations

- **Not causal:** no price, promotions, station density, fleet supply or
  competitor variables; rentals are also capped by available bikes.
  Coefficients are conditional associations.
- **Autocorrelation:** NB standard errors are model-based and do not
  account for serial correlation (DW = 1.21), so CIs are likely somewhat
  too narrow. HAC / Newey–West or block-bootstrap SEs are a next step.
- **Small cells:** light rain/snow (21 days) and holidays (21 days)
  estimates are imprecise; scenario prediction intervals in
  `outputs/scenario_predictions.csv` are wide and can exceed the observed
  maximum — treat them as uncertainty illustrations, not plans.
- **External validity:** one city, 2011–2012, pre-e-bike era. Re-estimate
  on recent local data before operational use.
- MAPE is reported only for reference: it explodes on near-zero days
  (minimum 22 rentals).

## Reproduce

```bash
pip install -r requirements.txt   # Python >= 3.10
python src/analysis.py            # writes outputs/ (CSVs, SVGs, summary.json)
python -m unittest discover -s tests
```

Random seed is fixed (`20261228`) for the shuffled CV; the time-series CV
is deterministic. Expected headline outputs: n = 731, Poisson dispersion
≈ 114.3, NB α ≈ 0.0485, temperature peak ≈ 26.4 °C.

## Repository layout

```
data/day.csv            committed copy of UCI daily data (CC BY 4.0)
data/README.md          provenance, licence, field notes
DATA_DICTIONARY.md      variable definitions and transformations
src/analysis.py         full pipeline (cleaning, models, diagnostics, figures)
outputs/                tables, figures, summary.json (regenerated by the script)
tests/test_smoke.py     checks headline numbers in summary.json
```

## Licence

Code and documentation: MIT (see `LICENSE`). Dataset: CC BY 4.0,
Fanaee-T (2013), UCI Machine Learning Repository.
