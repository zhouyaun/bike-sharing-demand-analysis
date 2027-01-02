# Data Dictionary — Bike Sharing (daily)

Source: UCI Bike Sharing, DOI 10.24432/C5W894, CC BY 4.0. One row = one day.

| Variable | Type | Definition | Used as |
|---|---|---|---|
| `dteday` | date | Calendar date, 2011-01-01–2012-12-31 | index |
| `cnt` | int | Total daily rentals (= `casual` + `registered`) | outcome |
| `casual`, `registered` | int | Rentals by user type | **excluded (target leakage)** |
| `yr` | 0/1 | 0 = 2011, 1 = 2012 | predictor `year_2012` |
| `season` | 1–4 | Verified vs month: 1 winter, 2 spring, 3 summer, 4 autumn | dummies (winter = reference) |
| `holiday` | 0/1 | Public holiday | predictor |
| `workingday` | 0/1 | Neither weekend nor holiday | predictor |
| `weathersit` | 1–3 observed | 1 clear/few clouds, 2 mist/cloud, 3 light rain/snow (4 = severe, absent) | dummies (clear = reference) |
| `temp` | 0–1 | Normalised temperature; °C = `temp` × 41 | `temp_c − 20` and its square |
| `atemp` | 0–1 | Feels-like temperature; °C = `atemp` × 50 | excluded (r = 0.992 with `temp`) |
| `hum` | 0–1 | Normalised humidity; % = `hum` × 100 (one implausible 0, 2011-03-10) | per 10 percentage points |
| `windspeed` | 0–1 | Normalised wind speed; km/h = `windspeed` × 67 | per 10 km/h |
| `mnth`, `weekday`, `instant` | int | Month, weekday (0 = Sunday), row id | not used in main model |
