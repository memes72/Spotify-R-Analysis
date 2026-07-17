# Spotify Song Popularity

Do Spotify's audio features actually explain where a song lands on the Top 200 chart?

Spotify's API scores every track on measures like danceability, energy, speechiness, acousticness, instrumentalness, and valence. This project tests whether those measures can predict a song's chart rank using linear regression, a generalized additive model (GAM), and a regression tree.

**Result: No strong correlation.** Across the models, the audio features explained almost none of the variation in rank (adjusted R-squared of roughly 0.002 for linear regression, 0.025 for the best GAM). A more sophisticated model (e.g. machine learning) might produce stronger results.

## Data

[Top 200 Spotify Songs Dataset](https://www.kaggle.com/datasets/brunoalarcon123/top-200-spotify-songs-dataset) (Kaggle): Spotify's daily Top 200 playlists, January 2017 to May 2023, ~650,000 rows, sourced from [Spotify's audio features API](https://developer.spotify.com/documentation/web-api/reference/get-audio-features).

Download the CSV and save it as `spotify_top200.csv` in the project directory.

## Approach

**Response variable:** `Rank` (1 to 200, where lower is better).

**Predictors:** Danceability, Energy, Loudness, Speechiness, Acousticness, Instrumentalness, Valence.

**Variables dropped, and why:**
- `Date`: Very inconsistent formatting in the source data (some rows DD/MM/YYYY, others Excel serial numbers, etc.).
- `Artists`, `Nationality`, `Continent`: goal was to isolate traits of the songs themselves. A popular artist's new release will almost certainly be a hit regardless of song characteristics, and Spotify's Western skew would mess with chart results. Hundreds of thousands of distinct artist names would also make analysis unmanageable.
- `Points`: More points means the song is consistently charting, which (almost 1:1) predicts a higher rank.

**Sampling:** the full dataset was too large to work with locally, so the analysis runs on a 5,000-row random sample (4,500 train / 500 test).

## Models

**Linear regression**: full model, then backward stepwise selection (`step`), which kept Danceability, Energy, Loudness, Acousticness, and Valence. In-sample AIC/BIC marginally favored the reduced model. The Residual diagnostics passed linearity and were acceptable on normality. 10-fold cross-validation via `cv.glm`. Adjusted R-squared: ~0.002.

**GAM** (`mgcv`, thin plate regression splines, REML): fit first at `k = 12`, then refit at `k = 50` after `gam.check` flagged that basis dimension was too low. Chosen over a black-box model because partial dependence plots keep individual variable effects interpretable, while the smoothing terms allow  for local, non-linear relationships (e.g. some instrumentalness may help a track, but a fully instrumental track would not perform well). Adjusted R-squared: ~0.025. Best AIC of the three (49135 vs 49164 for linear regression).

**Regression tree** (`rpart`, pruned on minimum cross-validated error): included as an extra comparison. Produced the worst out of sample error of the models.

## Results

| Model | Adj. R² | AIC |
|---|---|---|
| Linear regression (backward selection) | 0.0024 | 49164.27 |
| GAM (k = 50, REML) | 0.0252 | 49135.16 |
| Regression tree (pruned) |  |  |

The GAM fit best on both AIC and out-of-sample error, the adjusted R-squared of 0.025 means the model still only explains about 2.5% of the variation in rank. All correlations it found were modest and mostly about extremes (what not to do). Traits such as very low energy or very low loudness appear to hurt a song's rank, while mid-range values show little to no effect.

## What the negative result suggests

Chart position is probably driven by things this dataset doesn't contain: artist popularity, playlist placement, marketing, release timing, social virality, and music details that can't easily be measured. A black-box model might find better predictions, but it would also sacrifice interpretable charts.

## Files

- `spotify_analysis.R`: full analysis

## Running it

```r
install.packages(c("readr", "mgcv", "rpart", "rpart.plot", "boot"))
```

Place `spotify_top200.csv` in the project directory and run `spotify_analysis.R`.

Note: the script sets a seed for the initial sample, but the train/test split index does not, so out-of-sample figures will vary slightly between runs.
