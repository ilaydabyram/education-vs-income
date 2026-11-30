# Does more education mean higher income?

An exploratory analysis combining **average years of schooling** (Our World in Data) with **GDP per capita** (Gapminder) for about 110 countries between 1952 and 2007.

**Short answer:** yes. Countries with more schooling are much richer: in 2007, each extra year of average schooling goes with about **46% higher income per person** (r = 0.85 on a log scale). The link also shows up *over time* and *within countries*, but it is weaker there, and it is not proof that education *causes* income.

## Data

| File | Source | Content |
|---|---|---|
| `schooling.csv` | [Our World in Data, mean years of schooling](https://ourworldindata.org/grapher/mean-years-of-schooling-long-run) | Average years of schooling, every 5 years, 1870-2020 |
| `gapminder.csv` | Gapminder | GDP per capita, life expectancy, continent, 1950-2007 |

Cleaning steps:
- Removed regional aggregates from the schooling file (Africa, Asia, Europe, World, ...).
- Renamed 9 countries so names match (e.g. `Czechia` -> `Czech Republic`, `South Korea` -> `Korea, Rep.`).
- Schooling is recorded in 1950, 1955, ...; Gapminder uses 1952, 1957, .... I **linearly interpolated** schooling to Gapminder's years (it changes slowly, so the error is small).
- Kept the 12 years 1952, 1957, ..., 2007. Result: 1,309 country-years, 111 countries (110 in 2007).

## Method

1. 2007 snapshot: correlation and simple regression of `log(GDP per capita)` on years of schooling.
2. Same regression for every year, 1952-2007.
3. Within countries: do countries that *gained* more schooling also *grew* more (1952 -> 2007)?
4. Does schooling in 1972 predict income growth 1972-2007, after accounting for starting income? (Multiple regression written with numpy.)
5. Outliers: which countries are far above or below the trend?

## Results

### 1. Richer countries have more schooling
![](figures/01_schooling_vs_income_2007.png)

| 2007, n = 110 countries | |
|---|---|
| Pearson r (log GDP) | **0.85** |
| Spearman rho | 0.86 |
| Regression | ln(GDP) = 5.66 + 0.38 x years, R² = 0.72 |
| Per extra year of schooling | **about +46% income** |

Average schooling ranged from 1.6 to 13.1 years (median 8.5).

### 2. The link got stronger over time
![](figures/02_over_time.png)

The correlation rose from r = 0.71 (1952) to r = 0.85 (2007), while average schooling grew from 3.1 to 8.3 years. The income gap per extra year of schooling also widened, from about +35% to about +46%.

### 3. Countries that added more schooling also grew richer
![](figures/03_change_1952_2007.png)

Among 103 countries, the median country gained **5.2 years** of schooling and its income grew **3.2x**. Countries that gained more schooling grew more (r = 0.48): roughly **+25% income per extra year gained**. This is weaker than the cross-country gap above (+46%), which means part of the cross-country link comes from *other* differences between rich and poor countries, not from schooling alone.

### 4. Early schooling and later growth
![](figures/04_early_schooling_vs_growth.png)

For 109 countries, I asked whether schooling in 1972 predicts income growth from 1972 to 2007.

| Model | Variable | Coefficient | t-value |
|---|---|---|---|
| A: growth ~ schooling | schooling 1972 | 0.075 | 3.9 |
| B: + starting income | schooling 1972 | **0.156** | 6.0 |
| | log income 1972 | -0.271 | -4.3 |

Model B has R² = 0.26. Two things stand out:
- Countries that started **poorer grew faster** (negative coefficient on starting income), the usual "catch-up" pattern.
- **After accounting for that**, more early schooling still goes with faster growth: roughly **+17% extra income growth per year of schooling** in 1972 (e^0.156 - 1). Without the control, the effect looks much smaller because poor, low-schooling countries also had more room to catch up.

Most of the variation in growth is still unexplained (R² = 0.26).

### 5. Outliers
![](figures/05_outliers_2007.png)

"Income vs trend" = actual income divided by what the schooling-based trend predicts (2.0 = twice as rich as predicted).

| Richer than schooling predicts | Income vs trend | Poorer than schooling predicts | Income vs trend |
|---|---|---|---|
| Kuwait | 15.7x | Zimbabwe | 0.1x |
| Guatemala | 3.1x | Sri Lanka | 0.2x |
| Portugal | 3.1x | Congo, Dem. Rep. | 0.2x |
| Austria | 2.9x | Ghana | 0.3x |

Kuwait is a clear case of income driven by something other than schooling (oil). Turkey went from 1.3 years of schooling (1952) to 7.1 years (2007) and in 2007 was about 2x richer than the trend predicts.

## Conclusions

- Education and income are strongly related, whether we compare countries, look across decades, or follow countries over time.
- The relationship is clearest in **log income**: each extra year of schooling goes with a *percentage* increase in income, not a fixed dollar amount.
- Schooling in 1972 predicted income growth over the next 35 years even after controlling for starting income, which fits the idea that education helps growth, but does not prove it.
- Big exceptions exist (resource-rich countries, countries in economic collapse), so schooling is one factor among many.

## Limitations

- **Correlation is not causation.** Richer countries can afford more schooling, and both can be driven by institutions, health or policy. Model B controls for starting income only.
- **Sample bias:** only 110 of the 183 countries in Gapminder's 2007 data have schooling data. The missing ones are poorer on average (median GDP per capita about $5,100 vs $7,400) and include many Asian, African, former-Soviet and Pacific countries. Results describe the countries in the sample.
- **Years of schooling is not quality of education.** A year of school in one country can teach much more than in another.
- Schooling values were interpolated to match Gapminder's years.
- Gapminder income data ends in 2007 (schooling data goes to 2020), so recent years are not used.
- Countries are weighted equally regardless of population.

## Reproduce

```bash
pip install pandas numpy matplotlib scipy
python analysis.py
```

Regenerates all figures in `figures/` and the numbers in `results.txt`.

## Files

```
analysis.py     full analysis, commented step by step
schooling.csv   Our World in Data schooling data
gapminder.csv   Gapminder income data
results.txt     all printed numbers
figures/        five charts used above
```
