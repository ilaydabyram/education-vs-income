"""
Does more education mean higher income?
---------------------------------------
Data:
  schooling.csv  - Our World in Data: average years of schooling (every 5 years)
  gapminder.csv  - Gapminder: GDP per capita, life expectancy, continent (1952-2007)

Run:  python analysis.py
Outputs: figures/*.png and results.txt
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 10,
})
COLORS = {"Africa": "#D55E00", "Americas": "#0072B2", "Asia": "#009E73",
          "Europe": "#CC79A7", "Oceania": "#E69F00", "FSU": "#56B4E9"}
INK = "#222222"
out = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)


def ols(X, y, names):
    """Tiny OLS with standard errors (numpy only). X has no constant column."""
    X1 = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ beta
    dof = len(y) - X1.shape[1]
    sigma2 = resid @ resid / dof
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X1.T @ X1)))
    r2 = 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))
    return pd.DataFrame({"coef": beta, "se": se, "t": beta / se},
                        index=["const"] + names), r2


# ---------------------------------------------------------------- 1. load & clean
sch = pd.read_csv("schooling.csv").rename(columns={"Entity": "country", "Year": "year",
                                                   "Average years of schooling": "school"})
gap = pd.read_csv("gapminder.csv")
log("Schooling file:", sch.shape, "| countries/regions:", sch.country.nunique(),
    "| years:", sch.year.min(), "-", sch.year.max())
log("Gapminder file:", gap.shape)

# 1a. drop regional aggregates (they are not countries)
AGG = ["Africa", "Asia", "Europe", "North America", "South America", "Oceania", "World"]
sch = sch[~sch.country.isin(AGG)].copy()

# 1b. make country names match Gapminder's spelling
RENAME = {"Congo": "Congo, Rep.", "Democratic Republic of Congo": "Congo, Dem. Rep.",
          "Czechia": "Czech Republic", "Eswatini": "Swaziland",
          "Hong Kong": "Hong Kong, China", "Macao": "Macao, China",
          "Slovakia": "Slovak Republic", "South Korea": "Korea, Rep.",
          "Yemen": "Yemen, Rep."}
sch["country"] = sch.country.replace(RENAME)

# 1c. schooling is every 5 years (1950, 1955, ...), Gapminder is 1952, 1957, ...
#     -> interpolate schooling linearly to Gapminder's years (it changes slowly).
YEARS = list(range(1952, 2008, 5))
rows = []
for c, g in sch.groupby("country"):
    g = g.sort_values("year")
    for y in YEARS:
        if g.year.min() <= y <= g.year.max():
            rows.append((c, y, np.interp(y, g.year, g.school)))
sch5 = pd.DataFrame(rows, columns=["country", "year", "school"])

cont = gap.groupby("country").continent.first()
inc = gap[gap.year.isin(YEARS)][["country", "year", "lifeExp", "gdpPercap"]]
df = inc.merge(sch5, on=["country", "year"], how="inner")
df["continent"] = df.country.map(cont)
df["ln_gdp"] = np.log(df.gdpPercap)
log("\nMerged (country-years, 1952-2007):", df.shape, "| countries:", df.country.nunique())
log("Countries in Gapminder without schooling data:",
    gap.country.nunique() - df.country.nunique())

# ---------------------------------------------------------------- 2. 2007 snapshot
d07 = df[df.year == 2007].copy()
log("\n== 2007 snapshot (n = %d countries) ==" % len(d07))
r_raw, _ = stats.pearsonr(d07.school, d07.gdpPercap)
r_log, p_log = stats.pearsonr(d07.school, d07.ln_gdp)
rho, _ = stats.spearmanr(d07.school, d07.gdpPercap)
lr = stats.linregress(d07.school, d07.ln_gdp)
pct = (np.exp(lr.slope) - 1) * 100
log(f"Pearson r  (school vs GDP, raw) : {r_raw:.2f}")
log(f"Pearson r  (school vs log GDP)  : {r_log:.2f}  (p = {p_log:.1e})")
log(f"Spearman rho                    : {rho:.2f}")
log(f"ln(GDP) = {lr.intercept:.2f} + {lr.slope:.2f} * years_of_schooling   R2 = {lr.rvalue**2:.2f}")
log(f"=> each extra year of average schooling goes with ~{pct:.0f}% higher income per person")
log(f"Average schooling in 2007: min {d07.school.min():.1f}, median {d07.school.median():.1f}, "
    f"max {d07.school.max():.1f}")

# Figure 1
fig, ax = plt.subplots(figsize=(7.5, 5))
for c, g in d07.groupby("continent"):
    ax.scatter(g.school, g.gdpPercap, s=34, color=COLORS[c], edgecolor="white", lw=.5,
               alpha=.9, label=c)
xs = np.linspace(d07.school.min(), d07.school.max(), 50)
ax.plot(xs, np.exp(lr.intercept + lr.slope * xs), color=INK, lw=2)
ax.set_yscale("log")
ax.set_xlabel("Average years of schooling (2007)")
ax.set_ylabel("GDP per capita (US$, log scale)")
ax.set_title("More schooling, higher income (2007)", loc="left")
ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower right")
fig.savefig("figures/01_schooling_vs_income_2007.png")
plt.close(fig)

# ---------------------------------------------------------------- 3. over time
log("\n== Over time (school vs log GDP, each year) ==")
rows = []
for y, g in df.groupby("year"):
    s = stats.linregress(g.school, g.ln_gdp)
    rows.append(dict(year=y, n=len(g), r=s.rvalue, pct_per_year=(np.exp(s.slope) - 1) * 100,
                     mean_school=g.school.mean()))
t = pd.DataFrame(rows)
log(t.round(2).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(t.year, t.r, marker="o", color="#0072B2", lw=2)
ax[0].set_ylim(0.5, 1)
ax[0].set_title("Correlation stays strong", loc="left")
ax[0].set_ylabel("r (schooling vs log income)")
ax[1].plot(t.year, t.mean_school, marker="o", color="#009E73", lw=2)
ax[1].set_title("Average schooling kept rising", loc="left")
ax[1].set_ylabel("Mean years of schooling (all countries)")
for a in ax:
    a.set_xlabel("Year")
fig.savefig("figures/02_over_time.png")
plt.close(fig)

# ---------------------------------------------------------------- 4. within countries
w = df.pivot(index="country", columns="year", values=["school", "ln_gdp"])
chg = pd.DataFrame({
    "continent": cont,
    "d_school": w[("school", 2007)] - w[("school", 1952)],
    "d_lngdp": w[("ln_gdp", 2007)] - w[("ln_gdp", 1952)],
}).dropna()
r_c, p_c = stats.pearsonr(chg.d_school, chg.d_lngdp)
s_c = stats.linregress(chg.d_school, chg.d_lngdp)
log(f"\n== Change 1952 -> 2007 (n = {len(chg)} countries) ==")
log(f"Median gain in schooling: {chg.d_school.median():.1f} years")
log(f"Median income growth: x{np.exp(chg.d_lngdp.median()):.1f}")
log(f"Correlation (more schooling gained vs more income growth): r = {r_c:.2f} (p = {p_c:.1e})")
log(f"Slope: +{(np.exp(s_c.slope) - 1) * 100:.0f}% income per extra year of schooling gained")

fig, ax = plt.subplots(figsize=(7, 4.6))
for c, g in chg.groupby("continent"):
    ax.scatter(g.d_school, np.exp(g.d_lngdp), s=34, color=COLORS[c], edgecolor="white",
               lw=.5, alpha=.9, label=c)
xs = np.linspace(chg.d_school.min(), chg.d_school.max(), 20)
ax.plot(xs, np.exp(s_c.intercept + s_c.slope * xs), color=INK, lw=2)
ax.set_yscale("log")
ax.set_xlabel("Years of schooling gained, 1952-2007")
ax.set_ylabel("Income growth, 1952-2007 (x times, log scale)")
ax.set_title("Countries that added more schooling also grew richer", loc="left")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
fig.savefig("figures/03_change_1952_2007.png")
plt.close(fig)

# ---------------------------------------------------------------- 5. does early schooling predict later growth?
# Take 1972: schooling and income. Then look at income growth 1972 -> 2007.
# Poor countries tend to grow faster ("catch-up"), so we control for starting income.
a = df[df.year == 1972].set_index("country")
b = df[df.year == 2007].set_index("country")
fut = pd.DataFrame({
    "school72": a.school, "ln_gdp72": a.ln_gdp, "continent": a.continent,
    "growth": b.ln_gdp - a.ln_gdp,
}).dropna()
r_f, _ = stats.pearsonr(fut.school72, fut.growth)
log(f"\n== Does schooling in 1972 predict income growth 1972-2007? (n = {len(fut)}) ==")
log(f"Simple correlation (schooling 1972 vs growth): r = {r_f:.2f}")
m1, r2a = ols(fut[["school72"]].values, fut.growth.values, ["school72"])
m2, r2b = ols(fut[["school72", "ln_gdp72"]].values, fut.growth.values, ["school72", "ln_gdp72"])
log("Model A: growth ~ schooling1972   (R2 = %.2f)\n%s" % (r2a, m1.round(3).to_string()))
log("Model B: growth ~ schooling1972 + log income 1972   (R2 = %.2f)\n%s" % (r2b, m2.round(3).to_string()))
log("(|t| above ~2 means the coefficient is clearly different from zero)")

fig, ax = plt.subplots(figsize=(7, 4.6))
for c, g in fut.groupby("continent"):
    ax.scatter(g.school72, np.exp(g.growth), s=34, color=COLORS[c], edgecolor="white",
               lw=.5, alpha=.9, label=c)
sf = stats.linregress(fut.school72, fut.growth)
xs = np.linspace(fut.school72.min(), fut.school72.max(), 20)
ax.plot(xs, np.exp(sf.intercept + sf.slope * xs), color=INK, lw=2)
ax.set_yscale("log")
ax.set_xlabel("Average years of schooling in 1972")
ax.set_ylabel("Income growth 1972-2007 (x times, log scale)")
ax.set_title("Did early schooling lead to faster growth?", loc="left")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower right")
fig.savefig("figures/04_early_schooling_vs_growth.png")
plt.close(fig)

# ---------------------------------------------------------------- 6. outliers
d07["pred"] = lr.intercept + lr.slope * d07.school
d07["resid"] = d07.ln_gdp - d07.pred
d07["income_vs_trend"] = np.exp(d07.resid)       # 2.0 = twice the income the trend predicts
log("\n== Richer than schooling predicts (2007) ==")
log(d07.nlargest(6, "resid")[["country", "school", "gdpPercap", "income_vs_trend"]]
    .round(1).to_string(index=False))
log("\n== Poorer than schooling predicts (2007) ==")
log(d07.nsmallest(6, "resid")[["country", "school", "gdpPercap", "income_vs_trend"]]
    .round(1).to_string(index=False))

tr = d07[d07.country == "Turkey"]
if len(tr):
    t07 = tr.iloc[0]
    t52 = df[(df.country == "Turkey") & (df.year == 1952)]
    log(f"\nTurkey 2007: {t07.school:.1f} years of schooling, GDP per capita ${t07.gdpPercap:,.0f}, "
        f"income vs trend x{t07.income_vs_trend:.2f}")
    if len(t52):
        log(f"Turkey 1952: {t52.iloc[0].school:.1f} years of schooling, "
            f"GDP per capita ${t52.iloc[0].gdpPercap:,.0f}")

fig, ax = plt.subplots(figsize=(7.5, 4.8))
for c, g in d07.groupby("continent"):
    ax.scatter(g.school, g.gdpPercap, s=26, color=COLORS[c], edgecolor="white", lw=.5, alpha=.85)
xs = np.linspace(d07.school.min(), d07.school.max(), 50)
ax.plot(xs, np.exp(lr.intercept + lr.slope * xs), color=INK, lw=1.8)
ax.set_yscale("log")
lab = list(d07.nlargest(3, "resid").country) + list(d07.nsmallest(3, "resid").country) + ["Turkey"]
for name in lab:
    r = d07[d07.country == name]
    if len(r):
        r = r.iloc[0]
        ax.annotate(name, (r.school, r.gdpPercap), xytext=(5, 4), textcoords="offset points",
                    fontsize=8, color=INK)
ax.set_xlabel("Average years of schooling (2007)")
ax.set_ylabel("GDP per capita (US$, log scale)")
ax.set_title("Countries far from the trend line", loc="left")
fig.savefig("figures/05_outliers_2007.png")
plt.close(fig)

with open("results.txt", "w") as f:
    f.write("\n".join(out) + "\n")
print("\nDone.")
