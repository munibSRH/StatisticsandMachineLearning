import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)
df = iris.frame.copy()
df["species"] = iris.target_names[iris.target]
df.columns = [c.replace(" (cm)", "") if "(cm)" in c else c for c in df.columns]

# 1) Descriptive statistics: sepal length by species
sepal_stats = (
    df.groupby("species")["sepal length"]
    .agg(mean="mean", median="median", std="std")
    .reset_index()
)
highest_var_species = sepal_stats.loc[sepal_stats["std"].idxmax(), "species"]

# 2) Petal length: mean, median, mode (if any), variance, std
def mode_or_none(x):
    m = pd.Series(x).mode()
    if len(m) == 0:
        return np.nan
    if len(m) == len(x):
        return np.nan
    return m.iloc[0]

petal_stats = (
    df.groupby("species")["petal length"]
    .agg(
        mean="mean",
        median="median",
        mode=mode_or_none,
        variance=lambda x: np.var(x, ddof=1),
        std="std"
    )
    .reset_index()
)
petal_stats["mean_minus_median"] = petal_stats["mean"] - petal_stats["median"]

# 3) Visualization
plt.figure()
plt.hist(df["petal width"], bins=12)
plt.title("Histogram: Petal Width (All Data)")
plt.xlabel("Petal width")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("iris_petal_width_hist.png", dpi=200)
plt.close()

plt.figure()
data_by_species = [df.loc[df["species"] == s, "sepal length"].values for s in iris.target_names]
plt.boxplot(data_by_species, labels=list(iris.target_names))
plt.title("Boxplot: Sepal Length by Species")
plt.xlabel("Species")
plt.ylabel("Sepal length")
plt.tight_layout()
plt.savefig("iris_sepal_length_boxplot.png", dpi=200)
plt.close()

# 4) Skewness of petal length per species
skewness = (
    df.groupby("species")["petal length"]
    .apply(lambda x: stats.skew(x, bias=False))
    .reset_index(name="skewness")
)
most_pos = skewness.loc[skewness["skewness"].idxmax(), "species"]
most_neg = skewness.loc[skewness["skewness"].idxmin(), "species"]

# 5) Sampling & CLT mini
rng = np.random.default_rng(42)
raw_sepal = df["sepal length"].values
sample_means = np.array([rng.choice(raw_sepal, size=20, replace=True).mean() for _ in range(100)])

plt.figure()
plt.hist(raw_sepal, bins=15)
plt.title("Raw Distribution: Sepal Length (All Data)")
plt.xlabel("Sepal length")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("iris_sepal_length_raw_hist.png", dpi=200)
plt.close()

plt.figure()
plt.hist(sample_means, bins=15)
plt.title("Sampling Distribution: Mean Sepal Length (100 samples, n=20)")
plt.xlabel("Sample mean of sepal length")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("iris_sepal_length_sample_means_hist.png", dpi=200)
plt.close()

# 6) Correlation + scatter with best-fit line
r, p_corr = stats.pearsonr(df["sepal length"], df["petal length"])

plt.figure()
x = df["sepal length"].values
y = df["petal length"].values
plt.scatter(x, y)
m, b = np.polyfit(x, y, 1)
x_line = np.linspace(x.min(), x.max(), 200)
plt.plot(x_line, m * x_line + b, linewidth=2)
plt.title("Sepal Length vs Petal Length (Scatter + Best-Fit Line)")
plt.xlabel("Sepal length")
plt.ylabel("Petal length")
plt.tight_layout()
plt.savefig("iris_sepal_vs_petal_scatter.png", dpi=200)
plt.close()

# 7) T-test: Setosa vs Versicolor petal length
setosa_petal = df.loc[df["species"] == "setosa", "petal length"].values
versicolor_petal = df.loc[df["species"] == "versicolor", "petal length"].values
t_ttest, p_ttest = stats.ttest_ind(setosa_petal, versicolor_petal, equal_var=False)

# 8) ANOVA: petal width across 3 species
pw_setosa = df.loc[df["species"] == "setosa", "petal width"].values
pw_versicolor = df.loc[df["species"] == "versicolor", "petal width"].values
pw_virginica = df.loc[df["species"] == "virginica", "petal width"].values
f_anova, p_anova = stats.f_oneway(pw_setosa, pw_versicolor, pw_virginica)

print("\n1) Sepal length stats by species:\n", sepal_stats.round(3))
print("\nHighest sepal length variability:", highest_var_species)

print("\n2) Petal length stats by species:\n", petal_stats.round(3))

print("\n4) Petal length skewness by species:\n", skewness.round(3))
print("Most positively skewed:", most_pos)
print("Most negatively skewed:", most_neg)

print(f"\n6) Pearson r (sepal length vs petal length): r={r:.4f}, p={p_corr:.3e}")
print(f"\n7) T-test (Setosa vs Versicolor petal length): t={t_ttest:.4f}, p={p_ttest:.3e}")
print(f"\n8) ANOVA (petal width across species): F={f_anova:.4f}, p={p_anova:.3e}")
