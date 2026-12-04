# BE 2100 Group Project: How Does Car Engine Size Affect Fuel Efficiency?
# Dataset: auto-mpg.csv (398 cars, model years 1970-1982)
#
# Keep auto-mpg.csv in the same folder as this file, then click Run.
# Each figure appears in PyCharm's Plots window (or a pop-up window) and is also
# saved as a picture in the "figures" folder for the report.

import os

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.formula.api as smf
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_squared_error

os.makedirs('figures', exist_ok=True)   # make the "figures" folder if it is not there yet
plt.rcParams['savefig.dpi'] = 200        # save the pictures sharp enough for the report


# ============================================================
# 1. Load and look at the data
# ============================================================
df = pd.read_csv('auto-mpg.csv')
print(df.head())
print(df.shape)
print(df.dtypes)

# horsepower has "?" for 6 cars, so pandas read the whole column as text.
# to_numeric turns the numbers into numbers and the "?" into a blank (NaN).
df['horsepower'] = pd.to_numeric(df['horsepower'], errors='coerce')
df = df.dropna()                               # remove the rows with a blank
print('Rows after removing missing horsepower:', len(df))

# New columns
df['weight_kg'] = df['weight'] * 0.4536                    # pounds -> kilograms
df['year'] = df['model year'] + 1900                       # 70 -> 1970
df['years_since_1970'] = df['year'] - 1970
df['origin_name'] = df['origin'].replace({1: 'USA', 2: 'Europe', 3: 'Japan'})


# ============================================================
# 2. Summary statistics
# ============================================================
print(df.describe())

print(df.groupby('cylinders')['mpg'].mean())
print(df.groupby('cylinders')['mpg'].std())
print(df['cylinders'].value_counts())

print(df.groupby('origin_name')['mpg'].mean())
print(df.groupby('year')['mpg'].mean())

print(df[['mpg', 'cylinders', 'displacement', 'horsepower', 'weight_kg', 'acceleration', 'year']].corr())


# ============================================================
# 3. Data visualization
# ============================================================
# Figure 1 - histogram: the shape of MPG
sns.histplot(data=df, x='mpg')
plt.axvline(df['mpg'].mean(), color='black', linestyle='--')     # dashed line at the mean
plt.title('Distribution of MPG')
plt.savefig('figures/fig01_mpg_histogram.png')
plt.show()

# Figure 2 - four plots in one figure (2 rows, 2 columns)
fig, axes = plt.subplots(2, 2, figsize=(9, 7))
sns.countplot(data=df, x='cylinders', ax=axes[0, 0])
axes[0, 0].set_title('(a) Cars by cylinder count')
sns.barplot(data=df, x='origin_name', y='mpg', ax=axes[0, 1])
axes[0, 1].set_title('(b) Mean MPG by origin (with 95% CI)')
sns.boxplot(data=df, x='cylinders', y='mpg', ax=axes[1, 0])
axes[1, 0].set_title('(c) MPG by cylinders')
sns.boxplot(data=df, x='origin_name', y='mpg', ax=axes[1, 1])
axes[1, 1].set_title('(d) MPG by origin')
plt.tight_layout()
plt.savefig('figures/fig02_mpg_boxplots.png')
plt.show()

# Figure 3 - scatter plots with a fitted line: MPG vs. each engine-size variable
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
sns.regplot(data=df, x='displacement', y='mpg', ax=axes[0], line_kws={'color': 'red'})
sns.regplot(data=df, x='horsepower', y='mpg', ax=axes[1], line_kws={'color': 'red'})
sns.regplot(data=df, x='weight_kg', y='mpg', ax=axes[2], line_kws={'color': 'red'})
plt.tight_layout()
plt.savefig('figures/fig03_mpg_vs_engine.png')
plt.show()

# Figure 4 - heatmap: all correlations at once
sns.heatmap(df[['mpg', 'cylinders', 'displacement', 'horsepower', 'weight_kg', 'acceleration', 'year']].corr(), annot=True)
plt.title('Correlation matrix')
plt.tight_layout()
plt.savefig('figures/fig04_heatmap.png')
plt.show()

# Figure 5 - MPG by model year (our professor asked us to look at year first)
plt.figure(figsize=(10, 4))
sns.boxplot(data=df, x='year', y='mpg')
plt.title('MPG by model year')
plt.savefig('figures/fig05_mpg_by_year.png')
plt.show()

# Figure 6 - average engine size and weight in each year
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.lineplot(data=df, x='year', y='displacement', marker='o', errorbar=None, ax=axes[0])
axes[0].set_title('(a) Average displacement by year')
sns.lineplot(data=df, x='year', y='weight_kg', marker='o', errorbar=None, ax=axes[1])
axes[1].set_title('(b) Average weight by year')
plt.tight_layout()
plt.savefig('figures/fig06_size_over_time.png')
plt.show()


# ============================================================
# 4. Confidence intervals (95% t interval for a mean)
# ============================================================
x = df['mpg']
print('All cars:', stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x)))

for name, g in df.groupby('cylinders'):
    x = g['mpg']
    print(name, 'cylinders:', stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x)))

for name, g in df.groupby('origin_name'):
    x = g['mpg']
    print(name, stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x)))

# Figure 7 - mean MPG with its 95% confidence interval for each group
four_six_eight = df[df['cylinders'].isin([4, 6, 8])]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.pointplot(data=four_six_eight, x='cylinders', y='mpg', linestyle='none', capsize=0.2, ax=axes[0])
axes[0].set_title('(a) Mean MPG by cylinders (95% CI)')
sns.pointplot(data=df, x='origin_name', y='mpg', linestyle='none', capsize=0.2, ax=axes[1])
axes[1].set_title('(b) Mean MPG by origin (95% CI)')
plt.tight_layout()
plt.savefig('figures/fig07_confidence_intervals.png')
plt.show()


# ============================================================
# 5. Hypothesis tests   (if the P-value < 0.05, reject H0)
# ============================================================
four = df[df['cylinders'] == 4]['mpg']
six = df[df['cylinders'] == 6]['mpg']
eight = df[df['cylinders'] == 8]['mpg']

# Test 1 - one-sample t-test.  H0: mu(8 cyl) = 18   H1: mu(8 cyl) is not 18
test1 = stats.ttest_1samp(eight, 18)
print('Test 1:', test1, test1.confidence_interval())

# Test 2 - two-sample t-test.  H0: mu(4 cyl) = mu(8 cyl)   H1: they are different
test2 = stats.ttest_ind(four, eight)
print('Test 2:', test2, test2.confidence_interval())

# Test 3 - small vs. large engines (split at the median displacement, 151)
small = df[df['displacement'] <= 151]['mpg']
large = df[df['displacement'] > 151]['mpg']
test3 = stats.ttest_ind(small, large)
print('Test 3:', test3, test3.confidence_interval())

# Test 4 - newer cars (1979-1982) vs. older cars (1970-1973)
new = df[df['year'] >= 1979]['mpg']
old = df[df['year'] <= 1973]['mpg']
test4 = stats.ttest_ind(new, old)
print('Test 4:', test4, test4.confidence_interval())


# ============================================================
# 6. ANOVA   H0: mu(4) = mu(6) = mu(8)   H1: at least one mean is different
# ============================================================
print(stats.f_oneway(four, six, eight))
print(stats.tukey_hsd(four, six, eight))      # 0 = 4 cyl, 1 = 6 cyl, 2 = 8 cyl

usa = df[df['origin_name'] == 'USA']['mpg']
europe = df[df['origin_name'] == 'Europe']['mpg']
japan = df[df['origin_name'] == 'Japan']['mpg']
print(stats.f_oneway(usa, europe, japan))


# ============================================================
# 7. Regression: Model Year first, then engine size
# ============================================================
model1 = smf.ols('mpg ~ years_since_1970', data=df).fit()
model2 = smf.ols('mpg ~ displacement', data=df).fit()
model3 = smf.ols('mpg ~ weight_kg', data=df).fit()
model4 = smf.ols('mpg ~ displacement + years_since_1970', data=df).fit()
model5 = smf.ols('mpg ~ weight_kg + years_since_1970', data=df).fit()
model6 = smf.ols('mpg ~ cylinders + displacement + horsepower + weight_kg', data=df).fit()
# final model; C(..., Treatment('USA')) compares Europe and Japan against USA
model7 = smf.ols("mpg ~ weight_kg + years_since_1970 + C(origin_name, Treatment('USA'))", data=df).fit()

print(model1.summary())
print(model2.summary())
print(model3.summary())
print(model4.summary())
print(model5.summary())
print(model6.summary())
print(model7.summary())

# Predict two example cars with the final model, with a 95% CI and 95% prediction interval
cars = pd.DataFrame({'weight_kg': [1400, 1800], 'years_since_1970': [10, 6], 'origin_name': ['Japan', 'USA']})
print(model7.get_prediction(cars).summary_frame(alpha=0.05))

# Figure 8 - MPG vs. weight, colored by era, with a fitted line for each era
df['era'] = pd.cut(df['year'], bins=[1969, 1973, 1978, 1982], labels=['1970-1973', '1974-1978', '1979-1982'])
sns.lmplot(data=df, x='weight_kg', y='mpg', hue='era', ci=None, height=4, aspect=1.5)
plt.title('MPG vs. weight by era')
plt.tight_layout()
plt.savefig('figures/fig08_weight_by_era.png')
plt.show()

# Figure 9 - checking the final model: residuals vs. fitted, and normal Q-Q plot
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.scatterplot(x=model7.fittedvalues, y=model7.resid, ax=axes[0])
axes[0].axhline(0, color='black')
axes[0].set_title('(a) Residuals vs. fitted')
stats.probplot(model7.resid, plot=axes[1])
axes[1].set_title('(b) Normal Q-Q plot of residuals')
plt.tight_layout()
plt.savefig('figures/fig09_residuals.png')
plt.show()


# ============================================================
# 8. Predictive modeling: regression vs. decision tree
# ============================================================
# get_dummies turns origin_name into 0/1 columns (origin_name_Europe, origin_name_Japan)
X = pd.get_dummies(df[['cylinders', 'displacement', 'horsepower', 'weight_kg', 'acceleration',
                       'years_since_1970', 'origin_name']], drop_first=True, dtype=float)
y = df['mpg']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# (a) engine-size columns only
engine = ['cylinders', 'displacement', 'horsepower', 'weight_kg']
reg_engine = LinearRegression().fit(X_train[engine], y_train)
tree_engine = DecisionTreeRegressor(max_depth=3, random_state=0).fit(X_train[engine], y_train)
print('Regression, engine only - test R-squared:', reg_engine.score(X_test[engine], y_test))
print('Tree, engine only - test R-squared:', tree_engine.score(X_test[engine], y_test))

# (b) all columns
reg = LinearRegression().fit(X_train, y_train)
tree = DecisionTreeRegressor(max_depth=3, random_state=0).fit(X_train, y_train)
print('Regression, all - test R-squared:', reg.score(X_test, y_test))
print('Tree, all - test R-squared:', tree.score(X_test, y_test))

# RMSE = typical size of a prediction error, in MPG
print('Regression RMSE:', mean_squared_error(y_test, reg.predict(X_test)) ** 0.5)
print('Tree RMSE:', mean_squared_error(y_test, tree.predict(X_test)) ** 0.5)

# Try different tree depths: training R-squared vs. test R-squared
for depth in [1, 2, 3, 4, 6, 10]:
    t = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X_train, y_train)
    print('depth', depth, 'train:', t.score(X_train, y_train), 'test:', t.score(X_test, y_test))

# Make a prediction for a new car: 4 cylinders, 97 in3, 75 hp, 1400 kg, 16 s, 1980, Japanese
new_car = pd.DataFrame({'cylinders': [4], 'displacement': [97], 'horsepower': [75], 'weight_kg': [1400],
                        'acceleration': [16], 'years_since_1970': [10],
                        'origin_name_Japan': [1], 'origin_name_USA': [0]})
print('Regression prediction:', reg.predict(new_car))
print('Tree prediction:', tree.predict(new_car))

# Figure 10 - predicted vs. actual MPG for the test cars
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(y_test, reg.predict(X_test))
axes[0].plot([10, 45], [10, 45], color='black', linestyle='--')    # perfect-prediction line
axes[0].set_title('Linear regression')
axes[1].scatter(y_test, tree.predict(X_test))
axes[1].plot([10, 45], [10, 45], color='black', linestyle='--')
axes[1].set_title('Decision tree (depth 3)')
plt.tight_layout()
plt.savefig('figures/fig10_predicted_vs_actual.png')
plt.show()

# Figure 11 - draw the decision tree
plt.figure(figsize=(14, 6))
plot_tree(tree, feature_names=X.columns, filled=True)
plt.savefig('figures/fig11_decision_tree.png')
plt.show()
