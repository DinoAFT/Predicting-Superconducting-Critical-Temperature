import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
from mlxtend.feature_selection import SequentialFeatureSelector as SFS

critTemp = pd.read_csv('train.csv')

# Isolate target and features respectively
Y = critTemp.loc[:, 'critical_temp']
X = critTemp.loc[:, critTemp.columns != 'critical_temp']

# Split features and target into test and training data
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.3,
    random_state=42
)

# Using cross-validation to determine optimal number of features

# Using linear regression as our model
estimator = LinearRegression()

# Cross-validation parameters and dictionary
max_features = X_train.shape[1]
score_history = {}
kf = KFold(n_splits=5, shuffle=True, random_state=42)

for k in range(1, max_features + 1):
    
    # Use forward stepwise selection for feature selection
    sfs = SFS(
        estimator,
        k_features=k,
        forward=True,
        floating=True,
        scoring='neg_mean_squared_error',
        cv=kf,
        n_jobs=-1
    )
    
    sfs.fit(X_train, Y_train)
    score_history[k] = sfs.k_score_
    
    print(f"k={k} features selected. Mean CV Score: {sfs.k_score_:.4f}")

# Determine max score
best_k = max(score_history, key=score_history.get)
best_score = score_history[best_k]

print("\n" + "="*40)
print(f"Optimal k (highest score): {best_k} features")
print(f"Highest Mean CV Score: {best_score:.4f}")
print("="*40)

# Plot the scores
plt.figure(figsize=(10, 6))
plt.plot(list(score_history.keys()), list(score_history.values()), marker='o')
plt.axvline(x=best_k, color='red', linestyle='--', label=f'Optimal k = {best_k}')
plt.title('SFS Performance vs. Number of Features (CV=5)')
plt.xlabel('Number of Features (k)')
plt.ylabel('Mean CV Score (Negative Mean Squared Error)')
plt.grid(True)
plt.legend()
plt.show()

# Get features based on optimal model (k=74 but k= 40 chosen for easier computation)
final_sfs = SFS(estimator, k_features=40, forward=True, floating=True, 
                scoring='neg_mean_squared_error', cv=kf).fit(X_train, Y_train)
final_features = X_train.columns[list(final_sfs.k_feature_idx_)].tolist()

# Reduce training and testing sets to use only desired features (use these from now on)
Xtr_final = X_train.loc[:,final_features]
Xte_final = X_test.loc[:,final_features]

# Using this model, fit multiple linear regression and get summary

Xtr_const = sm.add_constant(Xtr_final) # matrix with constant column

model_sm = sm.OLS(Y_train, Xtr_const)
results = model_sm.fit()
print(results.summary())

# Prepare table to export to .dat file
summary_table = results.summary2().tables[1]
summary_table.columns = ['Coefficient', 'Std Error', 't value', 'P value', 'CI L', 'CI U']
summary_df = summary_table.loc[:,['Coefficient', 'Std Error', 't value', 'P value']]
summary_df_sorted = summary_df.sort_values(by='P value', ascending=True) # Sort by most significant


output_file_tab = 'ols_coefficient_summary.dat'

summary_df_sorted.to_csv(
    output_file_tab,
    sep='\t',
    header=True,
    float_format='%.6f'
)

print(f"Coefficient summary exported to {output_file_tab}")

# Get residual plot (residuals vs fitted values)
fitted_values = results.fittedvalues
residuals = results.resid

plt.figure(figsize=(10, 6))
plt.scatter(fitted_values, residuals, alpha=0.5) # Use a scatter plot
plt.title('Residual Plot')
plt.xlabel('Fitted Values (Critical Temperature)')
plt.ylabel('Residuals ($e_i$)')
plt.axhline(y=0, color='r', linestyle='--') # Add a horizontal line at y=0
plt.grid(True, which='both', linestyle=':', alpha=0.7)
plt.show()

# From residual plot, there is heteroscedasticity, address with WLS

abs_residuals = np.abs(residuals)
aux_reg = sm.OLS(abs_residuals, Xtr_const).fit()

estimated_var = aux_reg.fittedvalues**2 # Esimate var using estimated standard deviation function
w = 1 / estimated_var

model_wls = sm.WLS(Y_train, Xtr_const, weights=w)
wls_results = model_wls.fit()

# Get residual plot for WLS regression

plt.figure(figsize=(10, 6))
plt.scatter(wls_results.fittedvalues, wls_results.resid, alpha=0.5) # Use a scatter plot
plt.title('Residual Plot')
plt.xlabel('Fitted Values (Critical Temperature)')
plt.ylabel('Residuals ($e_i$)')
plt.axhline(y=0, color='r', linestyle='--') # Add a horizontal line at y=0
plt.grid(True, which='both', linestyle=':', alpha=0.7)
plt.show()

# Iterate to revise weights

abs_residuals = np.abs(wls_results.resid)
aux_reg = sm.OLS(abs_residuals, Xtr_const).fit()

estimated_var = aux_reg.fittedvalues**2 # Esimate var using estimated standard deviation function
w = 1 / estimated_var

model_wls = sm.WLS(Y_train, Xtr_const, weights=w)
wls_results = model_wls.fit()

# Get residual plot for 1st iteration WLS regression

plt.figure(figsize=(10, 6))
plt.scatter(wls_results.fittedvalues, wls_results.resid, alpha=0.5) # Use a scatter plot
plt.title('Residual Plot')
plt.xlabel('Fitted Values (Critical Temperature)')
plt.ylabel('Residuals ($e_i$)')
plt.axhline(y=0, color='r', linestyle='--') # Add a horizontal line at y=0
plt.grid(True, which='both', linestyle=':', alpha=0.7)
plt.show()

# Second Iteration

abs_residuals = np.abs(wls_results.resid)
aux_reg = sm.OLS(abs_residuals, Xtr_const).fit()

estimated_var = aux_reg.fittedvalues**2 # Esimate var using estimated standard deviation function
w = 1 / estimated_var

model_wls = sm.WLS(Y_train, Xtr_const, weights=w)
wls_results = model_wls.fit()

# Get residual plot for last WLS regression

plt.figure(figsize=(10, 6))
plt.scatter(wls_results.fittedvalues, wls_results.resid, alpha=0.5) # Use a scatter plot
plt.title('Residual Plot')
plt.xlabel('Fitted Values (Critical Temperature)')
plt.ylabel('Residuals ($e_i$)')
plt.axhline(y=0, color='r', linestyle='--') # Add a horizontal line at y=0
plt.grid(True, which='both', linestyle=':', alpha=0.7)
plt.show()

# Compare coefficients from WLS with those of OLS

ols_coeff = results.params
wls_coeff = wls_results.params

comparison_df = pd.DataFrame({
    'OLS Coef': ols_coeff,
    'WLS Coef': wls_coeff
})

# Calculate absolute difference between coefficients
comparison_df['Absolute Difference'] = (comparison_df['WLS Coef'] - comparison_df['OLS Coef']).abs()

# Calculate percent difference
comparison_df['Percent Difference'] = np.where(
    np.isclose(comparison_df['OLS Coef'], 0),
    np.nan,
    (comparison_df['Absolute Difference'] / comparison_df['OLS Coef'].abs()) * 100
)

# Sort percent difference from largest to smallest
comparison_df_sorted = comparison_df.sort_values(
    by='Percent Difference',
    ascending=False
)

# Export as .dat file for use in latex
output_file_tab = 'coefficient_comparison_tab.dat'
comparison_df_sorted.to_csv(
    output_file_tab,
    sep='\t',
    index=True,
    header=True,
    float_format='%.6f'
)

print(f"DataFrame exported to {output_file_tab}")


# After two iterations, coefficients still differ substantially from original so drop WLS
# and acknowledge weakness of multiple linear regression as mentioned on paper

# Get VIF values and store in dataframe
vif_data = []

for i in range(Xtr_const.shape[1]):
    vif_value = variance_inflation_factor(Xtr_const.values, i)
    
    feature_name = Xtr_const.columns[i]
    
    vif_data.append([feature_name, vif_value])
    
vif_df = pd.DataFrame(vif_data, columns=['Feature', 'VIF Value'])
vif_df_sorted = vif_df.sort_values(by='VIF Value', ascending=False) # Sort by largest

output_file_tab = 'feature_vif_summary.dat'

vif_df_sorted.to_csv(
    output_file_tab,
    sep='\t',
    index=False,
    header=True,
    float_format='%.6f'
)

print(f"VIF summary exported to {output_file_tab}")

# Get model results summary from validation set

Xte_const = sm.add_constant(Xte_final) # matrix with constant column

model_sm_test = sm.OLS(Y_test, Xte_const)
results_test = model_sm_test.fit()
print(results_test.summary())

# Compare coefficients from Validation with those of Training Model
tr_coeff = results.params
te_coeff = results_test.params

comparison_df2 = pd.DataFrame({
    'Train Coef': tr_coeff,
    'Test Coef': te_coeff
})

# Calculate absolute difference between coefficients
comparison_df2['Absolute Difference'] = (comparison_df2['Test Coef'] - comparison_df2['Train Coef']).abs()

# Calculate percent difference
comparison_df2['Percent Difference'] = np.where(
    np.isclose(comparison_df2['Train Coef'], 0),
    np.nan,
    (comparison_df2['Absolute Difference'] / comparison_df2['Train Coef'].abs()) * 100
)

# Sort percent difference from largest to smallest
comparison_df2_sorted = comparison_df2.sort_values(
    by='Percent Difference',
    ascending=False
)

# Export as .dat file for use in latex
output_file_tab = 'coefficient_comparison_tab_2.dat'
comparison_df2_sorted.to_csv(
    output_file_tab,
    sep='\t',
    index=True,
    header=True,
    float_format='%.6f'
)

print(f"DataFrame exported to {output_file_tab}")
