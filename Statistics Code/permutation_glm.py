#!/usr/bin/env python3
"""
Phase 7 Robust Statistical Analysis Script
Implements:
- Permutation-based p-values, standard errors and confidence intervals
- Incremental saving by base variable (CSV)
- Hedge's g effect sizes (adjusted & unadjusted) with 95% CIs
- Unadjusted medians, Q1, and Q3 displayed with adjusted means

GLM adjusting for seizures + GA_EEG (all variables)
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import re
import warnings
import time
import os
from statsmodels.formula.api import rlm
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm
warnings.filterwarnings('ignore')

def var_dict():
    """Dictionary mapping variable names to readable labels"""
    my_general_dict = {
        "absolute_spectral_power_a_d_ratio": "α-δ ratio",
        "absolute_spectral_power_t_d_ratio":"θ-δ ratio",
        "absolute_spectral_power_alpha": "absolute α power",
        "absolute_spectral_power_beta":"absolute β power",
        "absolute_spectral_power_delta":"absolute δ power",
        "absolute_spectral_power_theta":"absolute θ power",
        "relative_spectral_power_alpha": "relative α power",
        "relative_spectral_power_beta":"relative β power",
        "relative_spectral_power_delta":"relative δ power",
        "relative_spectral_power_theta":"relative θ power",
        "edge_frequency":"edge frequency (at 95%)",
        "higuchi_fractal_dimension_alpha":"α band Higuchi fractal dimension",
        "higuchi_fractal_dimension_beta":"β band Higuchi fractal dimension",
        "higuchi_fractal_dimension_theta":"θ band Higuchi fractal dimension",
        "higuchi_fractal_dimension_delta":"δ band Higuchi fractal dimension",
        "higuchi_fractal_dimension_raw":"full-spectrum Higuchi fractal dimension",
        "multiscale_entropy_auc":"area under the curve for multiscale entropy",
        "multiscale_entropy_max_value":"multiscale entropy max value",
        "multiscale_entropy_slope_coarse_values":"multiscale entropy slope for coarse values",
        "multiscale_entropy_slope_fine_values":"multiscale entropy slope for fine values",
        "shannon_entropy_alpha":"α band Shannon entropy",
        "shannon_entropy_beta":"β band Shannon entropy",
        "shannon_entropy_delta":"δ band Shannon entropy",
        "shannon_entropy_theta":"θ band Shannon entropy",
        "spectral_difference_alpha":"α band spectral difference",
        "spectral_difference_beta":"β band spectral difference",
        "spectral_difference_delta":"δ band spectral difference",
        "spectral_difference_theta":"θ band spectral difference",
        "raw_rEEG":"full-spectrum rEEG signal",
        "raw_rEEG_prop__0_10":"full-spectrum rEEG proportion between 0 and 10 μV",
        "raw_rEEG_prop__10_25":"full-spectrum rEEG proportion between 10 and 25 μV",
        "raw_rEEG_prop__25_50":"full-spectrum rEEG proportion between 25 and 50 μV",
        "raw_rEEG_prop__50_100":"full-spectrum rEEG proportion between 50 and 100 μV",
        "raw_rEEG_prop__over_100":"full-spectrum rEEG proportion over 100 μV"
    }
    my_alpha_dict = {
        "alpha_band_rEEG":"α band rEEG",
        "alpha_rEEG_prop__0_10":"α band rEEG proportion between 0 and 10 μV",
        "alpha_rEEG_prop__10_25":"α band rEEG proportion between 10 and 25 μV",
        "alpha_rEEG_prop__25_50":"α band rEEG proportion between 25 and 50 μV",
        "alpha_rEEG_prop__50_100":"α band rEEG proportion between 50 and 100 μV",
        "alpha_rEEG_prop__over_100":"α band rEEG proportion over 100 μV",
        "alpha_power_mean_power_alpha":"mean α band power",
        "alpha_power_stdev_alpha":"standard deviation of α band power",
        "alpha_envelope_alpha_env_mean": "α band envelope mean value",
        "alpha_envelope_alpha_env_STDEV":"α band envelope standard deviation",
        "alpha_kurtosis":"α band kurtosis",
        "alpha_skew":"α skew"
    }
    my_beta_dict = {
        "beta_band_rEEG":"β band rEEG",
        "beta_rEEG_prop__0_10":"β band rEEG proportion between 0 and 10 μV",
        "beta_rEEG_prop__10_25":"β band rEEG proportion between 10 and 25 μV",
        "beta_rEEG_prop__25_50":"β band rEEG proportion between 25 and 50 μV",
        "beta_rEEG_prop__50_100":"β band rEEG proportion between 50 and 100 μV",
        "beta_rEEG_prop__over_100":"β band rEEG proportion over 100 μV",
        "beta_power_mean_power_beta":"mean β band power",
        "beta_power_stdev_beta":"standard deviation of β band power",
        "beta_envelope_beta_env_mean": "β band envelope mean value",
        "beta_envelope_beta_env_STDEV":"β band envelope standard deviation",
        "beta_kurtosis":"β band kurtosis",
        "beta_skew":"β skew"
    }
    my_theta_dict = {
        "theta_band_rEEG":"θ band rEEG",
        "theta_rEEG_prop__0_10":"θ band rEEG proportion between 0 and 10 μV",
        "theta_rEEG_prop__10_25":"θ band rEEG proportion between 10 and 25 μV",
        "theta_rEEG_prop__25_50":"θ band rEEG proportion between 25 and 50 μV",
        "theta_rEEG_prop__50_100":"θ band rEEG proportion between 50 and 100 μV",
        "theta_rEEG_prop__over_100":"θ band rEEG proportion over 100 μV",
        "theta_power_mean_power_theta":"mean θ band power",
        "theta_power_stdev_theta":"standard deviation of θ band power",
        "theta_envelope_theta_env_mean": "θ band envelope mean value",
        "theta_envelope_theta_env_STDEV":"θ band envelope standard deviation",
        "theta_kurtosis":"θ band kurtosis",
        "theta_skew":"θ skew"
    }
    my_delta_dict = {
        "delta_band_rEEG":"δ band rEEG",
        "delta_rEEG_prop__0_10":"δ band rEEG proportion between 0 and 10 μV",
        "delta_rEEG_prop__10_25":"δ band rEEG proportion between 10 and 25 μV",
        "delta_rEEG_prop__25_50":"δ band rEEG proportion between 25 and 50 μV",
        "delta_rEEG_prop__50_100":"δ band rEEG proportion between 50 and 100 μV",
        "delta_rEEG_prop__over_100":"δ band rEEG proportion over 100 μV",
        "delta_power_mean_power_delta":"mean δ band power",
        "delta_power_stdev_delta":"standard deviation of δ band power",
        "delta_envelope_delta_env_mean": "δ band envelope mean value",
        "delta_envelope_delta_env_STDEV":"δ band envelope standard deviation",
        "delta_kurtosis":"δ band kurtosis",
        "delta_skew":"δ skew"
    }
    merged_dict = {**my_general_dict, **my_delta_dict, **my_theta_dict, **my_alpha_dict, **my_beta_dict}
    return merged_dict

def parse_variable_name(col_name):
    """Parse column name into readable format"""
    var_map = var_dict()
    stat_map = {
        "mean":"mean",
        "median":"median",
        "sem":"standard error of the mean (SEM)",
        "stdev": "STDEV",
        "iqr": "IQR",
        "perc_5":"5th percentile value",
        "perc_95":"95th percentile value",
        "lin_reg_slope":"linear regression slope",
        "lin_reg_yint":"linear regression y-intercept",
        "lin_reg_rmse":"RMSE for linear regression",
        "theil_sen_slope":"Theil-Sen slope",
        "theil_sen_yint":"Theil-Sen y-intercept",
        "theil_sen_rmse":"RMSE for Theil-Sen line of best fit",
        "mann_kendall_tau":"Mann-Kendall τ value",
        "mann_kendall_p":"Mann-Kendall p-value",
        "timeseries_num_points":"Number of data points",
        "timeseries_duration_mins":"Last minute - first minute"
    }
    
    # Find which suffix matches
    for suffix in ['_median', '_iqr', '_theil_sen_slope', '_theil_sen_rmse', '_mann_kendall_tau']:
        if col_name.endswith(suffix):
            base_name = col_name[:-len(suffix)]
            stat_name = suffix[1:]  # Remove leading underscore
            
            readable_base = var_map.get(base_name, base_name)
            readable_stat = stat_map.get(stat_name, stat_name)
            
            return f"{readable_base}, {readable_stat}"
    
    return col_name

def get_base_variable(raw_variable):
    """Extract base variable name from raw variable by removing stat suffix"""
    suffixes = ['_median', '_IQR', '_theil_sen_slope', '_theil_sen_rmse', '_mann_kendall_tau']
    for suffix in suffixes:
        if raw_variable.endswith(suffix):
            return raw_variable[:-len(suffix)]
    return raw_variable

def get_base_variable_display_name(base_var):
    """Get the display name for a base variable"""
    var_map = var_dict()
    return var_map.get(base_var, base_var)

class ProgressTracker:
    """Track and display progress of bootstrap testing"""
    
    def __init__(self, total, update_interval=100):
        self.total = total
        self.update_interval = update_interval
        self.current = 0
        self.start_time = time.time()
    
    def update(self, count=1):
        """Update progress counter"""
        self.current += count
        
        # Only print update at intervals or when complete
        if self.current % self.update_interval == 0 or self.current == self.total:
            elapsed = time.time() - self.start_time
            percent = (self.current / self.total) * 100
            
            if self.current > 0:
                rate = self.current / elapsed
                remaining = (self.total - self.current) / rate if rate > 0 else 0
                
                print(f"    Progress: {self.current}/{self.total} ({percent:.1f}%) | "
                      f"Elapsed: {self._format_time(elapsed)} | "
                      f"ETA: {self._format_time(remaining)} | "
                      f"Rate: {rate:.1f} iter/sec")
    
    def _format_time(self, seconds):
        """Format seconds into readable time string"""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            mins = int(seconds // 60)
            secs = int(seconds % 60)
            return f"{mins}m {secs}s"
        else:
            hours = int(seconds // 3600)
            mins = int((seconds % 3600) // 60)
            return f"{hours}h {mins}m"

def run_glm_robust(df, dependent_var, covariates=['Seizures_intraop', 'GA_EEG'], 
                                n_perm=10000, seed=None):
    """
    Robust analysis with permutation testing.
    
    Methodology:
    1. RLM for point estimates (robust to outliers)
    2. RLM's sandwich estimator for SEs/CIs (robust to heteroscedasticity)
    3. Permutation test using RLM for distribution-free p-values
    
    Parameters:
    -----------
    df : DataFrame
        Input data
    dependent_var : str
        Name of dependent variable
    covariates : list
        List of covariate names to adjust for
    n_perm : int
        Number of permutation iterations (default: 10000)
    seed : int, optional
        Random seed for reproducibility
        
    Returns:
    --------
    dict : Dictionary with analysis results
    """
    
    if seed is not None:
        np.random.seed(seed)
    
    # Check for required columns and drop missing data
    required_cols = ['ND_status'] + covariates + [dependent_var]
    analysis_df = df[required_cols].dropna()
    
    # Minimum sample size check
    if len(analysis_df) < 10:
        print(f"      Warning: Only {len(analysis_df)} observations after removing missing data")
        if len(analysis_df) < 5:
            return None
    
    # Build formula
    covariate_str = ' + '.join(covariates)
    full_formula = f'{dependent_var} ~ ND_status + {covariate_str}'
    
    # =========================================================================
    # PART 1: Fit original RLM model for point estimates and robust inference
    # =========================================================================
    try:
        full_model = rlm(full_formula, data=analysis_df).fit()
    except Exception as e:
        print(f"      Error fitting original model: {e}")
        return None
    
    # Extract coefficient, SE, and CI from RLM (using sandwich estimator)
    nd_coef = full_model.params['ND_status']
    nd_se = full_model.bse['ND_status']  # Robust standard error
    nd_t = full_model.tvalues['ND_status']
    nd_ci = full_model.conf_int().loc['ND_status']  # Robust 95% CI
    
    # Get degrees of freedom
    nd_df1 = 1  # Single coefficient
    nd_df2 = len(analysis_df) - len(full_model.params)  # n - p
    
    # =========================================================================
    # PART 2: Calculate adjusted means at mean covariate values
    # =========================================================================
    # Calculate mean values for each covariate
    mean_covariates = {cov: analysis_df[cov].mean() for cov in covariates}
    
    # Create prediction datasets
    pred_data_overall = pd.DataFrame({
        'ND_status': [analysis_df['ND_status'].mean()],
        **mean_covariates
    })
    pred_data_no_nd = pd.DataFrame({
        'ND_status': [0],
        **mean_covariates
    })
    pred_data_nd = pd.DataFrame({
        'ND_status': [1],
        **mean_covariates
    })
    
    # Get adjusted means from model predictions
    adj_mean_overall = full_model.predict(pred_data_overall)[0]
    adj_mean_no_nd = full_model.predict(pred_data_no_nd)[0]
    adj_mean_nd = full_model.predict(pred_data_nd)[0]
    mean_diff = adj_mean_nd - adj_mean_no_nd
    
    # =========================================================================
    # PART 3: Calculate robust SEs and CIs for adjusted means using bootstrapping
    # =========================================================================
    n_bootstrap = 10000
    boot_means_overall = []
    boot_means_no_nd = []
    boot_means_nd = []
    boot_diffs = []
    
    n_failures = 0  # Track convergence failures
    
    for i in tqdm(range(n_bootstrap)):
        try:
            # Resample with replacement from the analysis dataset
            boot_sample = analysis_df.sample(n=len(analysis_df), replace=True)
            
            # Refit the RLM model on the bootstrap sample
            boot_model = rlm(full_formula, data=boot_sample).fit()
            
            # Calculate predictions using the REFITTED model
            m_overall = boot_model.predict(pred_data_overall)[0]
            m_no_nd = boot_model.predict(pred_data_no_nd)[0]
            m_nd = boot_model.predict(pred_data_nd)[0]
            
            boot_means_overall.append(m_overall)
            boot_means_no_nd.append(m_no_nd)
            boot_means_nd.append(m_nd)
            boot_diffs.append(m_nd - m_no_nd)
            
        except Exception as e:
            # RLM can fail to converge on some bootstrap samples
            n_failures += 1
            continue
    
    # Report if there were convergence issues
    if n_failures > 0:
        print(f"      Note: {n_failures}/{n_bootstrap} bootstrap samples failed to converge")
    
    # Only proceed if we have enough successful bootstrap samples
    if len(boot_means_overall) < 100:
        print(f"      Warning: Only {len(boot_means_overall)} successful bootstrap samples")
        # Fall back to delta method or return None
        se_overall = se_no_nd = se_nd = se_diff = np.nan
        ci_overall = ci_no_nd = ci_nd = ci_diff = [np.nan, np.nan]
    else:
        # Calculate SEs and CIs from successful bootstrap samples
        se_overall = np.std(boot_means_overall, ddof=1)
        se_no_nd = np.std(boot_means_no_nd, ddof=1)
        se_nd = np.std(boot_means_nd, ddof=1)
        se_diff = np.std(boot_diffs, ddof=1)
        
        ci_overall = np.percentile(boot_means_overall, [2.5, 97.5])
        ci_no_nd = np.percentile(boot_means_no_nd, [2.5, 97.5])
        ci_nd = np.percentile(boot_means_nd, [2.5, 97.5])
        ci_diff = np.percentile(boot_diffs, [2.5, 97.5])
    
    # =========================================================================
    # PART 4: Permutation test for distribution-free p-value
    # =========================================================================
    print(f"      Running {n_perm} permutations for p-value...")

    perm_coefs = []
    n_perm_failures = 0

    perm_tracker = ProgressTracker(n_perm, update_interval=max(100, n_perm // 50))

    for i in range(n_perm):
        # Permute ND_status labels (keeping covariates fixed)
        perm_df = analysis_df.copy()
        perm_df['ND_status'] = np.random.permutation(perm_df['ND_status'].values)
        
        try:
            perm_model = rlm(full_formula, data=perm_df).fit()
            perm_coefs.append(perm_model.params['ND_status'])
        except Exception as e:
            n_perm_failures += 1
            continue
        
        perm_tracker.update(1)
    
    # Check for excessive failures
    if n_perm_failures > n_perm * 0.2:
        print(f"      Warning: {n_perm_failures}/{n_perm} permutation iterations failed")
        return None
    
    if len(perm_coefs) < 100:
        print(f"      Error: Only {len(perm_coefs)} successful permutations")
        return None
    
    # Calculate two-tailed permutation p-value
    # Proportion of permuted coefficients as extreme as observed
    perm_p = (np.sum(np.abs(perm_coefs) >= np.abs(nd_coef)) + 1) / (len(perm_coefs) + 1)

    
    # =========================================================================
    # PART 5: Get covariate information
    # =========================================================================
    covariate_info = {}
    for cov in covariates:
        if cov in full_model.params.index:
            covariate_info[cov] = {
                'coef': full_model.params[cov],
                'se': full_model.bse[cov],
                'p': full_model.pvalues[cov]
            }
    
    # =========================================================================
    # PART 6: Calculate unadjusted descriptives (median, Q1, and Q3)
    # =========================================================================
    # Overall
    unadj_median_overall = analysis_df[dependent_var].median()
    unadj_q1_overall = analysis_df[dependent_var].quantile(0.25)
    unadj_q3_overall = analysis_df[dependent_var].quantile(0.75)
    
    # No ND group
    no_nd_data = analysis_df[analysis_df['ND_status'] == 0][dependent_var]
    unadj_median_no_nd = no_nd_data.median()
    unadj_q1_no_nd = no_nd_data.quantile(0.25)
    unadj_q3_no_nd = no_nd_data.quantile(0.75)
    
    # ND group
    nd_data = analysis_df[analysis_df['ND_status'] == 1][dependent_var]
    unadj_median_nd = nd_data.median()
    unadj_q1_nd = nd_data.quantile(0.25)
    unadj_q3_nd = nd_data.quantile(0.75)
    
    # =========================================================================
    # PART 7: Calculate effect sizes
    # =========================================================================
    effect_sizes = calculate_effect_sizes(
        analysis_df, 
        dependent_var, 
        full_model  # Pass the model object, not nd_coef!
    )
    
    # =========================================================================
    # PART 8: Compile and return results
    # =========================================================================
    results = {
        'variable': parse_variable_name(dependent_var),
        'raw_variable': dependent_var,
        'n_total': len(analysis_df),
        'n_no_nd': len(analysis_df[analysis_df['ND_status'] == 0]),
        'n_nd': len(analysis_df[analysis_df['ND_status'] == 1]),
        
        # Unadjusted descriptives
        'unadj_median_overall': unadj_median_overall,
        'unadj_q1_overall': unadj_q1_overall,
        'unadj_q3_overall': unadj_q3_overall,
        'unadj_median_no_nd': unadj_median_no_nd,
        'unadj_q1_no_nd': unadj_q1_no_nd,
        'unadj_q3_no_nd': unadj_q3_no_nd,
        'unadj_median_nd': unadj_median_nd,
        'unadj_q1_nd': unadj_q1_nd,
        'unadj_q3_nd': unadj_q3_nd,
        
        # Adjusted means (point estimates from RLM)
        'adj_mean_overall': adj_mean_overall,
        'adj_mean_no_nd': adj_mean_no_nd,
        'adj_mean_nd': adj_mean_nd,
        'mean_diff': mean_diff,
        
        # Robust standard errors (from RLM sandwich estimator)
        'adj_se_overall': se_overall,
        'adj_se_no_nd': se_no_nd,
        'adj_se_nd': se_nd,
        'se_diff': se_diff,
        
        # Robust confidence intervals (from RLM)
        'ci_overall_lower': ci_overall[0],
        'ci_overall_upper': ci_overall[1],
        'ci_no_nd_lower': ci_no_nd[0],
        'ci_no_nd_upper': ci_no_nd[1],
        'ci_nd_lower': ci_nd[0],
        'ci_nd_upper': ci_nd[1],
        'ci_diff_lower': ci_diff[0],
        'ci_diff_upper': ci_diff[1],
        
        # Coefficient statistics
        'nd_coef': nd_coef,
        'nd_se': nd_se,
        'nd_t': nd_t,
        'nd_ci_lower': nd_ci[0],
        'nd_ci_upper': nd_ci[1],
        'nd_f': np.nan,  # Not applicable for RLM
        'nd_df1': nd_df1,
        'nd_df2': nd_df2,
        
        # P-values
        'perm_p': perm_p,  # Distribution-free from permutation
        'parametric_p': full_model.pvalues['ND_status'],  # From RLM
        
        # Effect size
        'partial_eta_sq': np.nan,  # Not applicable for RLM
        
        # Model fit
        'r_squared': np.nan,  # Not provided by RLM
        'adj_r_squared': np.nan,
        
        # Covariate information
        'covariate_info': covariate_info,
        'covariates': covariates
    }
    
    # Add effect sizes
    results.update(effect_sizes)
    
    return results

def calculate_effect_sizes(analysis_df, dependent_var, model_results, nd_coef=None, nd_se=None):
    """Calculate standardized effect sizes with confidence intervals
    
    Computes both unadjusted and adjusted Hedge's g with 95% CIs.
    Uses residual SD for adjusted calculations (proper approach).
    
    Parameters:
    -----------
    analysis_df : DataFrame
        Analysis dataframe
    dependent_var : str
        Dependent variable name
    model_results : statsmodels RegressionResults
        Fitted regression model results object
    nd_coef : float, optional
        ND coefficient from model (extracted from model_results if not provided)
    nd_se : float, optional
        Standard error of ND coefficient
        
    Returns:
    --------
    dict : Effect size statistics
    """
    
    # Get group-level descriptives for unadjusted calculations
    nd_group = analysis_df[analysis_df['ND_status'] == 1][dependent_var]
    no_nd_group = analysis_df[analysis_df['ND_status'] == 0][dependent_var]
    
    n_nd = len(nd_group)
    n_no_nd = len(no_nd_group)
    n_total = n_nd + n_no_nd
    
    mean_nd = nd_group.mean()
    mean_no_nd = no_nd_group.mean()
    sd_nd = nd_group.std(ddof=1)
    sd_no_nd = no_nd_group.std(ddof=1)
    
    # Pooled standard deviation (for UNADJUSTED calculations only)
    pooled_sd = np.sqrt(((n_nd - 1) * sd_nd**2 + (n_no_nd - 1) * sd_no_nd**2) / 
                        (n_nd + n_no_nd - 2))
    
    # =========================================================================
    # UNADJUSTED Hedge's g
    # =========================================================================
    df_unadj = n_total - 2
    correction_unadj = 1 - 3/(4*(n_total-2) - 1)
    t_crit_unadj = stats.t.ppf(0.975, df_unadj)
    
    unadj_mean_diff = mean_nd - mean_no_nd
    cohens_d_unadj = unadj_mean_diff / pooled_sd if pooled_sd > 0 else np.nan
    hedges_g_unadj = cohens_d_unadj * correction_unadj if not np.isnan(cohens_d_unadj) else np.nan
    
    se_d_unadj = np.sqrt((n_total / (n_nd * n_no_nd)) + 
                         (cohens_d_unadj**2 / (2 * n_total)))
    se_g_unadj = se_d_unadj * correction_unadj
    
    g_unadj_ci_lower = hedges_g_unadj - t_crit_unadj * se_g_unadj
    g_unadj_ci_upper = hedges_g_unadj + t_crit_unadj * se_g_unadj
    
    # =========================================================================
    # ADJUSTED Hedge's g (using RESIDUAL SD from regression model)
    # =========================================================================
    if model_results is not None:
        # Extract residual SD from model (this is the KEY correction)
        residual_sd = np.sqrt(np.sum(model_results.resid**2) / model_results.df_resid)
        # Alternative: residual_sd = np.sqrt(model_results.mse_resid)
        
        # Get adjusted mean difference
        if nd_coef is None:
            nd_coef = model_results.params['ND_status']  # Adjust variable name as needed
        if nd_se is None:
            nd_se = model_results.bse['ND_status']
        
        adj_mean_diff = nd_coef
        
        # Degrees of freedom for adjusted model
        df_adj = model_results.df_resid
        correction_adj = 1 - (3 / (4 * df_adj - 1))
        t_crit_adj = stats.t.ppf(0.975, df_adj)
        
        # Calculate adjusted Hedge's g using RESIDUAL SD
        cohens_d_adj = adj_mean_diff / residual_sd if residual_sd > 0 else np.nan
        hedges_g_adj = cohens_d_adj * correction_adj if not np.isnan(cohens_d_adj) else np.nan
        
        # SE for adjusted effect size
        # Note: This is an approximation; exact SE is complex for adjusted designs
        se_d_adj = np.sqrt((n_total / (n_nd * n_no_nd)) + 
                          (cohens_d_adj**2 / (2 * df_adj)))
        se_g_adj = se_d_adj * correction_adj
        
        g_adj_ci_lower = hedges_g_adj - t_crit_adj * se_g_adj
        g_adj_ci_upper = hedges_g_adj + t_crit_adj * se_g_adj
    else:
        hedges_g_adj = np.nan
        se_g_adj = np.nan
        g_adj_ci_lower = np.nan
        g_adj_ci_upper = np.nan
        residual_sd = np.nan
    
    return {
        # Unadjusted
        'hedges_g_unadj': hedges_g_unadj,
        'se_g_unadj': se_g_unadj,
        'g_unadj_ci_lower': g_unadj_ci_lower,
        'g_unadj_ci_upper': g_unadj_ci_upper,
        'unadj_mean_diff': unadj_mean_diff,
        'pooled_sd': pooled_sd,
        
        # Adjusted
        'hedges_g_adj': hedges_g_adj,
        'se_g_adj': se_g_adj,
        'g_adj_ci_lower': g_adj_ci_lower,
        'g_adj_ci_upper': g_adj_ci_upper,
        'adj_mean_diff': adj_mean_diff if model_results else np.nan,
        'residual_sd': residual_sd,
        
        # Supporting
        'n_nd': n_nd,
        'n_no_nd': n_no_nd,
        'df_unadj': df_unadj,
        'df_adj': df_adj if model_results else np.nan
    }


def save_results_to_csv(results_list, output_file, mode='replace'):
    """
    Save analysis results to CSV file
    
    Parameters:
    -----------
    results_list : list
        List of results dictionaries
    output_file : str
        Path to output CSV file
    mode : str
        'replace' - overwrite entire file
        'append' - append new results to existing file
    """
    
    if len(results_list) == 0:
        print(f"  Warning: No results to save to {output_file}")
        return
    
    df_rows = []
    
    for res in results_list:
        row = {
            'variable': res['variable'],
            'raw_variable': res['raw_variable'],
            'n_total': res['n_total'],
            'n_no_nd': res['n_no_nd'],
            'n_nd': res['n_nd'],
            
            # Unadjusted descriptives
            'unadj_median_overall': res.get('unadj_median_overall', np.nan),
            'unadj_q1_overall': res.get('unadj_q1_overall', np.nan),
            'unadj_q3_overall': res.get('unadj_q3_overall', np.nan),
            'unadj_median_no_nd': res.get('unadj_median_no_nd', np.nan),
            'unadj_q1_no_nd': res.get('unadj_q1_no_nd', np.nan),
            'unadj_q3_no_nd': res.get('unadj_q3_no_nd', np.nan),
            'unadj_median_nd': res.get('unadj_median_nd', np.nan),
            'unadj_q1_nd': res.get('unadj_q1_nd', np.nan),
            'unadj_q3_nd': res.get('unadj_q3_nd', np.nan),
            
            # Adjusted means
            'adj_mean_overall': res['adj_mean_overall'],
            'adj_se_overall': res['adj_se_overall'],
            'ci_overall_lower': res.get('ci_overall_lower', np.nan),
            'ci_overall_upper': res.get('ci_overall_upper', np.nan),
            
            'adj_mean_no_nd': res['adj_mean_no_nd'],
            'adj_se_no_nd': res['adj_se_no_nd'],
            'ci_no_nd_lower': res.get('ci_no_nd_lower', np.nan),
            'ci_no_nd_upper': res.get('ci_no_nd_upper', np.nan),
            
            'adj_mean_nd': res['adj_mean_nd'],
            'adj_se_nd': res['adj_se_nd'],
            'ci_nd_lower': res.get('ci_nd_lower', np.nan),
            'ci_nd_upper': res.get('ci_nd_upper', np.nan),
            
            # Difference
            'mean_diff': res.get('mean_diff', np.nan),
            'se_diff': res.get('se_diff', np.nan),
            'ci_diff_lower': res.get('ci_diff_lower', np.nan),
            'ci_diff_upper': res.get('ci_diff_upper', np.nan),
            
            # Coefficients
            'nd_coef': res['nd_coef'],
            'nd_se': res['nd_se'],
            'nd_t': res['nd_t'],
            'nd_ci_lower': res['nd_ci_lower'],
            'nd_ci_upper': res['nd_ci_upper'],
            'nd_f': res['nd_f'],
            'nd_df1': res['nd_df1'],
            'nd_df2': res['nd_df2'],
            
            # P-values and q-values
            'perm_p': res['perm_p'],
            'parametric_p': res['parametric_p'],
            
            # Effect sizes - Unadjusted Hedge's g
            'hedges_g_unadj': res.get('hedges_g_unadj', np.nan),
            'g_unadj_ci_lower': res.get('g_unadj_ci_lower', np.nan),
            'g_unadj_ci_upper': res.get('g_unadj_ci_upper', np.nan),
            
            # Effect sizes - Adjusted Hedge's g
            'hedges_g_adj': res.get('hedges_g_adj', np.nan),
            'g_adj_ci_lower': res.get('g_adj_ci_lower', np.nan),
            'g_adj_ci_upper': res.get('g_adj_ci_upper', np.nan),
            
            # Supporting statistics
            'pooled_sd': res.get('pooled_sd', np.nan),
            'beta': res.get('beta', np.nan),
            'correction_factor': res.get('correction_factor', np.nan),
            'partial_eta_sq': res['partial_eta_sq'],
            
            # Model fit
            'r_squared': res['r_squared'],
            'adj_r_squared': res['adj_r_squared'],
            'covariates': ','.join(res['covariates']),
        }
        
        # Add covariate info
        for cov_name, cov_data in res['covariate_info'].items():
            row[f'{cov_name}_coef'] = cov_data['coef']
            row[f'{cov_name}_se'] = cov_data['se']
            row[f'{cov_name}_p'] = cov_data['p']
        
        df_rows.append(row)
    
    new_df = pd.DataFrame(df_rows)
    
    if mode == 'replace':
        # Overwrite file
        new_df.to_csv(output_file, index=False)
    elif mode == 'append':
        # Append to existing file
        if os.path.exists(output_file):
            existing_df = pd.read_csv(output_file)
            combined_df = pd.concat([existing_df, new_df], ignore_index=True)
            combined_df.to_csv(output_file, index=False)
        else:
            new_df.to_csv(output_file, index=False)

def main():
    """Main Phase 7 robust analysis function with base-variable-level incremental saving"""
    
    overall_start = time.time()
    
    print("="*80)
    print("PHASE 7 ROBUST STATISTICAL ANALYSIS")
    print("GLM Adjusting for Seizures + GA_EEG (All Variables)")
    print("="*80)
    print("\nMethods:")
    print("  - Permutation-based p-values, standard errors and CIs")
    print("  - Hedge's g effect sizes (adjusted & unadjusted) with 95% CIs")
    print("  - Incremental saving by base variable (CSV + PDF)")
    print("="*80)
    print(f"\nAnalysis started at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Define output files
    csv_output = 'analysis_step_1.csv'
    
    print("\nLoading data...")
    df = pd.read_excel(r'final_data.xlsx')
    
    # Check for required columns
    if 'Seizures_intraop' not in df.columns:
        print("\nERROR: 'Seizures_intraop' column not found!")
        return
    
    if 'GA_EEG' not in df.columns:
        print("\nERROR: 'GA_EEG' column not found!")
        return
    
    # Find columns to analyze
    target_suffixes = ['_median', '_IQR', '_theil_sen_slope', '_theil_sen_rmse', '_mann_kendall_tau']
    columns_to_analyze = [col for col in df.columns if any(col.endswith(suffix) for suffix in target_suffixes)]
    
    print(f"Found {len(columns_to_analyze)} total variables to analyze")
    
    # Group variables by base variable
    base_var_groups = {}
    for col in columns_to_analyze:
        base_var = get_base_variable(col)
        if base_var not in base_var_groups:
            base_var_groups[base_var] = []
        base_var_groups[base_var].append(col)
    
    # Order base variables according to var_dict
    ordered_base_vars = []
    for display_name in var_dict().values():
        for base_var, _ in base_var_groups.items():
            if get_base_variable_display_name(base_var) == display_name:
                ordered_base_vars.append(base_var)
                break
    
    print(f"Grouped into {len(ordered_base_vars)} base variables")
    
    # Check for existing results and determine which base variables to skip
    completed_base_vars = set()
    all_results = []
    
    if os.path.exists(csv_output):
        print(f"\n{'='*80}")
        print(f"RESUMING FROM EXISTING RESULTS")
        print(f"{'='*80}")
        print(f"Found existing file: {csv_output}")
        
        existing_df = pd.read_csv(csv_output)
        completed_variables = existing_df['raw_variable'].tolist()
        
        # Determine which base variables are complete
        for base_var in ordered_base_vars:
            expected_vars = base_var_groups[base_var]
            if all(var in completed_variables for var in expected_vars):
                completed_base_vars.add(base_var)
        
        print(f"Already completed: {len(completed_base_vars)} base variables")
        print(f"Remaining: {len(ordered_base_vars) - len(completed_base_vars)} base variables")
        
        # Load existing results
        for _, row in existing_df.iterrows():
            result = {
                'variable': row['variable'],
                'raw_variable': row['raw_variable'],
                'n_total': row['n_total'],
                'n_no_nd': row['n_no_nd'],
                'n_nd': row['n_nd'],
                'unadj_median_overall': row.get('unadj_median_overall', np.nan),
                'unadj_q1_overall': row.get('unadj_q1_overall', np.nan),
                'unadj_q3_overall': row.get('unadj_q3_overall', np.nan),
                'unadj_median_no_nd': row.get('unadj_median_no_nd', np.nan),
                'unadj_q1_no_nd': row.get('unadj_q1_no_nd', np.nan),
                'unadj_q3_no_nd': row.get('unadj_q3_no_nd', np.nan),
                'unadj_median_nd': row.get('unadj_median_nd', np.nan),
                'unadj_q1_nd': row.get('unadj_q1_nd', np.nan),
                'unadj_q3_nd': row.get('unadj_q3_nd', np.nan),
                'adj_mean_overall': row['adj_mean_overall'],
                'adj_se_overall': row['adj_se_overall'],
                'ci_overall_lower': row.get('ci_overall_lower', np.nan),
                'ci_overall_upper': row.get('ci_overall_upper', np.nan),
                'adj_mean_no_nd': row['adj_mean_no_nd'],
                'adj_se_no_nd': row['adj_se_no_nd'],
                'ci_no_nd_lower': row.get('ci_no_nd_lower', np.nan),
                'ci_no_nd_upper': row.get('ci_no_nd_upper', np.nan),
                'adj_mean_nd': row['adj_mean_nd'],
                'adj_se_nd': row['adj_se_nd'],
                'ci_nd_lower': row.get('ci_nd_lower', np.nan),
                'ci_nd_upper': row.get('ci_nd_upper', np.nan),
                'mean_diff': row.get('mean_diff', np.nan),
                'se_diff': row.get('se_diff', np.nan),
                'ci_diff_lower': row.get('ci_diff_lower', np.nan),
                'ci_diff_upper': row.get('ci_diff_upper', np.nan),
                'nd_coef': row['nd_coef'],
                'nd_se': row['nd_se'],
                'nd_t': row['nd_t'],
                'nd_ci_lower': row['nd_ci_lower'],
                'nd_ci_upper': row['nd_ci_upper'],
                'nd_f': row['nd_f'],
                'nd_df1': row['nd_df1'],
                'nd_df2': row['nd_df2'],
                'perm_p': row['perm_p'],
                'parametric_p': row['parametric_p'],
                'hedges_g_unadj': row.get('hedges_g_unadj', np.nan),
                'g_unadj_ci_lower': row.get('g_unadj_ci_lower', np.nan),
                'g_unadj_ci_upper': row.get('g_unadj_ci_upper', np.nan),
                'hedges_g_adj': row.get('hedges_g_adj', np.nan),
                'g_adj_ci_lower': row.get('g_adj_ci_lower', np.nan),
                'g_adj_ci_upper': row.get('g_adj_ci_upper', np.nan),
                'pooled_sd': row.get('pooled_sd', np.nan),
                'beta': row.get('beta', np.nan),
                'correction_factor': row.get('correction_factor', np.nan),
                'partial_eta_sq': row['partial_eta_sq'],
                'r_squared': row['r_squared'],
                'adj_r_squared': row['adj_r_squared'],
                'covariates': ['Seizures_intraop', 'GA_EEG'],
                'covariate_info': {}
            }
            
            # Reconstruct covariate_info
            for cov in ['Seizures_intraop', 'GA_EEG']:
                if f'{cov}_coef' in row and not pd.isna(row[f'{cov}_coef']):
                    result['covariate_info'][cov] = {
                        'coef': row[f'{cov}_coef'],
                        'se': row[f'{cov}_se'],
                        'p': row[f'{cov}_p']
                    }
            
            all_results.append(result)
        
        print(f"Loaded {len(all_results)} existing results")
        
        # Filter out completed base variables
        ordered_base_vars = [bv for bv in ordered_base_vars if bv not in completed_base_vars]
        
        if len(ordered_base_vars) == 0:
            print("\n" + "="*80)
            print("ALL BASE VARIABLES ALREADY COMPLETED!")
            print("Proceeding directly to FDR correction...")
            print("="*80)
    else:
        print(f"\nNo existing results found. Starting fresh analysis.")
    
    # Analyze remaining base variables
    if len(ordered_base_vars) > 0:
        print("\n" + "="*80)
        print(f"ANALYZING {len(ordered_base_vars)} BASE VARIABLES")
        print("="*80)
        
        for base_var_idx, base_var in enumerate(ordered_base_vars, 1):
            base_var_display = get_base_variable_display_name(base_var)
            total_base_idx = len(completed_base_vars) + base_var_idx
            total_base_vars = len(completed_base_vars) + len(ordered_base_vars)
            
            print(f"\n{'='*80}")
            print(f"BASE VARIABLE [{total_base_idx}/{total_base_vars}]: {base_var_display}")
            print(f"{'='*80}")
            
            variants = base_var_groups[base_var]
            print(f"Analyzing {len(variants)} variants...")
            
            base_var_results = []
            
            for var_idx, col in enumerate(variants, 1):
                print(f"\n  [{var_idx}/{len(variants)}] {col}")
                
                result = run_glm_robust(
                    df, 
                    col, 
                    covariates=['Seizures_intraop', 'GA_EEG'],
                    n_perm=10000,
                    seed=129 + total_base_idx * 100 + var_idx
                )
                
                if result is not None:
                    base_var_results.append(result)
                    all_results.append(result)
                    print(f"      ✓ Complete - Perm p={result['perm_p']:.4f}, "
                          f"g(unadj)={result['hedges_g_unadj']:.3f}, "
                          f"g(adj)={result['hedges_g_adj']:.3f}")
                else:
                    print(f"      ✗ Failed - insufficient data")
            
            # After completing all variants of this base variable, save to CSV
            if len(base_var_results) > 0:
                print(f"\n  {'─'*76}")
                print(f"  Base variable complete: {len(base_var_results)} variants analyzed")
                print(f"  Saving to CSV...")
                
                # Append to CSV (without q-values for now)
                save_results_to_csv(base_var_results, csv_output, mode='append')
                print(f"  ✓ CSV updated: {csv_output}")
        
        print(f"\n{'='*80}")
        print(f"Individual analysis complete: {len(all_results)} total variables analyzed")
        print(f"{'='*80}")
    
    # Extract permutation p-values
    perm_p_values = np.array([res['perm_p'] for res in all_results])
    

    
    # Update CSV
    save_results_to_csv(all_results, csv_output, mode='replace')
    

    
    # Final summary
    overall_elapsed = time.time() - overall_start
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"\nTotal analysis time: {overall_elapsed/60:.1f} minutes ({overall_elapsed/3600:.2f} hours)")
    print(f"Completed at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    print(f"\nPhase 7 - Robust GLM Adj Seizures+GA (All):")
    print(f"  Variables analyzed: {len(all_results)}")
    print(f"  CSV: {csv_output}")
    
    print("\n" + "="*80)
    print("Robust analysis complete!")
    print("Methods used:")
    print("  ✓ Permutation-based p-values, SEs and CIs")
    print("  ✓ Hedge's g effect sizes (adjusted & unadjusted) with 95% CIs")
    print("  ✓ Incremental saving by base variable")
    print("="*80)

if __name__ == "__main__":
    main()