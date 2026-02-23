#!/usr/bin/env python3
"""
Regenerate PDF with Local FDR instead of q-values
Loads results from existing CSV, recalculates local FDR, and generates new PDF
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import re
import warnings
import os
from statsmodels.stats.multitest import multipletests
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

def calculate_local_fdr(pvalues):
    """
    Calculate local FDR values from p-values using the locfdr approach.
    Local FDR estimates the posterior probability that each test is null.
    
    Parameters:
    -----------
    pvalues : array-like
        Array of p-values
        
    Returns:
    --------
    array : Local FDR values
    """
    # Convert p-values to z-scores (two-tailed)
    pvalues_capped = np.clip(pvalues, 1e-16, 1 - 1e-16)
    zscores = stats.norm.ppf(1 - pvalues_capped / 2)
    
    try:
        # Simple empirical approach to local FDR
        # This estimates f0(z) / f(z) where f0 is null density and f is observed density
        
        # Estimate null proportion (pi0) using method of moments
        # Under null, p-values are uniform, so we estimate pi0 from upper tail
        lambda_val = 0.5
        pi0 = np.minimum(1, np.mean(pvalues > lambda_val) / (1 - lambda_val))
        
        # Kernel density estimation approach
        from scipy.stats import gaussian_kde
        
        # Estimate observed density
        kde = gaussian_kde(zscores)
        f_z = kde(zscores)
        
        # Null density (standard normal)
        f0_z = stats.norm.pdf(zscores)
        
        # Local FDR = pi0 * f0(z) / f(z)
        lfdr = pi0 * f0_z / f_z
        
        # Bound between 0 and 1
        lfdr = np.clip(lfdr, 0, 1)
        
        return lfdr
        
    except Exception as e:
        print(f"  Warning: local FDR calculation failed: {e}")
        print(f"  Falling back to simple monotone approximation")
        
        # Fallback: Simple monotone relationship with p-values
        # Sort p-values and assign proportional local FDR
        order = np.argsort(pvalues)
        ranks = np.argsort(order)
        
        # Monotone local FDR approximation
        sorted_pvals = np.sort(pvalues)
        m = len(pvalues)
        lfdr_sorted = np.minimum(1, sorted_pvals * m / (np.arange(1, m + 1)))
        
        # Ensure monotonicity
        for i in range(1, m):
            lfdr_sorted[i] = max(lfdr_sorted[i], lfdr_sorted[i-1])
        
        # Map back to original order
        lfdr = lfdr_sorted[ranks]
        
        return lfdr


def format_pvalue(p, test_stat=None):
    """Format p-value according to standards"""
    if test_stat is not None and np.isnan(test_stat):
        return "-"
    
    if pd.isna(p):
        return "N/a"
    if p < 0.001:
        return "p<0.001"
    else:
        return f"p={p:.3f}"

def clean_nan_text(text):
    """Replace any nan/NaN/NA in text with N/a"""
    if not isinstance(text, str):
        text = str(text)
    text = re.sub(r'\bnan\b', 'N/a', text, flags=re.IGNORECASE)
    text = re.sub(r'\bNA\b', 'N/a', text)
    return text

def capitalize_preserve_greek(text):
    """Capitalize first letter unless it's a Greek letter"""
    if not text or len(text) == 0:
        return text
    
    greek_letters = ['α', 'β', 'γ', 'δ', 'ε', 'ζ', 'η', 'θ', 'ι', 'κ', 'λ', 'μ', 'ν', 'ξ', 'ο', 'π', 'ρ', 'σ', 'τ', 'υ', 'φ', 'χ', 'ψ', 'ω']
    
    if text[0] in greek_letters:
        return text
    else:
        return text[0].upper() + text[1:]

def append_page_to_pdf(var_results, pdf_output, base_var_display, title_suffix=""):
    """Append one page to PDF for a base variable's results - showing LOCAL FDR"""
    
    import textwrap
    from matplotlib.backends.backend_pdf import PdfPages
    
    greek_dict = {
        "alpha": "α", "beta": "β", "theta": "θ", "tau": "τ", "delta": "δ", "eta": "η",
    }
    
    def apply_greek_replacements(text):
        if not isinstance(text, str):
            text = str(text)
        for greek_key, greek_val in greek_dict.items():
            text = re.sub(greek_key, greek_val, text, flags=re.IGNORECASE)
        return text
    
    n_total = var_results[0]['n_total']
    n_no_nd = var_results[0]['n_no_nd']
    n_nd = var_results[0]['n_nd']
    
    table_data = []
    
    for res in var_results:
        # Get t-statistic for checking NaN
        t_stat = res['nd_t']
        perm_p = res['perm_p']
        
        # Format permutation p-value
        perm_p_text = clean_nan_text(format_pvalue(perm_p, t_stat))
        
        # Format LOCAL FDR
        local_fdr_val = res.get('local_fdr', np.nan)

        if np.isnan(t_stat):
            lfdr_display = "-"
        elif not np.isnan(local_fdr_val):
            lfdr_display = f"lfdr={local_fdr_val:.3f}"
        else:
            lfdr_display = "N/a"
        
        # Format unadjusted medians and quartiles as [Q1 - Q3]
        unadj_overall = clean_nan_text(
            f"Med={res.get('unadj_median_overall', np.nan):.3f}\n"
            f"[{res.get('unadj_q1_overall', np.nan):.3f} - {res.get('unadj_q3_overall', np.nan):.3f}]"
        )
        unadj_no_nd = clean_nan_text(
            f"Med={res.get('unadj_median_no_nd', np.nan):.3f}\n"
            f"[{res.get('unadj_q1_no_nd', np.nan):.3f} - {res.get('unadj_q3_no_nd', np.nan):.3f}]"
        )
        unadj_nd = clean_nan_text(
            f"Med={res.get('unadj_median_nd', np.nan):.3f}\n"
            f"[{res.get('unadj_q1_nd', np.nan):.3f} - {res.get('unadj_q3_nd', np.nan):.3f}]"
        )
        
        # Format adjusted means with "Adj mean" and "Adj SE" labels
        adj_overall = clean_nan_text(f"Adj mean={res['adj_mean_overall']:.3f}\nAdj SE={res['adj_se_overall']:.3f}")
        adj_no_nd = clean_nan_text(f"Adj mean={res['adj_mean_no_nd']:.3f}\nAdj SE={res['adj_se_no_nd']:.3f}")
        adj_nd = clean_nan_text(f"Adj mean={res['adj_mean_nd']:.3f}\nAdj SE={res['adj_se_nd']:.3f}")
        
        # Combine unadjusted and adjusted
        overall_text = f"{unadj_overall}\n{adj_overall}"
        no_nd_text = f"{unadj_no_nd}\n{adj_no_nd}"
        nd_text = f"{unadj_nd}\n{adj_nd}"
        
        # Hedge's g - Unadjusted (based on raw means) - with spaces around CI
        hedges_g_unadj = res.get('hedges_g_unadj', np.nan)
        g_unadj_ci_lower = res.get('g_unadj_ci_lower', np.nan)
        g_unadj_ci_upper = res.get('g_unadj_ci_upper', np.nan)
        
        if not np.isnan(hedges_g_unadj):
            hedges_g_unadj_text = clean_nan_text(
                f"Unadj g={hedges_g_unadj:.3f}\n"
                f"95% CI [{g_unadj_ci_lower:.3f}, {g_unadj_ci_upper:.3f}]"
            )
        else:
            hedges_g_unadj_text = "-"
        
        # Hedge's g - Adjusted (based on model-adjusted means) - with spaces around CI
        hedges_g_adj = res.get('hedges_g_adj', np.nan)
        g_adj_ci_lower = res.get('g_adj_ci_lower', np.nan)
        g_adj_ci_upper = res.get('g_adj_ci_upper', np.nan)
        
        if not np.isnan(hedges_g_adj):
            hedges_g_adj_text = clean_nan_text(
                f"Adj g={hedges_g_adj:.3f}\n"
                f"95% CI [{g_adj_ci_lower:.3f}, {g_adj_ci_upper:.3f}]"
            )
        else:
            hedges_g_adj_text = "-"
        
        # Combine both for display
        hedges_g_combined = f"{hedges_g_unadj_text}\n{hedges_g_adj_text}"
        
        # Statistics column - NOW WITH LOCAL FDR ONLY
        if np.isnan(t_stat):
            stats_text = "-"
        else:
            stats_text = clean_nan_text(
                f"t({res['nd_df2']:.0f})={res['nd_t']:.2f}\n"
                f"{perm_p_text}\n"
                f"{lfdr_display}"
            )
        
        # Regression coefficient with CI (simplified) - with spaces around CI
        if not np.isnan(res['nd_coef']):
            coef_text = clean_nan_text(
                f"β={res['nd_coef']:.3f}\n"
                f"SE={res['nd_se']:.3f}\n"
                f"95% CI [{res['nd_ci_lower']:.3f}, {res['nd_ci_upper']:.3f}]"
            )
        else:
            coef_text = "-"
        
        # Covariates with subscripts for Seiz and GA
        cov_lines = []
        for cov_name, cov_data in res['covariate_info'].items():
            if 'Seizures_intraop' in cov_name:
                cov_display = 'β$_{Seiz}$'
            elif 'GA_EEG' in cov_name:
                cov_display = 'β$_{GA}$'
            else:
                cov_display = cov_name
            cov_lines.append(f"{cov_display}={cov_data['coef']:.3f}")
        cov_text = clean_nan_text("\n".join(cov_lines)) if cov_lines else "-"
        
        row = [
            res['variable'],
            overall_text,
            no_nd_text,
            nd_text,
            hedges_g_combined,
            stats_text,
            coef_text,
            cov_text,
            local_fdr_val,  # Hidden column for coloring
            perm_p  # Hidden column for p-value
        ]
        table_data.append(row)
    
    df = pd.DataFrame(table_data, columns=[
        'Variable',
        f'Overall\n(n={n_total})',
        f'No ND\n(n={n_no_nd})',
        f'ND\n(n={n_nd})',
        "Hedge's g\n(Unadj & Adj)\n95% CI",
        'Statistics\nt, p, lfdr',
        'ND Coefficient\nβ (SE)\n95% CI',
        'Covariates\n(β)',
        '_lfdr_numeric',
        '_p_numeric'
    ])
    
    df = df.replace(['nan', 'NaN', 'NA', np.nan], 'N/a')
    df['Variable'] = df['Variable'].apply(lambda x: capitalize_preserve_greek(apply_greek_replacements(str(x))))
    base_var_display = capitalize_preserve_greek(apply_greek_replacements(base_var_display))
    
    fig_width = 22
    fig_height = 13
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    
    ax.axis('off')
    ax.axis('tight')
    
    wrapped_vars = []
    for val in df['Variable']:
        wrapped = "\n".join(textwrap.wrap(str(val), width=28))
        wrapped_vars.append(wrapped)
    df['Variable'] = wrapped_vars
    
    # Updated highlighting logic using LOCAL FDR:
    # Green if lfdr < 0.2 (high confidence in alternative)
    # Light yellow if lfdr >= 0.2 but p < 0.05 (marginal)
    # White otherwise
    cell_colors = np.full((len(df), len(df.columns)-2), 'white', dtype=object)
    
    for i in range(len(df)):
        lfdr_val = df.iloc[i]['_lfdr_numeric']
        p_val = df.iloc[i]['_p_numeric']
        
        try:
            lfdr_val_float = float(lfdr_val)
        except:
            lfdr_val_float = 1.0
        
        try:
            p_val_float = float(p_val)
        except:
            p_val_float = 1.0
        
        if lfdr_val_float < 0.2:
            cell_colors[i] = '#FFFFCC'  # yellow
    
    # Remove the hidden columns before creating table
    df_display = df.drop(columns=['_lfdr_numeric', '_p_numeric'])
    
    table = ax.table(
        cellText=df_display.values,
        colLabels=df_display.columns,
        cellColours=cell_colors,
        loc='center',
        cellLoc='center'
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.3, 6.5)
    
    # Set column widths
    for (i, j), cell in table.get_celld().items():
        if j == 0:  # Variable
            cell.set_width(0.13)
        elif j in [1, 2, 3]:  # Overall, No ND, ND
            cell.set_width(0.12)
        elif j == 4:  # Hedge's g
            cell.set_width(0.17)
        elif j == 5:  # Statistics
            cell.set_width(0.11)
        elif j == 6:  # ND Coefficient
            cell.set_width(0.13)
        elif j == 7:  # Covariates
            cell.set_width(0.11)
            cell.set_fontsize(9)
        
        cell.set_text_props(ha='center', va='center')
        
        if i == 0:
            cell.set_text_props(ha='center', va='center', weight='bold')
            cell.set_fontsize(10.5)
    
    title_text = f"{base_var_display}{title_suffix}"
    fig.suptitle(title_text, fontsize=18, weight='bold', y=0.95)
    
    # Append to PDF
    if os.path.exists(pdf_output):
        from PyPDF2 import PdfReader, PdfWriter
        import io
        
        # Save current figure to a temporary buffer
        temp_buffer = io.BytesIO()
        with PdfPages(temp_buffer) as pdf:
            pdf.savefig(fig, bbox_inches='tight')
        temp_buffer.seek(0)
        
        # Read the existing PDF
        existing_pdf = PdfReader(pdf_output)
        new_page_pdf = PdfReader(temp_buffer)
        
        # Create a writer and add all pages
        writer = PdfWriter()
        for page in existing_pdf.pages:
            writer.add_page(page)
        for page in new_page_pdf.pages:
            writer.add_page(page)
        
        # Write back to the file
        with open(pdf_output, 'wb') as output_file:
            writer.write(output_file)
    else:
        # Create new PDF
        with PdfPages(pdf_output) as pdf:
            pdf.savefig(fig, bbox_inches='tight')
    
    plt.close(fig)

def main():
    """Load CSV, calculate local FDR, and regenerate PDF"""
    
    print("="*80)
    print("REGENERATING PDF WITH LOCAL FDR")
    print("="*80)
    
    # Define file paths
    csv_input = 'analysis_step_1.csv'
    csv_output = 'analysis_step_2.csv'
    pdf_output = 'analysis_step_2.pdf'
    
    # Check if input file exists
    if not os.path.exists(csv_input):
        print(f"\nERROR: Input file '{csv_input}' not found!")
        print("Please ensure the analysis has been run and the CSV file exists.")
        return
    
    # Load existing results
    print(f"\nLoading results from: {csv_input}")
    df = pd.read_csv(csv_input)
    print(f"  Loaded {len(df)} results")
    
    # Extract p-values
    perm_p_values = df['perm_p'].values
    print(f"\n  Calculating local FDR for {len(perm_p_values)} p-values...")
    
    # Calculate local FDR
    lfdr_values = calculate_local_fdr(perm_p_values)
    
    # Report statistics
    valid_lfdr = lfdr_values[~np.isnan(lfdr_values)]
    if len(valid_lfdr) > 0:
        print(f"\n  Local FDR Statistics:")
        print(f"    Range: [{np.min(valid_lfdr):.3f}, {np.max(valid_lfdr):.3f}]")
        print(f"    Mean: {np.mean(valid_lfdr):.3f}")
        print(f"    Median: {np.median(valid_lfdr):.3f}")
        
        lfdr_010 = np.sum(valid_lfdr < 0.10)
        lfdr_020 = np.sum((valid_lfdr >= 0.10) & (valid_lfdr < 0.20))
        lfdr_050 = np.sum((valid_lfdr >= 0.20) & (valid_lfdr < 0.50))
        
        print(f"\n  Significance breakdown:")
        print(f"    lfdr < 0.10:  {lfdr_010} variables (very strong)")
        print(f"    0.10 ≤ lfdr < 0.20:  {lfdr_020} variables (strong - GREEN)")
        print(f"    0.20 ≤ lfdr < 0.50:  {lfdr_050} variables (moderate)")
    
    # Add local FDR to dataframe
    df['local_fdr'] = lfdr_values
    
    # Save updated CSV
    print(f"\n  Saving updated results to: {csv_output}")
    df.to_csv(csv_output, index=False)
    print(f"  ✓ CSV saved with local FDR values")
    
    # Convert dataframe rows to results dictionaries for PDF generation
    print(f"\n  Converting results for PDF generation...")
    all_results = []
    
    for idx, row in df.iterrows():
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
            'local_fdr': row['local_fdr'],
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
    
    # Generate PDF with local FDR
    print(f"\n  Generating PDF: {pdf_output}")
    if os.path.exists(pdf_output):
        os.remove(pdf_output)
    
    # Get all base variables and order them
    all_base_vars = list(set([get_base_variable(r['raw_variable']) for r in all_results]))
    
    # Order them according to var_dict
    ordered_base_vars = []
    for display_name in var_dict().values():
        for base_var in all_base_vars:
            if get_base_variable_display_name(base_var) == display_name:
                ordered_base_vars.append(base_var)
                break
    
    print(f"  Generating {len(ordered_base_vars)} pages...")
    
    for idx, base_var in enumerate(ordered_base_vars, 1):
        base_var_display = get_base_variable_display_name(base_var)
        base_var_results = [r for r in all_results if get_base_variable(r['raw_variable']) == base_var]
        
        if len(base_var_results) > 0:
            # Sort by desired stat order
            stat_order = {'_median': 0, '_IQR': 1, '_theil_sen_slope': 2, '_theil_sen_rmse': 3, '_mann_kendall_tau': 4}
            def get_stat_order(r):
                raw = r['raw_variable']
                for suffix, order in stat_order.items():
                    if raw.endswith(suffix):
                        return order
                return 99
            base_var_results.sort(key=get_stat_order)
            print(f"    [{idx}/{len(ordered_base_vars)}] {base_var_display}")
            append_page_to_pdf(
                base_var_results,
                pdf_output,
                base_var_display,
                ' - Robust GLM (Adj: Seiz+GA)'
            )
    
    print(f"\n  ✓ PDF generated: {pdf_output}")
    
    # Final summary
    print("\n" + "="*80)
    print("REGENERATION COMPLETE")
    print("="*80)
    print(f"\nFiles created:")
    print(f"  CSV with local FDR: {csv_output}")
    print(f"  PDF with local FDR: {pdf_output}")
    print(f"\nLocal FDR interpretation:")
    print(f"  lfdr < 0.2:  Strong evidence against null (GREEN)")
    print(f"  lfdr < 0.5:  Moderate evidence against null")
    print(f"  lfdr > 0.5:  Weak evidence against null")
    print("="*80)

if __name__ == "__main__":
    main()