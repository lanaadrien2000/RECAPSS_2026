#!/usr/bin/env python3
"""
Statistical Analysis: Stress Mindset and Cognitive Appraisal in Competitive Tennis
==================================================================================
Hypotheses:
  H1: Stress-is-enhancing mindset → higher challenge appraisal
  H2: Stress-is-enhancing mindset → lower threat appraisal
  H3: Stress-is-enhancing mindset → higher controllable-by-self appraisal
  H4: Stress-is-enhancing mindset → lower overall stressfulness
  H5: Return-of-serve scenario → higher threat, lower control-by-self than other scenarios

Analysis approach follows Čopec et al. (2022):
  - Descriptives, reliability, intercorrelations
  - Bivariate Pearson correlations (SMM-G × appraisal DVs)
  - Hierarchical regression: Block 1 = covariates, Block 2 = SMM-G
  - Repeated-measures ANOVA for scenario comparisons (H5)
"""

# =============================================================================
# CELL 1: Setup & Imports
# =============================================================================
# If running in Colab, uncomment:
!pip install pingouin

import pandas as pd
import numpy as np
import scipy.stats as stats
import pingouin as pg
import statsmodels.api as sm
from statsmodels.stats.anova import AnovaRM
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("Packages loaded.")

# =============================================================================
# CELL 2: Load Data
# =============================================================================
# --- EDIT THIS PATH for your environment ---
# Colab: upload the file and use '/content/your_file.xlsx'
# Local: use your local path
FILE_PATH = 'survey_data.xlsx'

raw = pd.read_excel(FILE_PATH)
print(f"Raw data: {raw.shape[0]} rows × {raw.shape[1]} columns")

# =============================================================================
# CELL 3: Column Mapping & Recoding
# =============================================================================
# Match columns by keyword fragments rather than position, so the script
# survives column-order changes across Google Forms export versions.

def find_col(df, keyword, exclude=None):
    """Find a column whose name contains `keyword` (case-insensitive).
    If `exclude` is given, skip columns containing that string."""
    matches = [c for c in df.columns
               if keyword.lower() in c.lower()
               and (exclude is None or exclude.lower() not in c.lower())]
    if len(matches) == 1:
        return matches[0]
    elif len(matches) == 0:
        raise KeyError(f"No column found matching '{keyword}'")
    else:
        # If multiple matches, return the first one; caller can refine
        return matches[0]

def find_cols_ordered(df, keyword, n_expected):
    """Find `n_expected` columns matching `keyword`, preserving their
    original order in the dataframe (important for scenario sequencing)."""
    matches = [c for c in df.columns if keyword.lower() in c.lower()]
    if len(matches) != n_expected:
        print(f"  ⚠ Expected {n_expected} columns matching '{keyword}', found {len(matches)}: {matches}")
    return matches

# --- Screening items ---
screen_map = {
    find_col(raw, '18 years'):          'screen_age18',
    find_col(raw, 'semi-pro'):          'screen_competitive',
    find_col(raw, 'consent'):           'screen_consent',
    find_col(raw, '5 official match'):  'screen_matches',
}

# --- Demographics ---
demo_map = {
    find_col(raw, 'Age', exclude='Language'): 'age',
    find_col(raw, 'Gender'):                'gender',
    find_col(raw, 'competitive level'):     'level',
    find_col(raw, 'ranking'):               'ranking',
    find_col(raw, 'Years competing'):       'years_competing',
    find_col(raw, 'matches played'):        'matches_6mo',
}

# --- SMM-G items (8 items, identified by their stem text) ---
smm_stems = [
    ('negative and should be avoided',  'smm1_neg_avoid'),      # DEBILITATING
    ('facilitates my learning',         'smm2_learning'),       # ENHANCING
    ('depletes my health',              'smm3_depletes'),       # DEBILITATING
    ('enhances my performance',         'smm4_performance'),    # ENHANCING
    ('inhibits my learning',            'smm5_inhibits'),       # DEBILITATING
    ('improves my health',              'smm6_health'),         # ENHANCING
    ('debilitates my performance',      'smm7_debilitates'),    # DEBILITATING
    ('positive and should be utilized', 'smm8_pos_utilize'),    # ENHANCING
]
smm_map_cols = {}
for stem, label in smm_stems:
    smm_map_cols[find_col(raw, stem)] = label

# --- SAM items (7 dimensions × 3 scenarios = 21 columns) ---
# Google Forms appends " 2", " 3" etc. for repeated question text.
# Strategy: find all columns matching each dimension keyword, expect 3.
sam_dims = ['challenge', 'threat', 'importance', 'control_self',
            'control_others', 'uncontrollable', 'stressfulness']

sam_keywords = {
    'challenge':      'as a challenge',
    'threat':         'as a threat',
    'importance':     'important to you personally',
    'control_self':   'controllable by you',
    'control_others': 'controllable by others',
    'uncontrollable': 'uncontrollable by anyone',
    'stressfulness':  'stressful overall',
}

sam_map_cols = {}
for dim, kw in sam_keywords.items():
    cols = find_cols_ordered(raw, kw, 3)
    for sc_idx, sc_label in enumerate(['A', 'B', 'C']):
        if sc_idx < len(cols):
            sam_map_cols[cols[sc_idx]] = f'sam_{sc_label}_{dim}'

# --- Performance item ---
perf_col_map = {find_col(raw, 'affected your performance'): 'perf_impact'}

# Combine all mappings and rename
col_map = {**screen_map, **demo_map, **smm_map_cols, **sam_map_cols, **perf_col_map}
df = raw.rename(columns=col_map).copy()

# Verify all expected columns exist
expected = (list(screen_map.values()) + list(demo_map.values()) +
            [label for _, label in smm_stems] +
            [f'sam_{s}_{d}' for s in ['A','B','C'] for d in sam_dims] +
            ['perf_impact'])
missing = [c for c in expected if c not in df.columns]
if missing:
    print(f"⚠ MISSING COLUMNS after mapping: {missing}")
else:
    print(f"Column mapping successful — {len(col_map)} columns matched.")

# =============================================================================
# CELL 3b: Eligibility Screening & Data Cleaning
# =============================================================================
# Exclude anyone who did not answer "Yes" to ALL four screening items.
# This mirrors the survey logic: participants who fail any criterion
# should have been routed to an exit screen.

screen_cols = ['screen_age18', 'screen_competitive', 'screen_consent', 'screen_matches']
n_before = len(df)

# Strip whitespace from screening responses
for c in screen_cols:
    df[c] = df[c].astype(str).str.strip()

# Log exclusions with reasons
print(f"\n=== ELIGIBILITY SCREENING ===")
print(f"Total raw responses: {n_before}")

for c in screen_cols:
    failed = df[df[c] != 'Yes']
    if len(failed) > 0:
        print(f"  {c}: {len(failed)} excluded (values: {failed[c].unique().tolist()})")

# Apply filter: keep only rows where all four items == 'Yes'
eligible = df[screen_cols].eq('Yes').all(axis=1)
df = df[eligible].copy()
n_after = len(df)
print(f"Excluded: {n_before - n_after} participants")
print(f"Eligible sample: {n_after} participants")

# Additionally drop rows where ALL substantive items are missing
# (e.g., someone who passed screening but abandoned the survey)
smm_range = [c for c in df.columns if c.startswith('smm')]
sam_range = [c for c in df.columns if c.startswith('sam_')]
substantive_cols = smm_range + sam_range if smm_range else []
# We'll check after recoding — for now, flag any fully-empty rows
pre_recode_check = df.iloc[:, 17:46]  # raw SMM + SAM columns by position
empty_rows = pre_recode_check.isna().all(axis=1) | (pre_recode_check.astype(str).eq('nan').all(axis=1))
if empty_rows.sum() > 0:
    print(f"  ⚠ {empty_rows.sum()} eligible row(s) have no substantive data — will be dropped after recoding")

# Reset index for clean downstream processing
df = df.reset_index(drop=True)

# --- Numeric recoding ---

# SMM-G: 0–4 (Crum et al., 2013)
smm_map = {
    'Strongly disagree': 0, 'Disagree': 1, 'Neutral': 2,
    'Agree': 3, 'Strongly agree': 4
}
smm_cols = [c for c in df.columns if c.startswith('smm')]
for c in smm_cols:
    df[c] = df[c].str.strip().map(smm_map)

# Reverse-score debilitating items (1, 3, 5, 7 → cols smm1, smm3, smm5, smm7)
reverse_items = ['smm1_neg_avoid', 'smm3_depletes', 'smm5_inhibits', 'smm7_debilitates']
for c in reverse_items:
    df[c] = 4 - df[c]

# SAM: 1–5 (Peacock & Wong, 1990)
sam_map = {
    'Not at all': 1, 'Slightly': 2, 'Moderately': 3,
    'Quite a bit': 4, 'A great amount': 5
}
sam_cols = [c for c in df.columns if c.startswith('sam_')]
for c in sam_cols:
    df[c] = df[c].str.strip().map(sam_map)

# Performance impact: 1–5 scale (harmful → helpful)
perf_map = {
    'Very harmful': 1, 'Moderately harmful': 2, 'Slightly harmful': 3,
    'Slightly helpful': 4, 'Moderately helpful': 5, 'Very helpful': 6
}
df['perf_impact'] = df['perf_impact'].str.strip().map(perf_map)

# Demographics: numeric encoding for regression
df['age'] = pd.to_numeric(df['age'].astype(str).str.extract(r'(\d+)')[0], errors='coerce')
df['gender_coded'] = df['gender'].map({'Man': 0, 'Woman': 1})

level_map = {
    'National pro circuit': 1, 'ITF': 2, 'Challenger': 3,
    'ATP/WTA': 4, 'College plus pro events': 2, 'Other': 1
}
df['level_coded'] = df['level'].map(level_map)

years_map = {'0-1': 0.5, '2-3': 2.5, '4-6': 5, '7-10': 8.5, '11+': 13}
df['years_coded'] = df['years_competing'].map(years_map)

matches_map = {'5-10': 7.5, '11-20': 15.5, '21-40': 30.5, '41+': 50}
df['matches_coded'] = df['matches_6mo'].map(matches_map)

print("Recoding complete.")

# =============================================================================
# CELL 4: Compute Composites
# =============================================================================

# SMM-G composite (mean of 8 items, after reverse scoring)
df['smm_total'] = df[smm_cols].mean(axis=1)

# Scenario-level appraisal scores (single items per dimension per scenario)
# Cross-scenario means for H1–H4
for dim in sam_dims:
    scenario_cols = [f'sam_{s}_{dim}' for s in ['A', 'B', 'C']]
    df[f'appr_{dim}_mean'] = df[scenario_cols].mean(axis=1)

print("Composites computed.")

# Drop participants who passed screening but have no substantive data
has_smm = df['smm_total'].notna()
has_sam = df['appr_challenge_mean'].notna()
has_any = has_smm | has_sam
n_dropped = (~has_any).sum()
if n_dropped > 0:
    print(f"  Dropped {n_dropped} row(s) with no SMM-G or SAM data despite passing screening")
    df = df[has_any].reset_index(drop=True)

print(f"\nFinal analytic sample: {len(df)} participants")
print(f"  With SMM-G data: {df['smm_total'].notna().sum()}")
print(f"  With SAM data: {df['appr_challenge_mean'].notna().sum()}")

# =============================================================================
# CELL 5: Descriptive Statistics (Table 1 equivalent)
# =============================================================================

desc_vars = {
    'smm_total': 'SMM-G (composite)',
    'appr_challenge_mean': 'Challenge appraisal',
    'appr_threat_mean': 'Threat appraisal',
    'appr_importance_mean': 'Importance appraisal',
    'appr_control_self_mean': 'Controllable-by-self',
    'appr_control_others_mean': 'Controllable-by-others',
    'appr_uncontrollable_mean': 'Uncontrollable-by-anyone',
    'appr_stressfulness_mean': 'Overall stressfulness',
    'age': 'Age',
    'years_coded': 'Years competing',
    'matches_coded': 'Matches (6 mo.)',
}

desc_df = pd.DataFrame()
for var, label in desc_vars.items():
    s = df[var].dropna()
    desc_df = pd.concat([desc_df, pd.DataFrame({
        'Variable': [label],
        'N': [int(s.count())],
        'M': [s.mean()],
        'SD': [s.std()],
        'Min': [s.min()],
        'Max': [s.max()],
        'Skew': [s.skew()],
        'Kurt': [s.kurtosis()],
    })], ignore_index=True)

print("\n=== TABLE 1: Descriptive Statistics ===")
print(desc_df.to_string(index=False, float_format='%.2f'))

# =============================================================================
# CELL 6: Internal Consistency — Cronbach's Alpha for SMM-G
# =============================================================================

smm_data = df[smm_cols].dropna()
alpha_result = pg.cronbach_alpha(smm_data)
print(f"\n=== SMM-G Reliability ===")
print(f"Cronbach's α = {alpha_result[0]:.3f}  (95% CI: [{alpha_result[1][0]:.3f}, {alpha_result[1][1]:.3f}])")
print(f"N items = {len(smm_cols)}, N valid = {len(smm_data)}")

# Item-total correlations (useful for reporting)
print("\nItem-total correlations (corrected):")
for c in smm_cols:
    other = [x for x in smm_cols if x != c]
    total_other = smm_data[other].mean(axis=1)
    r = smm_data[c].corr(total_other)
    print(f"  {c:25s}  r_it = {r:.3f}")

# =============================================================================
# CELL 7: Intercorrelation Matrix
# =============================================================================

corr_vars = ['smm_total', 'appr_challenge_mean', 'appr_threat_mean',
             'appr_control_self_mean', 'appr_stressfulness_mean',
             'appr_importance_mean', 'appr_control_others_mean',
             'appr_uncontrollable_mean']

corr_labels = ['SMM-G', 'Challenge', 'Threat', 'Control-self',
               'Stressfulness', 'Importance', 'Control-others', 'Uncontrollable']

corr_data = df[corr_vars].dropna()
corr_matrix = corr_data.corr()
corr_matrix.index = corr_labels
corr_matrix.columns = corr_labels

print("\n=== TABLE 2: Intercorrelation Matrix ===")
print(corr_matrix.round(3).to_string())

# Significance testing for key correlations
print("\n--- Bivariate correlations with SMM-G (H1–H4) ---")
h_dvs = {
    'H1 Challenge': 'appr_challenge_mean',
    'H2 Threat': 'appr_threat_mean',
    'H3 Control-self': 'appr_control_self_mean',
    'H4 Stressfulness': 'appr_stressfulness_mean'
}
for label, var in h_dvs.items():
    valid = df[['smm_total', var]].dropna()
    r, p = stats.pearsonr(valid['smm_total'], valid[var])
    n = len(valid)
    print(f"  {label}: r({n-2}) = {r:.3f}, p = {p:.4f}")

# =============================================================================
# CELL 8: Hierarchical Regression — H1 through H4
# =============================================================================

def hierarchical_regression(df, dv_name, dv_label):
    """
    Two-block hierarchical regression:
      Block 1: gender_coded, level_coded, years_coded, matches_coded
      Block 2: smm_total
    Reports β, t, p, R², ΔR², F-change for each block.
    """
    covariates = ['gender_coded', 'level_coded', 'years_coded', 'matches_coded']
    predictor = 'smm_total'

    analytic = df[[dv_name] + covariates + [predictor]].dropna()
    y = analytic[dv_name]
    n = len(analytic)

    print(f"\n{'='*70}")
    print(f"HIERARCHICAL REGRESSION — DV: {dv_label}")
    print(f"N = {n}")
    print(f"{'='*70}")

    # Block 1: covariates only
    X1 = sm.add_constant(analytic[covariates])
    model1 = sm.OLS(y, X1).fit()
    r2_1 = model1.rsquared
    f_1 = model1.fvalue
    fp_1 = model1.f_pvalue

    print(f"\n--- Block 1: Demographic covariates ---")
    print(f"R² = {r2_1:.4f}, F({model1.df_model:.0f}, {model1.df_resid:.0f}) = {f_1:.3f}, p = {fp_1:.4f}")
    print(f"{'Predictor':<20s} {'β':>8s} {'b':>8s} {'SE':>8s} {'t':>8s} {'p':>8s}  {'95% CI':>20s}")
    for var in covariates:
        b = model1.params[var]
        se = model1.bse[var]
        t = model1.tvalues[var]
        p = model1.pvalues[var]
        ci = model1.conf_int().loc[var]
        # standardized beta
        beta = b * (analytic[var].std() / y.std())
        print(f"  {var:<18s} {beta:>8.3f} {b:>8.3f} {se:>8.3f} {t:>8.3f} {p:>8.4f}  [{ci[0]:>8.3f}, {ci[1]:>8.3f}]")

    # Block 2: add SMM-G
    X2 = sm.add_constant(analytic[covariates + [predictor]])
    model2 = sm.OLS(y, X2).fit()
    r2_2 = model2.rsquared
    delta_r2 = r2_2 - r2_1

    # F-change test for ΔR²
    df1_change = 1  # one new predictor
    df2_change = model2.df_resid
    f_change = (delta_r2 / df1_change) / ((1 - r2_2) / df2_change)
    p_change = 1 - stats.f.cdf(f_change, df1_change, df2_change)

    print(f"\n--- Block 2: + SMM-G ---")
    print(f"R² = {r2_2:.4f}, ΔR² = {delta_r2:.4f}")
    print(f"F-change({df1_change}, {df2_change:.0f}) = {f_change:.3f}, p = {p_change:.4f}")
    print(f"Full model F({model2.df_model:.0f}, {model2.df_resid:.0f}) = {model2.fvalue:.3f}, p = {model2.f_pvalue:.4f}")
    print(f"\n{'Predictor':<20s} {'β':>8s} {'b':>8s} {'SE':>8s} {'t':>8s} {'p':>8s}  {'95% CI':>20s}")
    for var in covariates + [predictor]:
        b = model2.params[var]
        se = model2.bse[var]
        t = model2.tvalues[var]
        p = model2.pvalues[var]
        ci = model2.conf_int().loc[var]
        beta = b * (analytic[var].std() / y.std())
        sig = '**' if p < .01 else '*' if p < .05 else ''
        print(f"  {var:<18s} {beta:>8.3f} {b:>8.3f} {se:>8.3f} {t:>8.3f} {p:>8.4f}  [{ci[0]:>8.3f}, {ci[1]:>8.3f}] {sig}")

    return {
        'dv': dv_label,
        'n': n,
        'r2_block1': r2_1,
        'r2_block2': r2_2,
        'delta_r2': delta_r2,
        'f_change': f_change,
        'p_change': p_change,
        'smm_beta': model2.params[predictor] * (analytic[predictor].std() / y.std()),
        'smm_p': model2.pvalues[predictor]
    }


# Run for each hypothesis
# Define reg_dvs once — used by Cell 8 loop, Figure 6 CIs, and Cell 13 briefing
reg_dvs = [
    ('appr_challenge_mean', 'Challenge Appraisal', 'H1'),
    ('appr_threat_mean', 'Threat Appraisal', 'H2'),
    ('appr_control_self_mean', 'Controllable-by-Self', 'H3'),
    ('appr_stressfulness_mean', 'Overall Stressfulness', 'H4'),
]

reg_results = []
for dv, dv_label, hyp in reg_dvs:
    dv_name_full = f'{dv_label} ({hyp})'
    result = hierarchical_regression(df, dv, dv_name_full)
    reg_results.append(result)

# Summary table
print(f"\n{'='*70}")
print("REGRESSION SUMMARY — SMM-G Incremental Contribution")
print(f"{'='*70}")
print(f"{'DV':<30s} {'N':>4s} {'R²(1)':>8s} {'R²(2)':>8s} {'ΔR²':>8s} {'β(SMM)':>8s} {'p(ΔR²)':>8s}")
for r in reg_results:
    sig = '**' if r['p_change'] < .01 else '*' if r['p_change'] < .05 else ''
    print(f"  {r['dv']:<28s} {r['n']:>4d} {r['r2_block1']:>8.3f} {r['r2_block2']:>8.3f} "
          f"{r['delta_r2']:>8.3f} {r['smm_beta']:>8.3f} {r['p_change']:>8.4f} {sig}")

# =============================================================================
# CELL 9: H5 — Repeated-Measures Comparison Across Scenarios
# =============================================================================

print(f"\n{'='*70}")
print("H5: REPEATED-MEASURES ANALYSIS — Scenario Comparisons")
print(f"{'='*70}")

for dim, dim_label in [('threat', 'Threat'), ('control_self', 'Controllable-by-Self')]:
    print(f"\n--- {dim_label} across scenarios ---")

    # Reshape to long format for RM-ANOVA
    long_rows = []
    for _, row in df.iterrows():
        for sc in ['A', 'B', 'C']:
            val = row[f'sam_{sc}_{dim}']
            if pd.notna(val):
                long_rows.append({
                    'subject': row.name,
                    'scenario': sc,
                    dim: val
                })
    long_df = pd.DataFrame(long_rows)

    # Keep only subjects with data for all 3 scenarios
    complete = long_df.groupby('subject').filter(lambda x: len(x) == 3)
    n_complete = complete['subject'].nunique()

    # Descriptives per scenario
    print(f"  N (complete cases) = {n_complete}")
    for sc in ['A', 'B', 'C']:
        vals = complete[complete['scenario'] == sc][dim]
        print(f"  Scenario {sc}: M = {vals.mean():.2f}, SD = {vals.std():.2f}")

    # RM-ANOVA (parametric) with Friedman fallback
    if n_complete >= 3:
        pivot = complete.pivot(index='subject', columns='scenario', values=dim)

        # Parametric: RM-ANOVA
        try:
            aov = pg.rm_anova(data=complete, dv=dim, within='scenario', subject='subject')
            # Column names vary by pingouin version; handle both
            p_col = 'p_unc' if 'p_unc' in aov.columns else 'p-unc'
            eta_col = 'ng2' if 'ng2' in aov.columns else 'np2'
            print(f"\n  RM-ANOVA: F({aov['ddof1'].values[0]}, {aov['ddof2'].values[0]}) = "
                  f"{aov['F'].values[0]:.3f}, p = {aov[p_col].values[0]:.4f}, "
                  f"η²g = {aov[eta_col].values[0]:.3f}")
        except Exception as e:
            print(f"\n  RM-ANOVA error: {e}")

        # Non-parametric: Friedman (report alongside given small N)
        stat, p = stats.friedmanchisquare(pivot['A'], pivot['B'], pivot['C'])
        print(f"  Friedman χ²(2) = {stat:.3f}, p = {p:.4f}")

        # Pairwise Wilcoxon signed-rank tests (Bonferroni-corrected)
        pairs = [('A', 'B'), ('A', 'C'), ('B', 'C')]
        print("\n  Pairwise Wilcoxon signed-rank tests (Bonferroni):")
        for s1, s2 in pairs:
            w_stat, w_p = stats.wilcoxon(pivot[s1], pivot[s2])
            w_p_adj = min(w_p * 3, 1.0)  # Bonferroni for 3 comparisons
            sig = '**' if w_p_adj < .01 else '*' if w_p_adj < .05 else ''
            # Effect size: r = Z / sqrt(N)
            z = stats.norm.ppf(w_p / 2)
            r_eff = abs(z) / np.sqrt(n_complete)
            print(f"    {s1} vs {s2}: W = {w_stat:.1f}, p = {w_p:.4f}, "
                  f"p_adj = {w_p_adj:.4f}, r = {r_eff:.3f} {sig}")
    else:
        print("  Insufficient complete cases for RM-ANOVA.")

# =============================================================================
# CELL 10: Figures (all grayscale, print-safe)
# =============================================================================

# Global grayscale style
plt.rcParams.update({
    'axes.prop_cycle': plt.cycler('color', ['0.2', '0.5', '0.75', '0.9']),
    'axes.facecolor': 'white',
    'figure.facecolor': 'white',
})
GREY_DARK = '0.25'
GREY_MID = '0.50'
GREY_LIGHT = '0.75'
HATCHES = ['///', '...', 'xxx']  # distinguish bars without color

# --- Figure 1: Scatter plots — SMM-G × each DV (H1–H4) ---
fig, axes = plt.subplots(2, 2, figsize=(10, 9))
dvs_for_plot = [
    ('appr_challenge_mean', 'Challenge Appraisal', 'H1'),
    ('appr_threat_mean', 'Threat Appraisal', 'H2'),
    ('appr_control_self_mean', 'Controllable-by-Self', 'H3'),
    ('appr_stressfulness_mean', 'Overall Stressfulness', 'H4'),
]

for ax, (var, label, hyp) in zip(axes.flat, dvs_for_plot):
    valid = df[['smm_total', var]].dropna()
    ax.scatter(valid['smm_total'], valid[var],
               color='white', edgecolor='black', linewidth=0.8, s=55, zorder=3)
    if len(valid) > 2:
        z = np.polyfit(valid['smm_total'], valid[var], 1)
        xline = np.linspace(valid['smm_total'].min(), valid['smm_total'].max(), 100)
        ax.plot(xline, np.polyval(z, xline), color='black', linewidth=1.5,
                linestyle='--', zorder=2)
    r, p = stats.pearsonr(valid['smm_total'], valid[var])
    pstr = f'p = {p:.3f}' if p >= .001 else 'p < .001'
    ax.set_title(f'{hyp}: {label}')
    ax.set_xlabel('SMM-G Score')
    ax.set_ylabel(label)
    ax.annotate(f'r = {r:.2f}, {pstr}', xy=(0.05, 0.92), xycoords='axes fraction',
                fontsize=10, bbox=dict(boxstyle='round,pad=0.3',
                                       facecolor='0.92', edgecolor='0.4', alpha=0.9))

plt.tight_layout()
plt.savefig('fig1_scatter_smm_appraisals.png')
plt.show()
print("Figure 1 saved: fig1_scatter_smm_appraisals.png")


# --- Figure 2: Scenario comparison — Threat & Control-by-Self (H5) ---
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
scenarios = ['A', 'B', 'C']
scenario_labels = ['Balanced\n(5-5, 30-30)', 'Serving for\nthe match', 'Returning vs\nopponent serving']
greys = [GREY_LIGHT, GREY_MID, GREY_DARK]

for ax, dim, title in zip(axes, ['threat', 'control_self'],
                          ['Threat Appraisal', 'Controllable-by-Self']):
    means = [df[f'sam_{s}_{dim}'].mean() for s in scenarios]
    sds = [df[f'sam_{s}_{dim}'].std() for s in scenarios]
    ns = [df[f'sam_{s}_{dim}'].notna().sum() for s in scenarios]
    ses = [sd / np.sqrt(n) for sd, n in zip(sds, ns)]

    bars = ax.bar(scenario_labels, means, yerr=ses, capsize=5,
                  color=greys, edgecolor='black', linewidth=0.8)
    for bar, hatch in zip(bars, HATCHES):
        bar.set_hatch(hatch)
    ax.set_ylabel(f'Mean {title} (1–5)')
    ax.set_title(title)
    ax.set_ylim(0, 5.5)
    ax.axhline(y=3, color='0.6', linestyle=':', linewidth=0.8)

plt.tight_layout()
plt.savefig('fig2_scenario_comparison_h5.png')
plt.show()
print("Figure 2 saved: fig2_scenario_comparison_h5.png")


# --- Figure 3: Correlation heatmap (grayscale diverging) ---
fig, ax = plt.subplots(figsize=(9, 7))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='Greys',
            vmin=-1, vmax=1, square=True, linewidths=0.5,
            cbar_kws={'shrink': 0.8, 'label': 'Pearson r'}, ax=ax,
            annot_kws={'fontsize': 9})
ax.set_title('Intercorrelation Matrix — Study Variables')
plt.tight_layout()
plt.savefig('fig3_correlation_heatmap.png')
plt.show()
print("Figure 3 saved: fig3_correlation_heatmap.png")


# --- Figure 4: SMM-G item-level means (after reverse scoring) ---
smm_item_labels = [
    '1. Neg. & avoid (R)',
    '2. Facilitates learning',
    '3. Depletes health (R)',
    '4. Enhances performance',
    '5. Inhibits learning (R)',
    '6. Improves health',
    '7. Debilitates perf. (R)',
    '8. Pos. & utilize',
]
smm_means = [df[c].mean() for c in smm_cols]
smm_sems = [df[c].std() / np.sqrt(df[c].notna().sum()) for c in smm_cols]

fig, ax = plt.subplots(figsize=(9, 5))
y_pos = np.arange(len(smm_cols))
bars = ax.barh(y_pos, smm_means, xerr=smm_sems, capsize=4,
               color=GREY_LIGHT, edgecolor='black', linewidth=0.7)
# Shade reverse-scored items differently
for i in [0, 2, 4, 6]:
    bars[i].set_facecolor(GREY_MID)
    bars[i].set_hatch('///')
ax.set_yticks(y_pos)
ax.set_yticklabels(smm_item_labels)
ax.set_xlabel('Mean Score (0–4, after reverse scoring)')
ax.set_title('SMM-G Item Means')
ax.set_xlim(0, 4)
ax.axvline(x=2, color='0.6', linestyle=':', linewidth=0.8)
ax.legend([bars[0], bars[1]], ['Reverse-scored (debilitating)', 'Enhancing'],
          loc='upper right', fontsize=9, framealpha=0.9)
ax.invert_yaxis()
plt.tight_layout()
plt.savefig('fig4_smm_item_means.png')
plt.show()
print("Figure 4 saved: fig4_smm_item_means.png")


# --- Figure 5: Full scenario appraisal profiles (all 7 SAM dimensions) ---
fig, ax = plt.subplots(figsize=(12, 6))
dim_labels = ['Challenge', 'Threat', 'Importance', 'Control\n(self)',
              'Control\n(others)', 'Uncontrol-\nlable', 'Stress-\nfulness']
x = np.arange(len(sam_dims))
width = 0.25

for i, (sc, sc_name) in enumerate(zip(['A', 'B', 'C'],
    ['Scenario A: Balanced', 'Scenario B: Serving for match', 'Scenario C: Returning'])):
    means = [df[f'sam_{sc}_{d}'].mean() for d in sam_dims]
    sems = [df[f'sam_{sc}_{d}'].std() / np.sqrt(df[f'sam_{sc}_{d}'].notna().sum())
            for d in sam_dims]
    offset = (i - 1) * width
    bars = ax.bar(x + offset, means, width, yerr=sems, capsize=3,
                  color=greys[i], edgecolor='black', linewidth=0.6, label=sc_name)
    bars_list = list(bars)
    for bar in bars_list:
        bar.set_hatch(HATCHES[i])

ax.set_xticks(x)
ax.set_xticklabels(dim_labels, fontsize=10)
ax.set_ylabel('Mean Appraisal Rating (1–5)')
ax.set_title('Appraisal Profiles Across Competitive Scenarios')
ax.set_ylim(0, 5.8)
ax.axhline(y=3, color='0.6', linestyle=':', linewidth=0.8)
ax.legend(fontsize=9, loc='upper right', framealpha=0.9)
plt.tight_layout()
plt.savefig('fig5_scenario_profiles.png')
plt.show()
print("Figure 5 saved: fig5_scenario_profiles.png")


# --- Figure 6: Regression ΔR² bar chart — SMM-G incremental contribution ---
fig, ax = plt.subplots(figsize=(8, 5))
hyp_labels = [r['dv'].replace(' (', '\n(') for r in reg_results]
delta_r2s = [r['delta_r2'] for r in reg_results]
p_vals = [r['p_change'] for r in reg_results]
bar_colors = [GREY_DARK if p < .05 else GREY_MID if p < .10 else GREY_LIGHT for p in p_vals]

# 95% CI for ΔR² using Olkin & Finn (1995) approximation
ci_lower = []
ci_upper = []
for r, (dv_var, dv_label, hyp) in zip(reg_results, reg_dvs):
    n = r['n']
    df_resid = n - 6  # 5 predictors + intercept
    dR2 = r['delta_r2']
    se_dr2 = np.sqrt((4 * dR2 * (1 - dR2)**2 * df_resid**2) /
                     ((n**2 - 1) * (n + 3)))
    ci_lower.append(max(dR2 - 1.96 * se_dr2, 0))
    ci_upper.append(dR2 + 1.96 * se_dr2)

# Print CI reference table for reporting
print("=== 95% CI for ΔR² (Olkin & Finn, 1995) ===")
print(f"{'Hypothesis':<35s} {'ΔR²':>8s} {'CI Lower':>10s} {'CI Upper':>10s}")
for r, (dv_var, dv_label, hyp), cl, cu in zip(reg_results, reg_dvs, ci_lower, ci_upper):
    print(f"  {hyp}: {dv_label:<28s} {r['delta_r2']:>8.3f} {cl:>10.3f} {cu:>10.3f}")

yerr_lower = [max(dr2 - cl, 0) for dr2, cl in zip(delta_r2s, ci_lower)]
yerr_upper = [max(cu - dr2, 0) for dr2, cu in zip(delta_r2s, ci_upper)]

bars = ax.bar(hyp_labels, delta_r2s,
              color=bar_colors, edgecolor='black', linewidth=0.8, zorder=2)
ax.errorbar(hyp_labels, delta_r2s,
            yerr=[yerr_lower, yerr_upper],
            fmt='none', color='black', capsize=5, linewidth=1.2, capthick=1.2, zorder=3)

for bar, dR2, p, cu in zip(bars, delta_r2s, p_vals, ci_upper):
    pstr = f'p = {p:.3f}' if p >= .001 else 'p < .001'
    ypos = cu + 0.012
    ax.text(bar.get_x() + bar.get_width() / 2, ypos,
            f'ΔR² = {dR2:.3f}\n{pstr}', ha='center', va='bottom', fontsize=9)

ax.set_ylabel('ΔR² (SMM-G increment)')
ax.set_title('Incremental Variance Explained by Stress Mindset (Block 2)')
tallest = max(cu + 0.012 for cu in ci_upper)
ax.set_ylim(0, tallest + 0.15)

from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=GREY_DARK, edgecolor='black', label='p < .05'),
                   Patch(facecolor=GREY_MID, edgecolor='black', label='.05 ≤ p < .10'),
                   Patch(facecolor=GREY_LIGHT, edgecolor='black', label='p ≥ .10')]
ax.legend(handles=legend_elements, fontsize=9, loc='upper right', framealpha=0.9)
plt.tight_layout()
plt.savefig('fig6_delta_r2_smm.png')
plt.show()
print("Figure 6 saved: fig6_delta_r2_smm.png")


# --- Figure 7: Distribution histograms for key variables ---
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
hist_vars = [
    ('smm_total', 'SMM-G Composite', (0, 4)),
    ('appr_challenge_mean', 'Challenge Appraisal', (1, 5)),
    ('appr_threat_mean', 'Threat Appraisal', (1, 5)),
    ('appr_control_self_mean', 'Controllable-by-Self', (1, 5)),
    ('appr_stressfulness_mean', 'Overall Stressfulness', (1, 5)),
    ('age', 'Age (years)', None),
]

for ax, (var, label, xlim) in zip(axes.flat, hist_vars):
    data = df[var].dropna()
    n_bins = min(max(int(np.sqrt(len(data))), 5), 12)
    ax.hist(data, bins=n_bins, color=GREY_LIGHT, edgecolor='black', linewidth=0.7)
    ax.set_title(label, fontsize=11)
    ax.set_ylabel('Frequency')
    if xlim:
        ax.set_xlim(xlim)
    # Add mean line
    ax.axvline(x=data.mean(), color='black', linestyle='--', linewidth=1.2)
    ax.annotate(f'M = {data.mean():.2f}', xy=(data.mean(), ax.get_ylim()[1] * 0.85),
                fontsize=9, ha='left',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='0.5'))

plt.suptitle('Variable Distributions', fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig('fig7_distributions.png')
plt.show()
print("Figure 7 saved: fig7_distributions.png")


# =============================================================================
# CELL 11: Sample Description (for methods section)
# =============================================================================
print(f"\n{'='*70}")
print("SAMPLE DESCRIPTION")
print(f"{'='*70}")
valid_df = df[df['smm_total'].notna()]
print(f"Total valid participants: {len(valid_df)}")
print(f"\nAge: M = {valid_df['age'].mean():.1f}, SD = {valid_df['age'].std():.1f}, "
      f"range = {valid_df['age'].min():.0f}–{valid_df['age'].max():.0f}")
print(f"\nGender:")
print(valid_df['gender'].value_counts().to_string())
print(f"\nCompetitive level:")
print(valid_df['level'].value_counts().to_string())
print(f"\nYears competing:")
print(valid_df['years_competing'].value_counts().to_string())
print(f"\nMatches in last 6 months:")
print(valid_df['matches_6mo'].value_counts().to_string())

# =============================================================================
# CELL 12: Assumption Checks
# =============================================================================
print(f"\n{'='*70}")
print("ASSUMPTION CHECKS")
print(f"{'='*70}")

# Normality (Shapiro-Wilk) for key variables
print("\nShapiro-Wilk normality tests:")
norm_vars = ['smm_total', 'appr_challenge_mean', 'appr_threat_mean',
             'appr_control_self_mean', 'appr_stressfulness_mean']
for var in norm_vars:
    data = df[var].dropna()
    if len(data) >= 3:
        w, p = stats.shapiro(data)
        flag = ' ⚠' if p < .05 else ''
        print(f"  {var:<30s}  W = {w:.3f}, p = {p:.4f}{flag}")

# Multicollinearity check (VIF) for regression predictors
print("\nVariance Inflation Factors (Block 2 model):")
from statsmodels.stats.outliers_influence import variance_inflation_factor
predictors = ['gender_coded', 'level_coded', 'years_coded', 'matches_coded', 'smm_total']
vif_data = df[predictors].dropna()
if len(vif_data) > len(predictors):
    vif_df = pd.DataFrame()
    X = sm.add_constant(vif_data)
    for i, col in enumerate(X.columns):
        if col != 'const':
            vif_val = variance_inflation_factor(X.values, i)
            print(f"  {col:<20s}  VIF = {vif_val:.2f}")


# =============================================================================
# CELL 13: ANALYSIS BRIEFING — Full statistical output for Claude
# =============================================================================
# This cell generates a single text block containing every result needed
# to write the Results, Analysis, and Discussion sections. Copy-paste the
# entire output into a Claude conversation.

briefing = []
B = briefing.append  # shorthand

B("=" * 76)
B("STATISTICAL ANALYSIS BRIEFING")
B("Stress Mindset and Cognitive Appraisal in Competitive Tennis")
B("=" * 76)

# ---- Section 1: Study design recap ----
B("")
B("1. STUDY DESIGN & HYPOTHESES")
B("-" * 40)
B("Design: Cross-sectional online survey (correlational)")
B("Population: Semi-professional and professional French tennis players")
B("IV: Stress mindset (SMM-G composite, 0-4 scale, higher = more enhancing)")
B("DVs: Cognitive appraisals from the SAM (1-5 scale) across 3 match scenarios")
B("")
B("Scenarios:")
B("  A — Balanced: 5-5 in the final set, 30-30 (moderate control, equal stakes)")
B("  B — Serving for the match: player serves at 5-4, 40-30 (high structural control)")
B("  C — Returning: opponent serves for match at 5-4, 30-40 (low structural control)")
B("")
B("Hypotheses:")
B("  H1: Higher SMM-G → higher challenge appraisal (positive association)")
B("  H2: Higher SMM-G → lower threat appraisal (negative association)")
B("  H3: Higher SMM-G → higher controllable-by-self appraisal (positive association)")
B("  H4: Higher SMM-G → lower overall stressfulness (negative association)")
B("  H5: Scenario C produces higher threat and lower control-by-self than A and B")
B("")
B("Analytic approach: Bivariate Pearson correlations + 2-block hierarchical")
B("regression (Block 1: demographics; Block 2: SMM-G), following Copec et al.")
B("(2022). H5 tested via repeated-measures ANOVA and Friedman test with")
B("Bonferroni-corrected Wilcoxon pairwise comparisons.")

# ---- Section 2: Sample ----
B("")
B("2. SAMPLE")
B("-" * 40)
B(f"Raw responses: {n_before}")
n_excluded = n_before - len(valid_df)
B(f"Excluded (failed screening): {n_excluded}")
B(f"Final analytic sample: N = {len(valid_df)}")
B("")
age_data = valid_df['age'].dropna()
B(f"Age: M = {age_data.mean():.1f}, SD = {age_data.std():.1f}, "
  f"range = {age_data.min():.0f}–{age_data.max():.0f}, "
  f"N reporting = {len(age_data)}")
B("")
B("Gender:")
for val, count in valid_df['gender'].value_counts().items():
    pct = count / len(valid_df) * 100
    B(f"  {val}: {count} ({pct:.0f}%)")
B("")
B("Competitive level:")
for val, count in valid_df['level'].value_counts().items():
    pct = count / len(valid_df) * 100
    B(f"  {val}: {count} ({pct:.0f}%)")
B("")
B("Years competing at semi-pro/pro level:")
for val, count in valid_df['years_competing'].value_counts().items():
    pct = count / len(valid_df) * 100
    B(f"  {val}: {count} ({pct:.0f}%)")
B("")
B("Matches in last 6 months:")
for val, count in valid_df['matches_6mo'].value_counts().items():
    pct = count / len(valid_df) * 100
    B(f"  {val}: {count} ({pct:.0f}%)")

# ---- Section 3: Reliability ----
B("")
B("3. SCALE RELIABILITY")
B("-" * 40)
B(f"SMM-G (8 items, 0-4 scale after reverse scoring items 1, 3, 5, 7)")
B(f"Cronbach's alpha = {alpha_result[0]:.3f}  "
  f"(95% CI: [{alpha_result[1][0]:.3f}, {alpha_result[1][1]:.3f}])")
B(f"N = {len(smm_data)}")
B("")
B("Corrected item-total correlations:")
for c in smm_cols:
    other = [x for x in smm_cols if x != c]
    total_other = smm_data[other].mean(axis=1)
    r = smm_data[c].corr(total_other)
    rev = " (R)" if c in reverse_items else ""
    B(f"  {c}{rev}: r_it = {r:.3f}")

# ---- Section 4: Descriptive statistics ----
B("")
B("4. DESCRIPTIVE STATISTICS")
B("-" * 40)
B(f"{'Variable':<30s} {'N':>4s} {'M':>7s} {'SD':>7s} {'Min':>7s} {'Max':>7s} {'Skew':>7s} {'Kurt':>7s}")
for _, row in desc_df.iterrows():
    B(f"  {row['Variable']:<28s} {int(row['N']):>4d} {row['M']:>7.2f} {row['SD']:>7.2f} "
      f"{row['Min']:>7.2f} {row['Max']:>7.2f} {row['Skew']:>7.2f} {row['Kurt']:>7.2f}")
B("")
B("Note: SMM-G scored 0-4 (0 = strongly stress-is-debilitating, 4 = strongly")
B("stress-is-enhancing). SAM appraisal items scored 1-5 (1 = Not at all,")
B("5 = A great amount). Challenge, threat, control-by-self, and stressfulness")
B("values above are means across the three scenarios.")

# ---- Section 5: Intercorrelation matrix ----
B("")
B("5. INTERCORRELATION MATRIX")
B("-" * 40)

# Build matrix with significance stars
corr_sig_data = df[corr_vars].dropna()
n_corr = len(corr_sig_data)
B(f"N = {n_corr}")
B("")

# Header
header = f"{'':>16s}"
for cl in corr_labels:
    header += f" {cl[:10]:>10s}"
B(header)

for i, (var_i, lab_i) in enumerate(zip(corr_vars, corr_labels)):
    row_str = f"  {lab_i:<14s}"
    for j, (var_j, lab_j) in enumerate(zip(corr_vars, corr_labels)):
        if j > i:
            row_str += f" {'':>10s}"
        elif i == j:
            row_str += f" {'—':>10s}"
        else:
            r, p = stats.pearsonr(corr_sig_data[var_i], corr_sig_data[var_j])
            sig = '**' if p < .01 else '*' if p < .05 else ''
            row_str += f" {r:>7.3f}{sig:>3s}"
    B(row_str)

B("")
B("* p < .05, ** p < .01")

# ---- Section 6: Bivariate correlations for H1-H4 ----
B("")
B("6. BIVARIATE CORRELATIONS — SMM-G × APPRAISAL DVs (H1–H4)")
B("-" * 40)
for label, var in h_dvs.items():
    valid = df[['smm_total', var]].dropna()
    r, p = stats.pearsonr(valid['smm_total'], valid[var])
    n = len(valid)
    sig = '**' if p < .01 else '*' if p < .05 else ''
    direction = "as predicted" if (
        ('H1' in label and r > 0) or ('H2' in label and r < 0) or
        ('H3' in label and r > 0) or ('H4' in label and r < 0)
    ) else "opposite to prediction" if r != 0 else "null"
    B(f"  {label}: r({n-2}) = {r:.3f}, p = {p:.4f} {sig}  [{direction}]")

# ---- Section 7: Hierarchical regression results ----
B("")
B("7. HIERARCHICAL REGRESSION RESULTS (H1–H4)")
B("-" * 40)
B("Model structure: Block 1 = gender, competitive level, years competing,")
B("match frequency. Block 2 = SMM-G score.")
B("")

# Re-run regressions and capture full detail for briefing
covariates = ['gender_coded', 'level_coded', 'years_coded', 'matches_coded']
predictor = 'smm_total'
# reg_dvs already defined in Cell 8

for dv_var, dv_label, hyp in reg_dvs:
    analytic = df[[dv_var] + covariates + [predictor]].dropna()
    y = analytic[dv_var]
    n = len(analytic)

    B(f"--- {hyp}: {dv_label} (N = {n}) ---")

    X1 = sm.add_constant(analytic[covariates])
    m1 = sm.OLS(y, X1).fit()
    X2 = sm.add_constant(analytic[covariates + [predictor]])
    m2 = sm.OLS(y, X2).fit()

    r2_1 = m1.rsquared
    r2_2 = m2.rsquared
    dR2 = r2_2 - r2_1
    f_chg = (dR2 / 1) / ((1 - r2_2) / m2.df_resid)
    p_chg = 1 - stats.f.cdf(f_chg, 1, m2.df_resid)

    B(f"  Block 1 — R² = {r2_1:.4f}, F({m1.df_model:.0f}, {m1.df_resid:.0f}) = "
      f"{m1.fvalue:.3f}, p = {m1.f_pvalue:.4f}")
    B(f"  Block 2 — R² = {r2_2:.4f}, ΔR² = {dR2:.4f}, "
      f"F-change(1, {m2.df_resid:.0f}) = {f_chg:.3f}, p = {p_chg:.4f}")
    B(f"  Full model F({m2.df_model:.0f}, {m2.df_resid:.0f}) = "
      f"{m2.fvalue:.3f}, p = {m2.f_pvalue:.4f}")
    B("")
    B(f"  {'Predictor':<18s} {'β':>8s} {'b':>8s} {'SE':>8s} {'t':>8s} {'p':>8s}  {'95% CI':>22s}")

    for var in covariates + [predictor]:
        b = m2.params[var]
        se = m2.bse[var]
        t = m2.tvalues[var]
        p = m2.pvalues[var]
        ci = m2.conf_int().loc[var]
        beta = b * (analytic[var].std() / y.std())
        sig = '**' if p < .01 else '*' if p < .05 else '†' if p < .10 else ''
        B(f"  {var:<18s} {beta:>8.3f} {b:>8.3f} {se:>8.3f} {t:>8.3f} {p:>8.4f}  "
          f"[{ci[0]:>8.3f}, {ci[1]:>8.3f}] {sig}")
    B("")

B("Summary of SMM-G incremental contribution:")
B(f"  {'DV':<30s} {'ΔR²':>8s} {'β(SMM)':>8s} {'p(ΔR²)':>8s}")
for r in reg_results:
    sig = '**' if r['p_change'] < .01 else '*' if r['p_change'] < .05 else '†' if r['p_change'] < .10 else ''
    B(f"  {r['dv']:<30s} {r['delta_r2']:>8.3f} {r['smm_beta']:>8.3f} {r['p_change']:>8.4f} {sig}")

# ---- Section 8: H5 repeated-measures results ----
B("")
B("8. REPEATED-MEASURES ANALYSIS — SCENARIO COMPARISONS (H5)")
B("-" * 40)
B("Prediction: Scenario C (returning while opponent serves for match)")
B("produces higher threat and lower controllable-by-self than A and B.")
B("")

for dim, dim_label in [('threat', 'Threat'), ('control_self', 'Controllable-by-Self')]:
    B(f"--- {dim_label} across scenarios ---")

    long_rows = []
    for _, row in df.iterrows():
        for sc in ['A', 'B', 'C']:
            val = row[f'sam_{sc}_{dim}']
            if pd.notna(val):
                long_rows.append({'subject': row.name, 'scenario': sc, dim: val})
    long_df = pd.DataFrame(long_rows)
    complete = long_df.groupby('subject').filter(lambda x: len(x) == 3)
    n_complete = complete['subject'].nunique()
    pivot = complete.pivot(index='subject', columns='scenario', values=dim)

    B(f"  N (complete cases) = {n_complete}")
    for sc in ['A', 'B', 'C']:
        vals = complete[complete['scenario'] == sc][dim]
        B(f"  Scenario {sc}: M = {vals.mean():.2f}, SD = {vals.std():.2f}")
    B("")

    # RM-ANOVA
    try:
        aov = pg.rm_anova(data=complete, dv=dim, within='scenario', subject='subject')
        p_col = 'p_unc' if 'p_unc' in aov.columns else 'p-unc'
        eta_col = 'ng2' if 'ng2' in aov.columns else 'np2'
        B(f"  RM-ANOVA: F({aov['ddof1'].values[0]}, {aov['ddof2'].values[0]}) = "
          f"{aov['F'].values[0]:.3f}, p = {aov[p_col].values[0]:.4f}, "
          f"eta-squared-g = {aov[eta_col].values[0]:.3f}")
    except Exception as e:
        B(f"  RM-ANOVA error: {e}")

    # Friedman
    stat, p = stats.friedmanchisquare(pivot['A'], pivot['B'], pivot['C'])
    B(f"  Friedman chi2(2) = {stat:.3f}, p = {p:.4f}")
    B("")

    # Pairwise
    B(f"  Pairwise Wilcoxon signed-rank tests (Bonferroni-corrected, k=3):")
    for s1, s2 in [('A', 'B'), ('A', 'C'), ('B', 'C')]:
        w_stat, w_p = stats.wilcoxon(pivot[s1], pivot[s2])
        w_p_adj = min(w_p * 3, 1.0)
        z = stats.norm.ppf(w_p / 2)
        r_eff = abs(z) / np.sqrt(n_complete)
        sig = '**' if w_p_adj < .01 else '*' if w_p_adj < .05 else '†' if w_p_adj < .10 else ''
        sc_names = {'A': 'Balanced', 'B': 'Serving', 'C': 'Returning'}
        B(f"    {sc_names[s1]} vs {sc_names[s2]}: W = {w_stat:.1f}, "
          f"p = {w_p:.4f}, p_adj = {w_p_adj:.4f}, r = {r_eff:.3f} {sig}")
    B("")

# Also report all 7 SAM dimensions by scenario for full context
B("  Full appraisal profile by scenario (all 7 SAM dimensions):")
B(f"  {'Dimension':<22s} {'Sc.A M(SD)':>14s} {'Sc.B M(SD)':>14s} {'Sc.C M(SD)':>14s}")
for dim in sam_dims:
    row_str = f"  {dim:<22s}"
    for sc in ['A', 'B', 'C']:
        vals = df[f'sam_{sc}_{dim}'].dropna()
        row_str += f"  {vals.mean():>5.2f} ({vals.std():.2f})"
    B(row_str)

# ---- Section 9: Assumption checks ----
B("")
B("9. ASSUMPTION CHECKS")
B("-" * 40)
B("")
B("Normality (Shapiro-Wilk):")
for var in norm_vars:
    data = df[var].dropna()
    if len(data) >= 3:
        w, p = stats.shapiro(data)
        flag = ' VIOLATED' if p < .05 else ' OK'
        B(f"  {var:<30s}  W = {w:.3f}, p = {p:.4f}{flag}")

B("")
B("Variance Inflation Factors (full regression model):")
if len(vif_data) > len(predictors):
    X = sm.add_constant(vif_data)
    for i, col in enumerate(X.columns):
        if col != 'const':
            vif_val = variance_inflation_factor(X.values, i)
            flag = ' ⚠ HIGH' if vif_val > 5 else ''
            B(f"  {col:<20s}  VIF = {vif_val:.2f}{flag}")
B("")
B("Interpretation: VIF < 5 = acceptable; VIF > 10 = severe multicollinearity.")

# ---- Section 10: Key observations ----
B("")
B("10. KEY OBSERVATIONS FOR DISCUSSION")
B("-" * 40)
B("")

# Determine which hypotheses are supported
for r in reg_results:
    if r['p_change'] < .05:
        B(f"  {r['dv']}: SMM-G SIGNIFICANT predictor (dR2 = {r['delta_r2']:.3f}, p = {r['p_change']:.4f})")
    elif r['p_change'] < .10:
        B(f"  {r['dv']}: SMM-G MARGINAL predictor (dR2 = {r['delta_r2']:.3f}, p = {r['p_change']:.4f})")
    else:
        B(f"  {r['dv']}: SMM-G NOT significant (dR2 = {r['delta_r2']:.3f}, p = {r['p_change']:.4f})")

B("")
B("H5 scenario differences:")
for dim, dim_label in [('threat', 'Threat'), ('control_self', 'Control-by-self')]:
    means = {sc: df[f'sam_{sc}_{dim}'].mean() for sc in ['A', 'B', 'C']}
    highest = max(means, key=means.get)
    lowest = min(means, key=means.get)
    B(f"  {dim_label}: Highest in Scenario {highest} (M={means[highest]:.2f}), "
      f"Lowest in Scenario {lowest} (M={means[lowest]:.2f})")

B("")
B("Power considerations:")
B(f"  Current N = {len(valid_df)}. With this sample size, only large effects")
B(f"  (f² ≈ 0.35+) are detectable at alpha = .05 with 80% power in a")
B(f"  5-predictor regression. Medium effects (f² ≈ 0.15) require N ≈ 85.")
B(f"  Interpret non-significant H1–H4 results with caution — effect sizes")
B(f"  (ΔR² values) may be more informative than p-values at this N.")

B("")
B("Methodological notes for discussion:")
B("  - Scenario B (serving for match) confounds high structural control with")
B("    maximum closing pressure, complicating clean threat interpretation")
B("  - Challenge-threat correlation in this sample should be compared to")
B("    Peacock & Wong's finding of orthogonality (mean r ~ .22)")
B("  - SMM-G reliability (alpha above) compares favorably to Crum et al.'s")
B("    original validation (alpha = .86)")

# ---- Section 11: Performance item ----
B("")
B("11. SUPPLEMENTARY — PERFORMANCE IMPACT ITEM")
B("-" * 40)
perf_data = df['perf_impact'].dropna()
B(f"  N = {len(perf_data)}, M = {perf_data.mean():.2f}, SD = {perf_data.std():.2f}")
B(f"  Scale: 1 = Very harmful, 6 = Very helpful")
B(f"  NOTE: This item uses a 6-point scale in the exported data. The methodology")
B(f"  section describes a 5-point scale. Verify whether this is intentional or a")
B(f"  Forms configuration error before including in the paper.")
r_perf, p_perf = stats.pearsonr(
    df[['smm_total', 'perf_impact']].dropna()['smm_total'],
    df[['smm_total', 'perf_impact']].dropna()['perf_impact']
)
B(f"  Correlation with SMM-G: r = {r_perf:.3f}, p = {p_perf:.4f}")

B("")
B("=" * 76)
B("END OF BRIEFING")
B("=" * 76)

# Print and save
briefing_text = "\n".join(briefing)
print("\n" + briefing_text)

with open('analysis_briefing.txt', 'w') as f:
    f.write(briefing_text)
print("\nBriefing saved to: analysis_briefing.txt")

print("\n=== Analysis complete. ===")

# =============================================================================
# CELL 14: APPENDIX TABLES — Publication-ready tables for pasting into paper
# =============================================================================
# Generates a single .xlsx workbook with one sheet per appendix table.
# Each table covers one section of the analysis briefing (Sections 2–9).
 
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
from openpyxl.utils import get_column_letter
 
wb = Workbook()
 
# Styling helpers
HEADER_FONT = Font(bold=True, size=10, name='Calibri')
BODY_FONT = Font(size=10, name='Calibri')
ITALIC_FONT = Font(size=10, name='Calibri', italic=True)
NOTE_FONT = Font(size=9, name='Calibri', italic=True)
THIN_BORDER = Border(
    bottom=Side(style='thin')
)
CENTER = Alignment(horizontal='center', vertical='center')
LEFT = Alignment(horizontal='left', vertical='center')
 
def style_header_row(ws, row, ncols):
    for col in range(1, ncols + 1):
        cell = ws.cell(row=row, column=col)
        cell.font = HEADER_FONT
        cell.alignment = CENTER
        cell.border = THIN_BORDER
 
def style_body(ws, start_row, end_row, ncols):
    for row in range(start_row, end_row + 1):
        for col in range(1, ncols + 1):
            cell = ws.cell(row=row, column=col)
            cell.font = BODY_FONT
            if col == 1:
                cell.alignment = LEFT
            else:
                cell.alignment = CENTER
 
def auto_width(ws, ncols, min_width=10):
    for col in range(1, ncols + 1):
        max_len = 0
        for row in ws.iter_rows(min_col=col, max_col=col):
            for cell in row:
                if cell.value:
                    max_len = max(max_len, len(str(cell.value)))
        ws.column_dimensions[get_column_letter(col)].width = max(max_len + 3, min_width)
 
# =========================================================
# TABLE A1: Sample Characteristics (Section 2)
# =========================================================
ws = wb.active
ws.title = 'A1 Sample'
 
ws.append(['Table A1. Sample Characteristics'])
ws.cell(row=1, column=1).font = Font(bold=True, size=11, name='Calibri')
ws.append([])
 
# Age
age_data = valid_df['age'].dropna()
ws.append(['Variable', 'N', 'M', 'SD', 'Min', 'Max'])
style_header_row(ws, ws.max_row, 6)
ws.append(['Age (years)', len(age_data), f'{age_data.mean():.1f}',
           f'{age_data.std():.1f}', f'{age_data.min():.0f}', f'{age_data.max():.0f}'])
ws.append([])
 
# Categorical demographics
cat_demos = [
    ('Gender', 'gender'),
    ('Competitive Level', 'level'),
    ('Years Competing', 'years_competing'),
    ('Matches (Last 6 mo.)', 'matches_6mo'),
]
for demo_label, demo_var in cat_demos:
    ws.append([demo_label, 'n', '%'])
    style_header_row(ws, ws.max_row, 3)
    for val, count in valid_df[demo_var].value_counts().items():
        pct = count / len(valid_df) * 100
        ws.append([f'  {val}', count, f'{pct:.1f}'])
    ws.append([])
 
ws.append([f'Note. N = {len(valid_df)}. Screening excluded {n_before - len(valid_df)} '
           f'of {n_before} raw responses.'])
ws.cell(row=ws.max_row, column=1).font = NOTE_FONT
auto_width(ws, 6)
 
# =========================================================
# TABLE A2: Scale Reliability (Section 3)
# =========================================================
ws = wb.create_sheet('A2 Reliability')
 
ws.append(['Table A2. SMM-G Internal Consistency and Item-Total Correlations'])
ws.cell(row=1, column=1).font = Font(bold=True, size=11, name='Calibri')
ws.append([])
ws.append([f"Cronbach's α = {alpha_result[0]:.3f}  "
           f"(95% CI [{alpha_result[1][0]:.3f}, {alpha_result[1][1]:.3f}]), "
           f"N = {len(smm_data)}, k = {len(smm_cols)}"])
ws.append([])
 
ws.append(['Item', 'M', 'SD', 'r_it', 'Scoring'])
style_header_row(ws, ws.max_row, 5)
 
smm_full_labels = [
    'The effects of stress are negative and should be avoided',
    'Experiencing stress facilitates my learning and growth',
    'Experiencing stress depletes my health and vitality',
    'Experiencing stress enhances my performance and productivity',
    'Experiencing stress inhibits my learning and growth',
    'Experiencing stress improves my health and vitality',
    'Experiencing stress debilitates my performance and productivity',
    'The effects of stress are positive and should be utilized',
]
 
for c, full_label in zip(smm_cols, smm_full_labels):
    other = [x for x in smm_cols if x != c]
    total_other = smm_data[other].mean(axis=1)
    r_it = smm_data[c].corr(total_other)
    scoring = 'R' if c in reverse_items else 'E'
    ws.append([full_label,
               f'{df[c].mean():.2f}', f'{df[c].std():.2f}',
               f'{r_it:.3f}', scoring])
 
ws.append([])
ws.append(['Note. R = reverse-scored (debilitating); E = enhancing. '
           'All items scored 0–4 after reverse scoring. r_it = corrected item-total correlation.'])
ws.cell(row=ws.max_row, column=1).font = NOTE_FONT
auto_width(ws, 5)
 
# =========================================================
# TABLE A3: Descriptive Statistics (Section 4)
# =========================================================
ws = wb.create_sheet('A3 Descriptives')
 
ws.append(['Table A3. Descriptive Statistics for Study Variables'])
ws.cell(row=1, column=1).font = Font(bold=True, size=11, name='Calibri')
ws.append([])
 
ws.append(['Variable', 'N', 'M', 'SD', 'Min', 'Max', 'Skewness', 'Kurtosis'])
style_header_row(ws, ws.max_row, 8)
 
for _, row in desc_df.iterrows():
    ws.append([row['Variable'], int(row['N']),
               f"{row['M']:.2f}", f"{row['SD']:.2f}",
               f"{row['Min']:.2f}", f"{row['Max']:.2f}",
               f"{row['Skew']:.2f}", f"{row['Kurt']:.2f}"])
 
ws.append([])
ws.append(['Note. SMM-G scored 0–4 (higher = more stress-is-enhancing). '
           'Appraisal items scored 1–5 (SAM scale). '
           'Appraisal values are means across three scenarios.'])
ws.cell(row=ws.max_row, column=1).font = NOTE_FONT
auto_width(ws, 8)
 
# =========================================================
# TABLE A4: Intercorrelation Matrix (Section 5)
# =========================================================
ws = wb.create_sheet('A4 Correlations')
 
ws.append(['Table A4. Intercorrelation Matrix'])
ws.cell(row=1, column=1).font = Font(bold=True, size=11, name='Calibri')
ws.append([])
 
# Header row: blank + numbered labels
ws.append(['Variable'] + [f'{i+1}' for i in range(len(corr_labels))])
style_header_row(ws, ws.max_row, len(corr_labels) + 1)
 
corr_sig_data = df[corr_vars].dropna()
 
for i, (var_i, lab_i) in enumerate(zip(corr_vars, corr_labels)):
    row_data = [f'{i+1}. {lab_i}']
    for j, var_j in enumerate(corr_vars):
        if j > i:
            row_data.append('')
        elif i == j:
            row_data.append('—')
        else:
            r, p = stats.pearsonr(corr_sig_data[var_i], corr_sig_data[var_j])
            sig = '**' if p < .01 else '*' if p < .05 else ''
            row_data.append(f'{r:.3f}{sig}')
    ws.append(row_data)
 
ws.append([])
ws.append([f'Note. N = {len(corr_sig_data)}. * p < .05, ** p < .01.'])
ws.cell(row=ws.max_row, column=1).font = NOTE_FONT
auto_width(ws, len(corr_labels) + 1)
 
# =========================================================
# TABLE A5: Bivariate Correlations — H1–H4 (Section 6)
# =========================================================
ws = wb.create_sheet('A5 Bivariate H1-H4')
 
ws.append(['Table A5. Bivariate Correlations Between SMM-G and Appraisal Outcomes'])
ws.cell(row=1, column=1).font = Font(bold=True, size=11, name='Calibri')
ws.append([])
 
ws.append(['Hypothesis', 'DV', 'r', 'p', 'df', 'Direction'])
style_header_row(ws, ws.max_row, 6)
 
for label, var in h_dvs.items():
    valid = df[['smm_total', var]].dropna()
    r, p = stats.pearsonr(valid['smm_total'], valid[var])
    n = len(valid)
    hyp = label[:2]
    dv_name = label[3:]
    predicted = (('H1' in label and r > 0) or ('H2' in label and r < 0) or
                 ('H3' in label and r > 0) or ('H4' in label and r < 0))
    direction = 'As predicted' if predicted else 'Opposite'
    sig = '**' if p < .01 else '*' if p < .05 else ''
    ws.append([hyp, dv_name, f'{r:.3f}{sig}', f'{p:.4f}', n - 2, direction])
 
ws.append([])
ws.append(['Note. * p < .05, ** p < .01. df = N − 2.'])
ws.cell(row=ws.max_row, column=1).font = NOTE_FONT
auto_width(ws, 6)
 
# =========================================================
# TABLE A6: Hierarchical Regression Results (Section 7)
# =========================================================
ws = wb.create_sheet('A6 Regression')
 
ws.append(['Table A6. Hierarchical Regression: SMM-G Predicting Appraisal Outcomes'])
ws.cell(row=1, column=1).font = Font(bold=True, size=11, name='Calibri')
ws.append([])
 
covariates = ['gender_coded', 'level_coded', 'years_coded', 'matches_coded']
predictor_var = 'smm_total'
cov_labels = {'gender_coded': 'Gender', 'level_coded': 'Competitive level',
              'years_coded': 'Years competing', 'matches_coded': 'Match frequency',
              'smm_total': 'SMM-G'}
 
for dv_var, dv_label, hyp in reg_dvs:
    analytic = df[[dv_var] + covariates + [predictor_var]].dropna()
    y = analytic[dv_var]
    n = len(analytic)
 
    X1 = sm.add_constant(analytic[covariates])
    m1 = sm.OLS(y, X1).fit()
    X2 = sm.add_constant(analytic[covariates + [predictor_var]])
    m2 = sm.OLS(y, X2).fit()
 
    r2_1 = m1.rsquared
    r2_2 = m2.rsquared
    dR2 = r2_2 - r2_1
    f_chg = (dR2 / 1) / ((1 - r2_2) / m2.df_resid)
    p_chg = 1 - stats.f.cdf(f_chg, 1, m2.df_resid)
 
    ws.append([f'{hyp}: {dv_label} (N = {n})'])
    ws.cell(row=ws.max_row, column=1).font = Font(bold=True, size=10, name='Calibri')
 
    ws.append(['Predictor', 'β', 'b', 'SE', 't', 'p', '95% CI'])
    style_header_row(ws, ws.max_row, 7)
 
    # Block 1 summary
    ws.append([f'Block 1: R² = {r2_1:.3f}, F({m1.df_model:.0f}, {m1.df_resid:.0f}) = '
               f'{m1.fvalue:.3f}, p = {m1.f_pvalue:.4f}'])
    ws.cell(row=ws.max_row, column=1).font = ITALIC_FONT
 
    for var in covariates:
        b = m1.params[var]
        se = m1.bse[var]
        t_val = m1.tvalues[var]
        p_val = m1.pvalues[var]
        ci = m1.conf_int().loc[var]
        beta = b * (analytic[var].std() / y.std())
        sig = '**' if p_val < .01 else '*' if p_val < .05 else ''
        ws.append([f'  {cov_labels[var]}', f'{beta:.3f}', f'{b:.3f}',
                   f'{se:.3f}', f'{t_val:.3f}', f'{p_val:.4f}{sig}',
                   f'[{ci[0]:.3f}, {ci[1]:.3f}]'])
 
    # Block 2 summary
    sig_chg = '**' if p_chg < .01 else '*' if p_chg < .05 else ''
    ws.append([f'Block 2: R² = {r2_2:.3f}, ΔR² = {dR2:.3f}{sig_chg}, '
               f'F-change(1, {m2.df_resid:.0f}) = {f_chg:.3f}, p = {p_chg:.4f}'])
    ws.cell(row=ws.max_row, column=1).font = ITALIC_FONT
 
    for var in covariates + [predictor_var]:
        b = m2.params[var]
        se = m2.bse[var]
        t_val = m2.tvalues[var]
        p_val = m2.pvalues[var]
        ci = m2.conf_int().loc[var]
        beta = b * (analytic[var].std() / y.std())
        sig = '**' if p_val < .01 else '*' if p_val < .05 else ''
        ws.append([f'  {cov_labels[var]}', f'{beta:.3f}', f'{b:.3f}',
                   f'{se:.3f}', f'{t_val:.3f}', f'{p_val:.4f}{sig}',
                   f'[{ci[0]:.3f}, {ci[1]:.3f}]'])
 
    ws.append([])
 
# Summary sub-table
ws.append(['Summary: SMM-G Incremental Contribution'])
ws.cell(row=ws.max_row, column=1).font = Font(bold=True, size=10, name='Calibri')
ws.append(['DV', 'N', 'R²(Block 1)', 'R²(Block 2)', 'ΔR²', 'β(SMM-G)', 'p(ΔR²)'])
style_header_row(ws, ws.max_row, 7)
for r in reg_results:
    sig = '**' if r['p_change'] < .01 else '*' if r['p_change'] < .05 else ''
    ws.append([r['dv'], r['n'], f"{r['r2_block1']:.3f}", f"{r['r2_block2']:.3f}",
               f"{r['delta_r2']:.3f}{sig}", f"{r['smm_beta']:.3f}",
               f"{r['p_change']:.4f}"])
 
ws.append([])
ws.append(['Note. * p < .05, ** p < .01. β = standardized coefficient. '
           'Block 1 = gender, competitive level, years competing, match frequency. '
           'Block 2 adds SMM-G.'])
ws.cell(row=ws.max_row, column=1).font = NOTE_FONT
auto_width(ws, 7)
 
# =========================================================
# TABLE A7: Repeated-Measures Results (Section 8)
# =========================================================
ws = wb.create_sheet('A7 Repeated-Measures')
 
ws.append(['Table A7. Repeated-Measures Comparisons Across Scenarios (H5)'])
ws.cell(row=1, column=1).font = Font(bold=True, size=11, name='Calibri')
ws.append([])
 
sc_names_full = {'A': 'A (Balanced)', 'B': 'B (Serving)', 'C': 'C (Returning)'}
 
for dim, dim_label in [('threat', 'Threat Appraisal'), ('control_self', 'Controllable-by-Self')]:
    ws.append([dim_label])
    ws.cell(row=ws.max_row, column=1).font = Font(bold=True, size=10, name='Calibri')
 
    # Descriptives per scenario
    ws.append(['Scenario', 'M', 'SD', 'N'])
    style_header_row(ws, ws.max_row, 4)
 
    long_rows = []
    for _, row in df.iterrows():
        for sc in ['A', 'B', 'C']:
            val = row[f'sam_{sc}_{dim}']
            if pd.notna(val):
                long_rows.append({'subject': row.name, 'scenario': sc, dim: val})
    long_df = pd.DataFrame(long_rows)
    complete = long_df.groupby('subject').filter(lambda x: len(x) == 3)
    n_complete = complete['subject'].nunique()
    pivot = complete.pivot(index='subject', columns='scenario', values=dim)
 
    for sc in ['A', 'B', 'C']:
        vals = complete[complete['scenario'] == sc][dim]
        ws.append([sc_names_full[sc], f'{vals.mean():.2f}', f'{vals.std():.2f}', len(vals)])
 
    ws.append([])
 
    # Omnibus tests
    ws.append(['Omnibus Test', 'Statistic', 'df', 'p'])
    style_header_row(ws, ws.max_row, 4)
 
    try:
        aov = pg.rm_anova(data=complete, dv=dim, within='scenario', subject='subject')
        p_col = 'p_unc' if 'p_unc' in aov.columns else 'p-unc'
        eta_col = 'ng2' if 'ng2' in aov.columns else 'np2'
        ws.append([f'RM-ANOVA (η²g = {aov[eta_col].values[0]:.3f})',
                   f"F = {aov['F'].values[0]:.3f}",
                   f"({aov['ddof1'].values[0]}, {aov['ddof2'].values[0]})",
                   f"{aov[p_col].values[0]:.4f}"])
    except:
        pass
 
    fr_stat, fr_p = stats.friedmanchisquare(pivot['A'], pivot['B'], pivot['C'])
    ws.append([f'Friedman', f'χ² = {fr_stat:.3f}', '(2)', f'{fr_p:.4f}'])
    ws.append([])
 
    # Pairwise comparisons
    ws.append(['Comparison', 'W', 'p', 'p_adj (Bonf.)', 'r'])
    style_header_row(ws, ws.max_row, 5)
 
    for s1, s2 in [('A', 'B'), ('A', 'C'), ('B', 'C')]:
        w_stat, w_p = stats.wilcoxon(pivot[s1], pivot[s2])
        w_p_adj = min(w_p * 3, 1.0)
        z = stats.norm.ppf(w_p / 2)
        r_eff = abs(z) / np.sqrt(n_complete)
        sig = '**' if w_p_adj < .01 else '*' if w_p_adj < .05 else ''
        ws.append([f'{sc_names_full[s1]} vs {sc_names_full[s2]}',
                   f'{w_stat:.1f}', f'{w_p:.4f}',
                   f'{w_p_adj:.4f}{sig}', f'{r_eff:.3f}'])
 
    ws.append([])
 
# Full appraisal profile
ws.append(['Full Appraisal Profile by Scenario'])
ws.cell(row=ws.max_row, column=1).font = Font(bold=True, size=10, name='Calibri')
ws.append(['Dimension', 'Sc. A M (SD)', 'Sc. B M (SD)', 'Sc. C M (SD)'])
style_header_row(ws, ws.max_row, 4)
 
dim_display = {'challenge': 'Challenge', 'threat': 'Threat', 'importance': 'Importance',
               'control_self': 'Control (self)', 'control_others': 'Control (others)',
               'uncontrollable': 'Uncontrollable', 'stressfulness': 'Stressfulness'}
for dim in sam_dims:
    row_data = [dim_display.get(dim, dim)]
    for sc in ['A', 'B', 'C']:
        vals = df[f'sam_{sc}_{dim}'].dropna()
        row_data.append(f'{vals.mean():.2f} ({vals.std():.2f})')
    ws.append(row_data)
 
ws.append([])
ws.append([f'Note. N = {n_complete} (complete cases). '
           'Pairwise tests are Wilcoxon signed-rank, Bonferroni-corrected (k = 3). '
           '* p < .05, ** p < .01.'])
ws.cell(row=ws.max_row, column=1).font = NOTE_FONT
auto_width(ws, 5)
 
# =========================================================
# TABLE A8: Assumption Checks (Section 9)
# =========================================================
ws = wb.create_sheet('A8 Assumptions')
 
ws.append(['Table A8. Assumption Checks'])
ws.cell(row=1, column=1).font = Font(bold=True, size=11, name='Calibri')
ws.append([])
 
# Normality
ws.append(['Shapiro-Wilk Normality Tests'])
ws.cell(row=ws.max_row, column=1).font = Font(bold=True, size=10, name='Calibri')
ws.append(['Variable', 'W', 'p', 'Verdict'])
style_header_row(ws, ws.max_row, 4)
 
for var in norm_vars:
    data = df[var].dropna()
    if len(data) >= 3:
        w, p = stats.shapiro(data)
        verdict = 'Violated' if p < .05 else 'OK'
        ws.append([var, f'{w:.3f}', f'{p:.4f}', verdict])
 
ws.append([])
 
# VIF
ws.append(['Variance Inflation Factors (Block 2 Model)'])
ws.cell(row=ws.max_row, column=1).font = Font(bold=True, size=10, name='Calibri')
ws.append(['Predictor', 'VIF', 'Verdict'])
style_header_row(ws, ws.max_row, 3)
 
predictors = ['gender_coded', 'level_coded', 'years_coded', 'matches_coded', 'smm_total']
vif_data = df[predictors].dropna()
if len(vif_data) > len(predictors):
    X = sm.add_constant(vif_data)
    for i, col in enumerate(X.columns):
        if col != 'const':
            vif_val = variance_inflation_factor(X.values, i)
            verdict = 'High' if vif_val > 5 else 'OK'
            ws.append([cov_labels.get(col, col), f'{vif_val:.2f}', verdict])
 
ws.append([])
ws.append(['Note. Shapiro-Wilk: p < .05 indicates departure from normality. '
           'VIF < 5 = acceptable; VIF > 10 = severe multicollinearity.'])
ws.cell(row=ws.max_row, column=1).font = NOTE_FONT
auto_width(ws, 4)
 
# =========================================================
# Save workbook
# =========================================================
appendix_path = 'appendix_tables.xlsx'
wb.save(appendix_path)
print(f"\nAppendix tables saved to: {appendix_path}")
print("Sheets: " + ", ".join(wb.sheetnames))
