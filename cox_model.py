"""
Cox elastic-net modeling for THR-6E signature validation in chort-specific output directory.

Fits penalized Cox proportional hazards models across 100 random seeds
for OS and EFS endpoints. Extracts coefficients at lambda.min and lambda.1se
from the CV path, and records CV C-index for each seed.

Output:
A seed_results.csv file with one row per(seed, endpoint, predictor, lambda_type). 
With 100 seeds x 2 endpoints x 2 lambda types x predictors.

Each row tells you, for each seed, one endpoint, one predictor, at one lambda choice:
- the fitted coefficient
- whether it was selected (nonzero)
- the CV C-index fo the model
"""
#imports:
import os 
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold #Kfold style CV
from sklearn.preprocessing import StandardScaler #subtract mean and divide by standard dev(z score transformer)
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis #model class
from sksurv.metrics import concordance_index_censored # compute C-index given event indicators, times and predicted risk scores
from sksurv.util import Surv # for building the survival outcome array for sksurv
from data_prep import(
    prepare_analytical_dataset,
    get_cohort_output_dir,
    GENE_SETS,
    CLINICAL_COVARIATES,
    OS_TIME, OS_EVENT,
    EFS_TIME, EFS_EVENT,
)
#------------------------
# variables, endpoints, penalty factor
N_SEEDS = 100 # number of seeds
N_FOLDS = 10 # number of CV folds per seed
L1_RATIO = 0.5 #MIX OF L1/L2; ALPHA = 0.5 in glmnet terminology
N_ALPHAS = 100 #number of lambdas in the regularization path(more=finer resolution w/ 100 being sksurv default)

ENDPOINTS = { #dictionary mapping endpoint names to time_column and event_column tuples
    "OS": (OS_TIME, OS_EVENT),
    "EFS": (EFS_TIME, EFS_EVENT),
}

MODEL_VARIANTS = { #dictionary of objects that control which predictors enter the design matrix
    "combined": {"include_genes": True, "include_covariates": True},
    "genes_only": {"include_genes": True, "include_covariates": False},
    "covariates_only": {"include_genes": False, "include_covariates": True},
}

'''
# Penalty factors: 1 = penalized gene columns, 0 = unpenalized covariates.
PENALTY_FACTOR = np.array(
    [1.0] * len(THR6E_GENES) + [0.0] * len(CLINICAL_COVARIATES)
)
'''
# normally we can use this penalty factor but bc I had to build TNBC patients
# from ER-, PgR- and Basal from the PAM50 col, I had a problem with the ER- and PgR-
# columns creating skewed C-index values. Bc ER- and PgR are constants (i.e '0'), this was 
# causing the model to have zero-variance varibales and thereby creating C-indices to be below 0.5.
# below 0.5 means weak signal, the model is ranking patients in the wrong direction. Patients
# the model says are higher-risk are actually doing better and vis versa. 

# The problem, ER and PgR were never selected in the TNBC despite being unpenalized. 
# My definition sets ER and PgR = 0 so ther columns have no variance, they're constants. 
# Constants cant have a meaningful coefficient in a cox model, sksurv either skips it or zeros it.
# The solution: use ER- and PgR- to define the TNBC group but drop them in the model. 
# Actual fix: modfiy the design matrix for the model by adding a filter and 
# the penalty factor will have to be computed dynamically per cohort

#------------------------
#main pipeline functions

#1.build the design matrix
#2.standardize the gene columns
#3.compute lambda.1se
#4.fit the CV elastic net Cox model for one seed
#5.fit model across all seeds

def _build_xy(df, time_col, event_col, variant, gene_set='THR6', verbose = False):
    """
    Build design matrix X and structured survival array y for sksurv.

    X columns ordered as: [genes, clinical covariates].
    Covariates are unpenalized when genes are included. The covariates-only
    variant is fitted separately with an unpenalized Cox model.

    Drops zero-variance covariates (e.g., ER/PgR in TNBC where all patients
    have the same value), since they carry no information and confuse the
    model's penalty calibration.
    
    concating and converting data from one type to another bc sksurv requires it 

    Variant controls which predictors enter the model:
        - 'combined': genes(penalized) + covariate(unpenalized)
        - 'genes_only': genes(penalized) only
        - 'covariates_only': covariates(unpenalized Cox) only

    Returns
    -------
    X : np.ndarray
        Design matrix with genes and surviving covariates.
    y : structured array
        sksurv survival outcome.
    predictors : list
        Predictor names included in X, in column order.
    penalty_factor : np.ndarray or None
        Per-column penalty factors matching X's columns for elastic-net
        variants, or None for the unpenalized covariates-only variant.
    """
    if variant not in MODEL_VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Valid: {list(MODEL_VARIANTS.keys())}")
    config = MODEL_VARIANTS[variant]
    genes = list(GENE_SETS[gene_set]) if config["include_genes"] else []
    covariates = []
    
    if config["include_covariates"]:
        #identify and drop covariates with non-zero variance
        covariates = [c for c in CLINICAL_COVARIATES if df[c].nunique() > 1]
        dropped = [c for c in CLINICAL_COVARIATES if c not in covariates]

        if dropped and verbose:
            print(f"Dropping zero-variance covariate(s): {dropped}")

    predictors = genes + covariates
    if len(predictors) == 0:
        raise ValueError(
            f"Variant '{variant} yielded zero predictors."
            f"This usually means covariates_only on TNBC - should be skipped upstream."
        )

    X = df[predictors].values.astype(float) #concat and convert the df slice to a np array of floats bc sksurv wants raw array, not dfs 
    y = Surv.from_arrays( # build the structured survival np array sksurv expects with 2 named fields(time/event)
        event = df[event_col].astype(bool).values, # boolean: True=event, False=censored (use boolean bc sksurv requires bools and not ints)
        time = df[time_col].astype(float).values, # float
    )
    
    if variant == "covariates_only":
        penalty_factor = None
    else:
        penalty_factor = np.array([1.0] * len(genes) + [0.0] * len(covariates))
 
    return X, y, predictors, penalty_factor

def _preprocess_fold(X_train, X_test, n_scaled_features):
    """
    Standardize penalized columns using train statistics; apply to test.
    Unpenalized covariates in the combined model are left untouched.

    This is the per-fold preprocessing that is applied inside the CV loop, 
    separately for each fold, to avoid data leakage
    """
    X_train_out = X_train.copy() #.copy() used to avoid modifying the caller's array
    X_test_out = X_test.copy()

    if n_scaled_features:
        scaler = StandardScaler() # z-score scaling used
        X_train_out[:, :n_scaled_features] = scaler.fit_transform(X_train[:, :n_scaled_features]) # compute mean/std using only training data
        X_test_out[:, :n_scaled_features] = scaler.transform(X_test[:, :n_scaled_features]) # apply train-fit scaling to test data

    # In combined models, trailing clinical covariates remain unscaled and unpenalized.
    return X_train_out, X_test_out

def _compute_lambda_1se(mean_cindex, sem_cindex, alphas):
    """
    Compute lambda.1se: largest alpha whose mean CV C-index is within 1 SEM
    of the best mean C-index.

    sksurv orders alphas from large to small. lambda.1se is the largest alpha
    (= strongest penalty, fewest selected variables) within the 1-SEM band.
    """
    best_idx = np.argmax(mean_cindex) #index to the lambda with the best mean CV C-index, thats lambda_min's index
    threshold = mean_cindex[best_idx] - sem_cindex[best_idx] # sem: standard error of the mean = std / square root(N_folds)
    # threshold is the best score minus its own SE

    #alphas come sorted in descending order from sksurv. Find the largest alpha meeting threshold
    #thats the smallest index whose mean_cindex >= threshold
    eligible = np.where(mean_cindex >= threshold)[0] #returns indices of all alphas whose mean C-index meets the threshold (np.where: returns a tuple of array, [0]: pulls the array)
    if len(eligible) == 0:
        return best_idx #fallback
    return eligible[0] #smallest index = largest alpha 
    # return eligible[0]: return the first(lowest indexed) eligible alpha
    # sksurv already orders alphas from largest to smallest so the 
    # lowest alpha=largest alpha=strongest penalty=fewest variables selected(exactly what lambda.1se is supposed to give)

def fit_one_seed(X, y, seed, penalty_factor, n_scaled_features):
    """
    Fit one full CV elastic-net Cox model for one seed.

    Returns
    -------
    dict with keys:
        'alphas'           : np.array of lambda path
        'mean_cindex'      : np.array, mean CV C-index across folds per alpha
        'sem_cindex'       : np.array, SEM across folds per alpha
        'lambda_min_idx'   : int, index of lambda.min in alphas
        'lambda_1se_idx'   : int, index of lambda.1se in alphas
        'coef_lambda_min'  : np.array of coefficients at lambda.min
        'coef_lambda_1se'  : np.array of coefficients at lambda.1se
        'cindex_lambda_min': float, mean CV C-index at lambda.min
        'cindex_lambda_1se': float, mean CV C-index at lambda.1se
    """
    # establish the alpha path by fitting once on the full data
    # using a single shared alpha grid across all 10 folds, 
    # otherwise different folds would compute C-indices at different alpha value 
    # and then I couldnt average

# for X_full_processed,_: I want the standardized X to figure out a reasonable alpha range
# same preprocessing for grid finding. 
# This is a bit of a hack, I passed X as both train and test to get the same preprocessing applied
# and then discarded the test version with '_'
    X_full_processed,_ = _preprocess_fold(X, X, n_scaled_features)
    path_finder = CoxnetSurvivalAnalysis(
        l1_ratio = L1_RATIO, 
        n_alphas = N_ALPHAS, 
        alpha_min_ratio = 0.01, # make the smallest alpha 1% of the largest(default)
        penalty_factor=penalty_factor,
    )
    with warnings.catch_warnings(): #silence extra terminal output from using the model
        warnings.simplefilter("ignore")
        path_finder.fit(X_full_processed, y)

    alphas = path_finder.alphas_ #now after fitting, I need to store the alpha grid in order to pass it onto the CV code later
    # its what gets passed to the 10 folds so they evaluate on the same grid

    # CV over the alpha path
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed) # where the seed enters and yields pairs of integer arrays(train indices, test indices)
    cindex_per_fold = np.zeros((N_FOLDS, len(alphas))) # set the 10(folds) x 100(seeds) matrix and fill with the loop 
    #CV loop:
    for fold_idx, (tr_idx, te_idx) in enumerate(kf.split(X)): # use enumerate on kf to give me the folder number 
        X_tr, X_te = _preprocess_fold(X[tr_idx], X[te_idx], n_scaled_features) # preprocessing here in the loop using only training data to fit the scaler
        y_tr, y_te = y[tr_idx], y[te_idx] 

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fold_model = CoxnetSurvivalAnalysis(
                l1_ratio = L1_RATIO, 
                alphas=alphas, # passing the pre-computed alpha grid so all folds use the same one
                alpha_min_ratio = 0.01,
                penalty_factor=penalty_factor,
            )
            fold_model.fit(X_tr, y_tr) # fit the full alpha path on this fold's training set(to fit 100 models, one per alpha, in one call)
        
        for a_idx, alpha in enumerate(alphas):
            try:
                risk_scores = fold_model.predict(X_te, alpha=alpha) #predict risk scores on the test fold at one specific alpha (higher score = higher predicted hazard)
                c = concordance_index_censored( # return a tuple (C-index, n_concordant, n_discordant, n_tied_risk, n_tied_time)
                    y_te["event"], y_te["time"], risk_scores,
                )[0] #[0] to get first element
                cindex_per_fold[fold_idx, a_idx] = c
            except Exception:
                cindex_per_fold[fold_idx, a_idx] = np.nan 
            #using try/except bc at extreme alphas, the model produces bad predictions and the C-index calc would fail
            # so I mark those extreme alphas as NaN to be excluded

    #aggregate aross folds
    mean_cindex = np.nanmean(cindex_per_fold, axis=0) #create an array of len=100(mean C-index at each alpha) the mean down each column(across folds), ignoring NaNs
    sem_cindex = np.nanstd(cindex_per_fold, axis=0) / np.sqrt(N_FOLDS) #create an array of standard error of the mean across folds(1se rule needs SEM not SD)

    #pick lambda.min and lambda.1se: these are indices into the alphas array to set our lambda values to
    lambda_min_idx = int(np.argmax(mean_cindex))
    lambda_1se_idx = int(_compute_lambda_1se(mean_cindex, sem_cindex, alphas))

    #refit on full data to extract coefficients at chosen alphas (CV tells which lambda to use, and now I refit on all the data to get actual coefficients to report)
    X_full_processed, _ = _preprocess_fold(X, X, n_scaled_features)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full_model = CoxnetSurvivalAnalysis(l1_ratio = L1_RATIO, 
                                            alphas = alphas,
                                            alpha_min_ratio = 0.01,
                                            penalty_factor=penalty_factor,)
        full_model.fit(X_full_processed, y)
    
    #coef_ is matrix of shape(n_features, n_alphas), made up of coefficients at every alpha on the path
    coef_lambda_min = full_model.coef_[:, lambda_min_idx]
    coef_lambda_1se = full_model.coef_[:, lambda_1se_idx]
    #indexing by lambda.min and lambda.1se, pulls the 2 columns that matter

    #back-transform unpenalized covariate coefficients to original scale
    #n_genes = len(THR6E_GENES)
    #coef_lambda_min = coef_lambda_min.copy()        # AM I STILL BACKTRANSFORMING????????/
    #coef_lambda_1se = coef_lambda_1se.copy()

    return{ #return a dictionary bundling everything, the donwstream run_all_seeds fn uses only the coefficients and C-indices, but it still returns the full lambda path and the CV curve to have the option to plot later
        "alphas": alphas,
        "mean_cindex": mean_cindex,
        "sem_cindex": sem_cindex,
        "lambda_min_idx": lambda_min_idx,
        "lambda_1se_idx": lambda_1se_idx,
        "coef_lambda_min": coef_lambda_min,
        "coef_lambda_1se": coef_lambda_1se,
        "cindex_lambda_min": float(mean_cindex[lambda_min_idx]),
        "cindex_lambda_1se": float(mean_cindex[lambda_1se_idx]),
    }

def fit_one_seed_unpenalized(X, y, seed):
    """
    Fit one CV unpenalized Cox model for one seed.
    Used exclusively for covariates_only variant where regularization is not
    needed (few predictors, no genes to shrink).

    Returns
    -------
    dict with keys:
        'cindex'      : float, mean CV C-index across folds
        'coefficients': np.array of coefficients from full-data refit
    """
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    cindex_per_fold = np.zeros(N_FOLDS)

    for fold_idx, (tr_idx, te_idx) in enumerate(kf.split(X)):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fold_model = CoxPHSurvivalAnalysis()
            try:
                fold_model.fit(X_tr, y_tr)
                risk_scores = fold_model.predict(X_te)
                cindex_per_fold[fold_idx] = concordance_index_censored(
                    y_te["event"], y_te["time"], risk_scores
                )[0]
            except Exception:
                cindex_per_fold[fold_idx] = np.nan

    # Refit on full data to get reportable coefficients
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full_model = CoxPHSurvivalAnalysis()
        full_model.fit(X, y)

    return {
        "cindex": float(np.nanmean(cindex_per_fold)),
        "coefficients": np.asarray(full_model.coef_).flatten(),
    }

def run_all_seeds(df, endpoint_name, time_col, event_col, variant, gene_set='THR6', n_seeds=N_SEEDS, verbose=True):
    """
    Fit the selected Cox model across `n_seeds` CV splits for one endpoint.

    Returns
    -------
    pd.DataFrame with one row per (seed, gene/covariate, lambda_type) and columns:
        seed, endpoint, predictor, lambda_type, coefficient, selected, cindex
    """
    X, y, predictors, penalty_factor = _build_xy(
        df, time_col, event_col, variant, gene_set=gene_set, verbose=verbose
    )
    rows = []
    if variant == "covariates_only":
        for seed in range(n_seeds): #seeds 0 - 99
            if verbose and (seed % 10 == 0): #print a progress line every 10 seeds 
                print(f"    [{endpoint_name}/{variant}] seed {seed}/{n_seeds}")
            result = fit_one_seed_unpenalized(X, y, seed)

            for pred_idx, predictor in enumerate(predictors):
                rows.append({
                    "seed": seed,
                    "endpoint": endpoint_name,
                    "variant": variant,
                    "predictor": predictor,
                    "lambda_type": "unpenalized",
                    "coefficient": float(result["coefficients"][pred_idx]),
                    "selected": True,
                    "cindex": result["cindex"],
                })
    else:
        # Penalized path: lambda.min and lambda.1se per seed
        n_scaled_features = int(np.count_nonzero(penalty_factor))
        for seed in range(n_seeds):
            if verbose and (seed % 10 == 0):
                print(f"    [{endpoint_name}/{variant}] seed {seed}/{n_seeds}")
            result = fit_one_seed(X, y, seed, penalty_factor, n_scaled_features)

            for lambda_type, coef_vec, cindex in [
                ("lambda.min", result["coef_lambda_min"], result["cindex_lambda_min"]),
                ("lambda.1se", result["coef_lambda_1se"], result["cindex_lambda_1se"]),
            ]:
                for pred_idx, predictor in enumerate(predictors):
                    rows.append({
                        "seed": seed,
                        "endpoint": endpoint_name,
                        "variant": variant,
                        "predictor": predictor,
                        "lambda_type": lambda_type,
                        "coefficient": float(coef_vec[pred_idx]),
                        "selected": bool(coef_vec[pred_idx] != 0),
                        "cindex": cindex,
                    })

    return pd.DataFrame(rows)

def run_modeling(df, cohort, variant, gene_set='THR6', verbose=True):
    "run full modeling pipeline for a given cohort, gene_set, and variant"

    if verbose:
        label = f'{cohort} / {gene_set} / {variant}' if variant != 'covariates_only' else f'{cohort} / {variant}'
        print(f"\n Modeling cohort: {label} / {variant} (N = {len(df)})")
    
    #pre-check if the variant is runnable for this cohort
    if variant == "covariates_only":
        active_covs = [c for c in CLINICAL_COVARIATES if df[c].nunique() > 1]
        if len(active_covs) == 0:
            if verbose:
                print(f"Skipping: no informative covariates in {cohort} cohort.")
            return None

    all_results = []
    for endpoint_name, (time_col, event_col) in ENDPOINTS.items():
        if verbose:
            print(f'\n Fitting {endpoint_name}...')
        results = run_all_seeds(df, endpoint_name, time_col, event_col, variant, gene_set=gene_set, verbose=verbose)
        all_results.append(results)

    results_df = pd.concat(all_results, ignore_index=True)

    #add gene_set as a column for downstream traceability
    if variant != "covariate_only":
        results_df['gene_set'] = gene_set
    
    # Path: covariates_only is gene_set agnostic
    if variant == "covariates_only":
        output_dir = get_cohort_output_dir(cohort, variant = variant)
    else:
        output_dir = get_cohort_output_dir(cohort,gene_set=gene_set,variant=variant)

    os.makedirs(output_dir, exist_ok = True)
    output_path = os.path.join(output_dir, "seed_results.csv")
    results_df.to_csv(output_path, index=False)

    if verbose:
        print(f"\n Saved {len(results_df)} rows to {output_path}")
    return results_df

#-------------------------
#run script
# call the data prep, loops over both endpoints, concats the results and saves

if __name__ == "__main__":
    print('='*60)
    print("THR-6E Cox Elastic-Net Modeling")
    print("="*60)
    cohort = sys.argv[1] if len(sys.argv) > 1 else "HR_positive"
    variant = sys.argv[2] if len(sys.argv) > 2 else "combined"
    gene_set = sys.argv[3] if len(sys.argv) > 3 else "THR6"
    df = prepare_analytical_dataset(cohort, verbose=False)
    run_modeling(df, cohort, variant, gene_set=gene_set, verbose=True)
    
