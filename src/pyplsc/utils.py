
import numpy as np
import pandas as pd
import itertools

from pdb import set_trace

def get_design_for_sorted(group_sizes, n_cond=1):
    # TODO: document
    between = []
    within = []
    participant = []
    min_ptpt_id = 0
    for group_id, group_size in enumerate(group_sizes):
        between += [group_id]*group_size*n_cond
        for cond_id in range(n_cond):
            within += [cond_id]*group_size
            participant += list(range(min_ptpt_id, min_ptpt_id + group_size))
        min_ptpt_id += group_size
    
    design = pd.DataFrame({
        'between': pd.Categorical(between),
        'within': pd.Categorical(within),
        'participant': pd.Categorical(participant)})
    return design

def corr_within_units(data, covariates, labels, corr_level=None):
    labels, _ = _standardize_labels(labels)
    covariates, covariate_names = _standardize_covariates(covariates)
    n_cov = len(covariate_names)
    if labels.duplicated().any():
        # Assume that correlations are computed at the level of replicates that
        # aren't explicitly labeled
        grouping_vars = list(labels.columns)
    else:
        if corr_level is None:
            raise ValueError("corr_level must be specified when observations can be uniquely identified by the labels.")
        grouping_vars = [var for var in labels.columns if var != corr_level]
    all_Rs = []
    all_R_labels = []
    for group_vals, idx in labels.groupby(grouping_vars).indices.items():
        R = corr(covariates[idx], data[idx])
        all_Rs.append(R)
        if len(grouping_vars) == 1:
            group_vals = [group_vals]
        R_labels = pd.DataFrame(
            [dict(zip(grouping_vars, group_vals))] * n_cov
        )
        R_labels['covariate'] = covariate_names
        all_R_labels.append(R_labels)
        
    new_labels = pd.concat(all_R_labels)
    new_data = np.concat(all_Rs)
    return new_data, new_labels
        

def scale(M, axis=0):
    return (M - M.mean(axis=axis)) / M.std(axis=axis) / np.sqrt(M.shape[axis])

def corr(covs, data, scale_covs=True, scale_data=True, do_scale=True):
    # Compute a rectangular correlation matrix between data and Y
    if scale_covs:
        covs = scale(covs)
    if scale_data:
        data = scale(data)
    R = covs.T @ data
    return R

def mean_center(matrix):
    out = matrix - matrix.mean(axis=0)
    return out

def mean_within_labels(data, labels, keep_shape=False):
    unique_labels, label_ids = np.unique(labels, axis=0, return_inverse=True)
    Ms = []
    for label_id in range(len(unique_labels)):
        mask = label_ids == label_id
        M = data[mask].mean(axis=0)
        Ms.append(M)
    out = np.stack(Ms)
    if keep_shape:
        out = out[label_ids]
    return out, unique_labels, label_ids

def get_combinations(elements, up_to=None):
    combos = []
    if up_to is None:
        up_to = len(elements)
    for r in range(1, up_to + 1):
        combos.extend(itertools.combinations(elements, r))
    return combos

def stratified_average(data, labels, stratify, effects='all'):
    # Average over levels not used to stratify
    while any(~stratify):
        if len(stratify) == 1:
            # No more hierarchical structure
            # Average within this final level
            data = data.mean(axis=0, keepdims=True)
            break
        else:
            # Find lowest unstratified level to average over
            avg_level = np.where(~stratify)[0][-1]
            # Stratify by all but the level at which averages are taken
            curr_stratify = np.array([True]*len(stratify))
            curr_stratify[avg_level] = False
            data, unique_labels, label_ids = mean_within_labels(data,
                                                                labels[:, curr_stratify])
            # Create new, smaller labels matrix and stratify indicator
            labels = np.stack(unique_labels)
            stratify = stratify[curr_stratify]
    
    # Apply effects
    if effects != 'all':
        intercept = data.mean(axis=0)
        demeaned = data - intercept
        # Compute all possible effects
        all_effects = get_combinations(range(len(stratify)))
        all_effects = [tuple(sorted(e)) for e in all_effects]
        effect_mats = {}
        for effect in all_effects:
            effect_mat, *_ = mean_within_labels(demeaned,
                                                labels[:, list(effect)],
                                                keep_shape=True)
            if len(effect) > 1:
                # Interaction---need to subtract simpler effects
                simpler_effects = get_combinations(effect, up_to=len(effect) - 1)
                effect_mat -= sum(effect_mats[e] for e in simpler_effects)
            effect_mats[effect] = effect_mat
        
        data = sum(effect_mats[e] for e in effects) + intercept
    
    return data

def get_noncorr_levels(stratify):
    # Correlations are computed at the lowest level
    corr_level = np.where(~stratify)[0][-1]
    # All other levels are used to stratify observations
    noncorr_levels = np.array([True]*len(stratify))
    noncorr_levels[corr_level] = False
    return noncorr_levels

def get_stratified_corr_masks(labels, stratify):
    if len(stratify) == 1: # n. levels == 1
        masks = [np.arange(len(labels))]
    else:
        noncorr_levels = get_noncorr_levels(stratify)
        unique_labels, label_ids = np.unique(labels[:, noncorr_levels], axis=0, return_inverse=True)
        masks = [label_ids == label_id for label_id in range(len(unique_labels))]
    return masks

def corr_safe(covariates, data):
    n_cov = covariates.shape[1]
    R = np.corrcoef(covariates, data, rowvar=False)
    PR = R[:n_cov, n_cov:] # Partial R
    return PR

def stratified_corrs_safe(data, covariates, labels, stratify, z_transform=True, do_scale=True):
    # Compute correlations within clusters, and possible average within higher-level clusters
    if len(stratify) == 1:
        R_mat = corr_safe(covariates, data)
    else:
        masks = get_stratified_corr_masks(labels, stratify)
        R_list = [corr_safe(covariates[mask], data[mask]) for mask in masks]
        R_mat = np.stack(R_list)
        # Update labels matrix to reflect the fact that the covariate level is no longer present
        noncorr_levels = get_noncorr_levels(stratify)
        new_stratify = stratify[noncorr_levels]
        unique_labels = np.unique(labels[:, noncorr_levels], axis=0)
        new_labels = unique_labels
        if any(~stratify):
            if z_transform:
                z_mat = np.arctanh(R_mat)
                z_mat = stratified_average(z_mat, new_labels, new_stratify)
                R_mat = np.tanh(z_mat)
            else:
                R_mat = stratified_average(R_mat, new_labels, new_stratify)
        # Stack such that covariate is represented along first axis
        R_mat = np.concat(R_mat)
    return R_mat

def stratified_covs(data, covariates, labels, stratify, z_transform=True, do_scale=True):
    # Compute correlations within clusters, and possible average within higher-level clusters
    if len(stratify) == 1:
        R_mat = covariates.T @ data
    else:
        masks = get_stratified_corr_masks(labels, stratify)
        R_list = [covariates[mask].T @ data[mask] for mask in masks]
        R_mat = np.stack(R_list)
        # Update labels matrix to reflect the fact that the covariate level is no longer present
        noncorr_levels = get_noncorr_levels(stratify)
        new_stratify = stratify[noncorr_levels]
        unique_labels = np.unique(labels[:, noncorr_levels], axis=0)
        new_labels = unique_labels
        if any(~stratify):
            labels = np.stack(unique_labels)
            if z_transform:
                z_mat = np.arctanh(R_mat)
                z_mat = stratified_average(z_mat, new_labels, new_stratify)
                R_mat = np.tanh(z_mat)
            else:
                R_mat = stratified_average(R_mat, new_labels, new_stratify)
        # Stack such that covariate is represented along first axis
        R_mat = np.concat(R_mat)
    return R_mat

def stratified_corrs(data, covariates, labels, stratify, z_transform=True, do_scale=True):
    # Compute correlations within clusters, and possible average within higher-level clusters
    assert any(~stratify)
    n_levels = labels.shape[1]
    assert len(stratify) == n_levels
    # Compute correlations across lowest unstratify level
    corr_level = np.where(~stratify)[0][-1]
    # Stratify by all but the level at which correlations are computed
    curr_stratify = np.array([True]*n_levels)
    curr_stratify[corr_level] = False
    if n_levels == 1:
        R_mat = corr(covariates, data, do_scale=do_scale)
    else:
        unique_labels, label_ids = np.unique(labels[:, curr_stratify], axis=0, return_inverse=True)        
        Rs = []
        for label_id in range(len(unique_labels)):
            mask = label_ids == label_id
            R = corr(covariates[mask], data[mask], do_scale=do_scale)
            Rs.append(R)
            
        R_mat = np.stack(Rs)
        # Update labels matrix to reflect the fact that the covariate level is no longer present
        stratify = stratify[curr_stratify]
        if any(~stratify):
            labels = np.stack(unique_labels)
            if z_transform:
                # First z-transform for averaging correlations
                z_mat = np.arctanh(R_mat)
                # Average within higher unstratify levels
                z_mat = stratified_average(z_mat, labels, stratify)
                # Back-transform to R
                R_mat = np.tanh(z_mat)
                # R_mat = z_mat
            else:
                R_mat = stratified_average(R_mat, labels, stratify)
        # Stack such that covariate is represented along first axis
        R_mat = np.concat(R_mat)
    # R_mat = np.abs(R_mat).mean(axis=0, keepdims=True)
    # R_mat = R_mat - R_mat.mean()
    return R_mat

def _get_covariate_permutation(labels, permute, rng):
    n_obs, n_levels = labels.shape
    cov_perm = np.arange(n_obs)
    if n_levels == 1:
        # No stratification, just shuffle
        cov_perm = rng.permutation(n_obs)
    else:
        # Shuffle only at lowest permuted level
        permute_levels, = np.where(~permute)
        lowest_level = max(permute_levels)
        stratify = np.ones_like(permute)
        stratify[lowest_level] = False
        parent_cols = labels[:, stratify]
        _, parent_inv = np.unique(parent_cols, axis=0, return_inverse=True)
        for idx in range(parent_inv.max() + 1):
            mask = parent_inv == idx
            perm = rng.permutation(mask.sum())
            cov_perm[mask] = cov_perm[mask][perm]
    return (cov_perm,)

def _get_sign_flips(labels, permute, rng):
    if ~permute.any():
        # If there is no random level, permute at observation level
        flips = rng.random(len(labels)) < 0.5
    else:
        # Flip at highest random level, where observations are assumed to be independent
        flip_level = np.where(~permute)[0][0]
        unique_labels, inv = np.unique(labels[:, flip_level], return_inverse=True)
        labelwise_flips = rng.random(len(unique_labels)) < 0.5
        flips = labelwise_flips[inv]
    return flips

'''
def _permute_labels_new(labels, permute, rng, structure_spec):
    
    # To understand this function, suppose we are evaluating a fixed effect
    # of educational program, and we've collected test scores from various
    # students taught by various teachers at various schools. The label
    # hierarchy is [School > Program > Teacher > Pupil] (if different teachers
    # at the same school use different educational programs). Our goal is to
    # shuffle program labels knowing that different schools have different
    # numbers of teachers and different teachers teach different numbers of
    # pupils.
    
    permuted_labels = labels.copy()
    n_levels = len(structure_spec)
    
    for level in range(n_levels):
        if permute[level]:
            # Suppose that "level" corresponds to the Program level.
            # Observations at this level are grouped by School and we want to
            # shuffle Program labels within Schools. This accounts for the
            # random effect of School.
            parent_cols = labels[:, :level]
            unique_parents, parent_inv = np.unique(parent_cols, axis=0, return_inverse=True)
            parent_masks = [parent_inv == idx for idx in range(len(unique_parents))]
            
            cols_to_permute = structure_spec[level]
            
            for mask in parent_masks:
                # Now we are looking at a single school
                if level == (n_levels - 1):
                    # If there is no lower-level label, this would be like if
                    # we just had the average test score per program per
                    # school. In this case, just shuffle the programs.
                    perm = rng.permutation(mask.sum())
                    permuted_labels[mask, cols_to_permute] = labels[mask, cols_to_permute][perm]
                else:
                    # If there is a lower-level label, this would be like if
                    # we had test scores per student and we want to permute
                    # which teacher is using which program. Thus we will create
                    # a program:teacher mapping and shuffle the program labels
                    mapping, locs = np.unique(labels[mask, level:(level+2)], # This gets the current level and the next level down
                                              axis=0, return_inverse=True)
                    labels_to_permute = mapping[:, 0]
                    perm = rng.permutation(len(labels_to_permute))
                    permuted_labels[mask, level] = labels_to_permute[perm][locs]
    
    return permuted_labels        
'''

def _permute_labels(labels, permute, rng):
    
    # To understand this function, suppose we are evaluating a fixed effect
    # of educational program, and we've collected test scores from various
    # students taught by various teachers at various schools. The label
    # hierarchy is [School > Program > Teacher > Pupil] (if different teachers
    # at the same school use different educational programs). Our goal is to
    # shuffle program labels knowing that different schools have different
    # numbers of teachers and different teachers teach different numbers of
    # pupils.
    
    permuted_labels = labels.copy()
    n_levels = labels.shape[1]
    
    for level in range(n_levels):
        if permute[level]:
            # Suppose that "level" corresponds to the Program level.
            # Observations at this level are grouped by School and we want to
            # shuffle Program labels within Schools. This accounts for the
            # random effect of School.
            parent_cols = labels[:, :level]
            unique_parents, parent_inv = np.unique(parent_cols, axis=0, return_inverse=True)
            group_masks = [parent_inv == idx for idx in range(len(unique_parents))]
            for mask in group_masks:
                # Now we are looking at a single school
                if level == (n_levels - 1):
                    # If there is no lower-level label, this would be like if
                    # we just had the average test score per program per
                    # school. In this case, just shuffle the programs.
                    perm = rng.permutation(mask.sum())
                    permuted_labels[mask, level] = labels[mask, level][perm]
                else:
                    # If there is a lower-level label, this would be like if
                    # we had test scores per student and we want to permute
                    # which teacher is using which program. Thus we will create
                    # a program:teacher mapping and shuffle the program labels
                    mapping, locs = np.unique(labels[mask, level:(level+2)], # This gets the current level and the next level down
                                              axis=0, return_inverse=True)
                    labels_to_permute = mapping[:, 0]
                    perm = rng.permutation(len(labels_to_permute))
                    permuted_labels[mask, level] = labels_to_permute[perm][locs]
    
    return permuted_labels
'''
def _permute_labels(labels, permute, rng, return_flips=False):
    
    permuted_labels = labels.copy()
    n_obs, n_levels = labels.shape
    
    # Permute values within groups
    def permute_level_within_groups(parent_cols, level_col, child_col=None):
        """
        For every unique combination in parent_cols, shuffle the label in
        level_col (and, when child_col is provided, track its grouping too).
        Returns updated level_col.
        """
        result = level_col.copy()
        unique_parents, parent_inv = np.unique(parent_cols, axis=0, return_inverse=True)
        for idx in range(len(unique_parents)):
            mask = parent_inv == idx
            if child_col is None:
                # Lowest level of labels: shuffle individual observations
                result[mask] = rng.permutation(level_col[mask])
            else:
                # Shuffle child-cluster labels
                sub = np.stack([level_col[mask], child_col[mask]], axis=1)
                unique_sub, sub_inv = np.unique(sub, axis=0, return_inverse=True)
                unique_vals = unique_sub[:, 0]
                perm = rng.permutation(len(unique_vals))
                result[mask] = unique_vals[perm][sub_inv]
        return result

    level = 0
    # Highest level is a special case since it cannot have a parent level
    # Paradigmatic case here is shuffling between-subject labels
    if permute[level]:
        # Do these labels apply to a child level?
        if n_levels == 1:
            # No---can do a simple shuffle
            perm = rng.permutation(n_obs)
            permuted_labels[:, level] = labels[perm, level]
        else:
            # Yes---we have to account for the fact that child labels might be
            # repeated. 
            depth = 2 # Labels at this level apply to a child level
            # There could be multiple observations 
            labels_and_children = labels[:, :depth]
            # Get mapping from 
            mapping, inv = np.unique(labels_and_children, axis=0, return_inverse=True)
            labels_to_perm = mapping[:, 0] # First column is the 
            perm = rng.permutation(len(labels_to_perm))
            permuted_labels[:, 0] = labels_to_perm[perm][inv]   # vectorized remap

    # Remaining levels, if any
    if n_levels > 1:
        for level in range(1, n_levels):
            if permute[level]:
                parent_cols = labels[:, :level] # Observations are not just stratified by the immediate parent level but by all "ancestor" levels (in case of, e.g., repeated condition labels within some higher level of labels)
                # Is there a child level?
                if (level + 1) < n_levels:
                    child_col = labels[:, level + 1]
                else:
                    child_col = None
                permuted_labels[:, level] = permute_level_within_groups(
                    parent_cols, labels[:, level], child_col
                )

    out = (permuted_labels,)
    
    # Flip to model baseline?
    if return_flips:
        # flips = rng.choice([-1, 1], len(permuted_labels))
        flips = rng.random(len(permuted_labels)) < 0.5
        out += (flips,)

    return out
'''

def cluster_resample(labels, resample, rng):
    labels = labels.copy()
    n_obs, n_levels = labels.shape
    obs_id = np.arange(n_obs) # Identifiers for individual observations

    # Level 0 (special case: not clustered within any parent level)
    if resample[0]:
        unique_vals, inv = np.unique(labels[:, 0], return_inverse=True)
        resampled_val_ids = rng.choice(len(unique_vals), len(unique_vals))   # indices
        # For each resampled value, grab all rows that carry it
        resampled_rows = np.concatenate([np.where(inv == val_id)[0] for val_id in resampled_val_ids])
        labels = labels[resampled_rows]
        obs_id = obs_id[resampled_rows]

    # Remaining levels
    for level in range(1, n_levels):
        if resample[level]:
            parent_cols = labels[:, :level]
            child_col = labels[:, level]
    
            # Integer parent-cluster id per row
            unique_parents, parent_inv = np.unique(parent_cols, axis=0, return_inverse=True)
    
            resampled_rows = []
            for p_idx in range(len(unique_parents)):
                parent_mask  = parent_inv == p_idx # rows in this parent
                child_vals = child_col[parent_mask]
                unique_children, child_inv = np.unique(child_vals, return_inverse=True)
    
                # Resample child cluster indices (with replacement)
                resampled_child_idx = rng.choice(len(unique_children), len(unique_children))
    
                # Collect rows for each resampled child, scoped to this parent
                parent_positions = np.where(parent_mask)[0] # absolute row indices
                for c_idx in resampled_child_idx:
                    resampled_rows.append(parent_positions[child_inv == c_idx])
    
            labels = labels[np.concatenate(resampled_rows)]
            obs_id = obs_id[np.concatenate(resampled_rows)]

    return obs_id

def _standardize_labels(labels):
    # Convert various inputs to dataframe
    if isinstance(labels, np.ndarray):
        labels = pd.DataFrame(labels)
        labels.columns = ['label_%s' % i for i in range(len(labels.columns))]
    elif isinstance(labels, pd.Series):
        labels = pd.DataFrame(labels)
    elif isinstance(labels, list):
        labels = pd.DataFrame(labels)
        labels.columns = ['label']
    elif not isinstance(labels, pd.DataFrame):
        raise ValueError('Data labels must be pandas DataFrame or numpy array')
    # Convert columns to categorical
    prior_order = labels.columns
    kwargs = {col: pd.Categorical(labels[col]) for col in labels.columns}
    labels = labels.assign(**kwargs)
    labels = labels[prior_order]
    # Store frame
    label_frame = labels
    # Create numpy array of integer codes
    mat_cols = [labels[col].cat.codes for col in labels.columns]
    label_mat = np.stack(mat_cols).T
    return label_frame, label_mat

def _standardize_covariates(covariates):
    if isinstance(covariates, pd.DataFrame):
        covariate_names = covariates.columns
        covariates = covariates.to_numpy()
    elif isinstance(covariates, np.ndarray):
        if covariates.ndim != 2:
            # Reshape to 2d column vector
            covariates = covariates.reshape((-1, 1))
        n_cov = covariates.shape[1]
        covariate_names = ['cov_%s' % i for i in range(n_cov)]
        covariates = covariates
    elif isinstance(covariates, pd.Series):
        covariate_names = [covariates.name]
        covariates = covariates.to_numpy().reshape((-1, 1))
    else:
        raise ValueError('Covariates must be a pandas DataFrame or Series, or a numpy array')
    return covariates, covariate_names

def _standardize_stratify(stratify, label_frame):
    if stratify is None:
        stratify = [False]*len(label_frame.columns)
    if isinstance(stratify, str):
        stratify = [stratify]
    if not hasattr(stratify, '__len__'):
        stratify = [stratify]
    # Convert to list of logicals
    if isinstance(stratify[0], str):
        stratify = [col in stratify for col in label_frame.columns]
    return np.array(stratify)

def get_levels(labels, stratify=None):
    label_frame, label_mat = _standardize_labels(labels)
    stratify = _standardize_stratify(stratify, label_frame)
    if stratify is None:
        # Assume each column is used to stratify
        stratify = [True]*len(label_frame.columns)
    if any(stratify):
        # Stratify the same way as when computing the matrix to factorize
        stratify_labels = label_frame.iloc[:, stratify]
        label_sets, label_ids = np.unique(label_mat[:, stratify], axis=0, return_inverse=True)
        rows = []
        for label_set in label_sets:
            # Create row
            row = []
            for col_idx, cat_idx in enumerate(label_set):
                cat = stratify_labels.iloc[:, col_idx].cat.categories[cat_idx]
                row.append(cat)
            rows.append(row)
        df = pd.DataFrame(rows)
        colnames = label_frame.columns[stratify]
        df.columns = colnames
    return df

class _RunningCov:
    # Welford algorithm for covariance
    def __init__(self, shape):
        self.n = 0
        self.mean = np.zeros(shape)
        r, c = shape
        self.M = np.zeros((c, r, r))

    def add(self, x):
        self.n += 1
        d1 = x - self.mean
        self.mean += d1 / self.n
        d2 = x - self.mean
        self.M += np.multiply(d1.T[:, :, None], d2.T[:, None, :])

    def cov(self, ddof=1):
        return self.M / (self.n - ddof)

class _RunningVar:
    # Welford algorithm for variance
    def __init__(self, shape):
        self.n = 0
        self.mean = np.zeros(shape)
        self.M2 = np.zeros(shape)

    def add(self, x):
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.M2 += d * (x - self.mean)

    def var(self, ddof=1):
        if self.n <= ddof:
            return np.full_like(self.mean, np.nan)
        return np.maximum(self.M2, 0) / (self.n - ddof)  # guard against round-off

    def std(self, ddof=1):
        return np.sqrt(self.var(ddof))
