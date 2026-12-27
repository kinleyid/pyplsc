
import numpy as np
import pandas as pd
import itertools

from pdb import set_trace

def get_design_for_sorted(group_sizes, n_cond=1):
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

def scale(M, axis=0):
    return (M - M.mean(axis=axis)) / M.std(axis=axis) / np.sqrt(M.shape[axis])

def corr(covs, data, do_scale=True):
    # Compute a rectangular correlation matrix between data and Y
    if do_scale:
        R = scale(covs).T @ scale(data)
    else:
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

def _permute_covariates(labels, permute, rng):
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

def _permute_labels(labels, permute, rng, return_flips=False):
    permuted_labels = labels.copy()
    n_obs, n_levels = labels.shape

    # Vectorized row comparisons
    def rows_equal(arr, row):
        return np.all(arr == row, axis=1)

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

    # Level 0 (special case, cannot have a parent level)
    if permute[0]:
        if n_levels == 1:
            depth = 1
        else:
            depth = 2 # Labels at this level apply to a child level
        clusters = labels[:, :depth]
        unique_clusters, inv = np.unique(clusters, axis=0, return_inverse=True)
        perm = rng.permutation(len(unique_clusters))
        permuted_labels[:, 0] = unique_clusters[perm, 0][inv]   # vectorized remap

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
def cluster_permute(labels, permute, rng, return_cov_perm=False, return_flips=False):
    permuted_labels = labels.copy()
    n_obs, n_levels = labels.shape

    # Vectorized row comparisons
    def rows_equal(arr, row):
        return np.all(arr == row, axis=1)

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

    # Level 0 (special case, cannot have a parent level)
    if permute[0]:
        if n_levels == 1:
            depth = 1
        else:
            depth = 2 # Labels at this level apply to a child level
        clusters = labels[:, :depth]
        unique_clusters, inv = np.unique(clusters, axis=0, return_inverse=True)
        perm = rng.permutation(len(unique_clusters))
        permuted_labels[:, 0] = unique_clusters[perm, 0][inv]   # vectorized remap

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

    # Permute covariates?
    out = (permuted_labels,)
    if return_cov_perm:
        cov_perm = np.arange(n_obs)
        if n_levels == 1:
            # No stratification, just shuffle
            cov_perm = rng.permutation(n_obs)
        else:
            # Shuffle within clusters
            level = n_levels - 1
            parent_cols = labels[:, :level]
            _, parent_inv = np.unique(parent_cols, axis=0, return_inverse=True)
            for idx in range(parent_inv.max() + 1):
                mask = parent_inv == idx
                cov_perm[mask] = cov_perm[mask][rng.permutation(mask.sum())]
        out += (cov_perm,)
    
    # Flip to model baseline?
    if return_flips:
        # flips = rng.choice([-1, 1], len(permuted_labels))
        flips = rng.random(len(permuted_labels)) < 0.5
        out += (flips,)

    return out
'''
'''
def cluster_permute_index(labels, permute, rng, return_flips=False):
    """
    Returns a single permutation index `idx` of shape (n_obs,) that can be
    applied to an entire design matrix -- e.g.
        full_design = np.hstack([labels, covariates])
        full_design[idx]
    -- to jointly shuffle condition labels and covariates.

    Semantics: find the deepest (finest) level flagged True in `permute`.
    That's the granularity at which whole rows get exchanged -- i.e. an
    observation's label(s) at that level and below, plus its covariates,
    move together as a unit. Strata are formed from any *ancestor* levels
    (indices < deepest) that are NOT flagged for permutation, so rows are
    only exchanged within groups that must stay intact (e.g. subject,
    or a higher-level grouping you don't want to test).

    Caveat: this can't reproduce coarse-level relabeling where a label is
    reassigned to unequal-sized child-clusters while their covariates and
    finer labels stay attached to their original rows -- that requires
    per-column permutations, not one shared row index. Use the original
    cluster_permute for that case.
    """
    n_obs, n_levels = labels.shape
    idx = np.arange(n_obs)

    permute_levels = [lvl for lvl, p in enumerate(permute) if p]
    if not permute_levels:
        out = (idx,)
        if return_flips:
            out += (rng.random(n_obs) < 0.5,)
        return out

    deepest = max(permute_levels)

    # Ancestor levels above `deepest` that must stay fixed define the strata
    fixed_levels = [lvl for lvl in range(deepest) if not permute[lvl]]
    if fixed_levels:
        strata_cols = labels[:, fixed_levels]
        _, strata_inv = np.unique(strata_cols, axis=0, return_inverse=True)
    else:
        strata_inv = np.zeros(n_obs, dtype=int)

    for s in np.unique(strata_inv):
        mask = strata_inv == s
        idx[mask] = idx[mask][rng.permutation(mask.sum())]

    out = (idx,)
    if return_flips:
        flips = rng.random(n_obs) < 0.5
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