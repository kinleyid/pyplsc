
import numpy as np
from tqdm import tqdm
from joblib import Parallel, delayed, effective_n_jobs
import pandas as pd
import os, pathlib
import lzma, pickle
import copy

from . import utils, viz

from pdb import set_trace

doc_labels = "Data label array or dataframe of shape (n. observations, n. levels) where n. levels refers to the number of levels at which the data are labeled. The hierarchy of labels moves from left to right---i.e., the broadest classifications should be in the leftmost column and the most granular classifications in the rightmost column. For example: between-subjects conditions would be broader than participants, which would be broader than within-subjects conditions."
class NotFittedError(Exception):
    def __init__(self):
        self.message = '.fit() has not yet been called to fit model'
        super().__init__(self.message)

class BadStrArgError(Exception):
    def __init__(self, argname, provided, allowed):
        self.message = "'%s' is not a valid value for '%s'. Must be one of %s" % (provided, argname, allowed)
        super().__init__(self.message)

def _check_str_arg(argname, provided, allowed):
    if provided not in allowed:
        raise BadStrArgError(argname, provided, allowed)

def load(path):
    """
    Load a model from .xz. This is a thin wrapper around Python's ``lzma`` library.

    Parameters
    ----------
    path : ``str``
        Path to model. If no extension is included, .xz will be added.

    Returns
    -------
    model
        The loaded model.
    """
    
    path = pathlib.Path(path)
    file, ext = os.path.splitext(path)
    if ext == '':
        path = path.with_suffix('.xz')
        basename = os.path.basename(path)
        print('Loading %s' % basename)
    with lzma.open(path, 'rb') as f:
        model = pickle.load(f)
    return model

class BaseClass():
    def __init__(self, svd_method='lapack', boot_stat=None, random_state=None):
        if not isinstance(self, NRM): # svd_method is not applicable to NRMs    
            _check_str_arg('svd_method', svd_method, ('lapack', 'randomized'))
            pass
        # Private attributes for tracking whether permutation testing and bootstrap resampling have been done
        self._fitted = False
        self._reset()
        # Document inheritable attributes in one place; requires initializing many to None but worth it imo
        # Attributes set by __init__()
        self.svd_method = svd_method #: ``str``: SVD method used
        self._setup_svd()
        self.boot_stat = boot_stat #: ``str``: Name of statistic whose distribution is derived during bootstrap resampling.
        self.random_state = random_state #: ``int``: Random state for reproducible permutation and bootstrap resampling.
        # Attributes set by fit()
        self.boot_stat_val_ = None #: ``numpy.ndarray`` Point estimate from initial decomposition of statistic whose distribution is derived during :meth:`bootstrap` resampling. Set by :meth:`fit`.
        self.data_ = None #: ``numpy.ndarray``: Data used to fit model. Set by :meth:`fit`.
        self.data_sals_ = None #: ``numpy.ndarray``: Right saliences/singular vectors used to compute data scores. Shape (n. observed vars, n. latent vars). Set by :meth:`fit`.
        self.design_sals_ = None #: ``numpy.ndarray``: Left saliences/singular vectors used to compute design scores. Shape (n. design saliences, n.latent variables). Set by :meth:`fit`.
        self.n_lv_ = None #: ``int``: Number of latent variables in the model. Set by :meth:`fit`.
        self.singular_vals_ = None #: ``numpy.ndarray``:  Singular values from the singular value decomposition. Set by :meth:`fit`.
        self.variance_explained_ = None #: ``np.ndarray``: Proportion of variance explained by each latent variable pair. Set by :meth:`fit`.
        # Attributes set by permute()
        self.pvals_ = None #: ``numpy.ndarray``: Permutation p values for the latent variable pairs. Set by :meth:`permute`.
        # Attributes set by bootstrap()
        self.boot_stat_ci_ = None #: ``numpy.ndarray``: Confidence interval on stat named by :attr:`boot_stat` derived from bootstrap resampling. CI level is determined by :attr:`confint_level_`. Set by :meth:`bootstrap`.
        self.confint_level_ = None #: ``float``: Level of confidence interval on stat named by :attr:`boot_stat` to derive during bootstrap resampling (e.g., 0.95). Set by :meth:`bootstrap`.
        self.data_sals_std_ = None #: ``numpy.ndarray``: Standard deviations of data saliences (:attr:`data_sals_`) multiplied by singular values (:attr:`sing_vals_`), as estimated during bootstrap resampling. Set by :meth:`bootstrap`.
        self.data_sals_z_ = None #: ``numpy.ndarray``: Data saliences (:attr:`data_sals_`) multiplied by singular values (:attr:`data_sals_`), divided by the standard deviation of these quantities as estimated during bootstrap resampling. Set by :meth:`bootstrap`.
        self.n_boot_ = None #: ``int``: Number of bootstrap resamples used. Set by :meth:`bootstrap`.
        if boot_stat is None:
            # Fill in with defaults
            if self._has_covariates:
                self.boot_stat = 'score-covariate-corr'
            else:
                if self.mean_center:
                    self.boot_stat = 'condwise-scores-centred'
                else:
                    self.boot_stat = 'condwise-scores'
                    
    def _reset(self):
        # Reset variables that track whether perm_done and boot_done
        self._perm_done = False
        self._boot_done = False
    def _setup_data(self, data):
        # Add data_ as a property
        valid_data = True
        if not isinstance(data, np.ndarray):
            valid_data = False
        else:
            data = data.copy()
            if data.ndim == 1:
                # Reshape to column array
                data = data.reshape((len(data), 1))
            elif data.ndim != 2:
                valid_data = False
        if not valid_data:
            raise ValueError('data must be a 1- or 2-dimensional numpy array')
        self.data_ = data
        self.n_var_ = data.shape[1]
    def _setup_labels(self, labels, stratify):
        label_frame, label_mat = utils._standardize_labels(labels)
        if stratify is None:
            # Assume all labels are for stratification
            stratify = [True] * len(label_frame.columns)
        # Check that each observation can be uniquely identified
        unique_clusters = np.unique(label_mat, axis=0)
        if len(unique_clusters) == 1:
            raise ValueError('Data are not stratified')
        if len(unique_clusters) < len(labels):
            # Need an "obs" column to uniquely identify
            if 'obs' in labels:
                raise ValueError('Individual observations cannot be uniquely identified under the current data labels. Consider adding a final "obs" column populated by np.arange(num_rows) and not used for stratification')
            else:
                label_frame['obs'] = np.arange(len(labels))
                label_frame, label_mat = utils._standardize_labels(label_frame)
                # Re-do stratification
                stratify.append(False)
        self.label_frame_ = label_frame
        self.label_mat_ = label_mat
        return stratify
    def _setup_stratification(self, stratify):
        # Set up attributes that determine how data will be stratified
        self.stratify_ = utils._standardize_stratify(stratify, self.label_frame_)
        self.resample_ = ~self.stratify_ # TODO: set as needed
        self.permute_ = self.stratify_
    def _setup_svd(self):
        if self.svd_method == 'lapack':
            from numpy.linalg import svd as lapack_svd
            self._svd_func = lapack_svd
        elif self.svd_method == 'randomized':
            from sklearn.utils.extmath import randomized_svd
            self._svd_func = randomized_svd
    def _svd(self, M, compute_uv=True):
        # Single function to perform svd using the specified method
        if self.svd_method == 'lapack':
            if compute_uv:
                u, s, v = self._svd_func(M, full_matrices=False, compute_uv=True)
            else:
                s = self._svd_func(M, full_matrices=False, compute_uv=False)
        elif self.svd_method == 'randomized':
            u, s, v = self._svd_func(M, n_components=len(M))
        if self.rank_ is not None:
            s[self.rank_:] = 0
        if compute_uv:
            out = u, s, v.T
        else:
            out = s
        return out
    def _initial_decomposition(self, to_factorize):
        # Initial fit and add various attributes
        u, s, v = self._svd(to_factorize)
        self.singular_vals_ = s
        self.n_lv_ = len(s)
        self.variance_explained_ = s**2 / sum(s**2)
        self.design_sals_ = u
        self.data_sals_ = v
        self._fitted = True
    def _recompose(self):
        # Inverse of decompose
        u, s, v = self.design_sals_, self.singular_vals_, self.data_sals_
        return u * s @ v.T
    def _pre_decompose(self, data=None, verbose=True):
        if data is None and hasattr(self, '_raw_usv'):
            us, v = self._raw_usv # Rerieve from earlier
        else:
            store = False
            if data is None:
                data = self.data_
                store = True
            if verbose:
                print('Decomposing data...', end='')
            u, s, vT = np.linalg.svd(data, full_matrices=False)
            if verbose:
                print('done')
            us = u @ np.diag(s)
            v = vT.T
            if store:
                self._raw_usv = (us, v) # Store for later
        return us, v
    def summary(self):
        """
        Summarize the model.

        Returns
        -------
        :class:`pandas.DataFrame`
            Data frame with one row per latent variable pair containing the singular value, proportion variance explained, and significance if computed.

        Examples
        --------
        >>> df = mod.summary()
        >>> mod.summary().to_csv('summary.csv')
        """
        df = pd.DataFrame({
            'LV index': range(self.n_lv_),
            'singular value': self.singular_vals_,
            'variance explained': self.variance_explained_})
        if self._perm_done:
            pvals = self.pvals_
        else:
            pvals = float('nan')
        df['p value'] = pvals
        return df
    def flip_signs(self, lv_idx=None):
        """
        Flips the signs of one or more latent variables (i.e. the signs of the saliences), to aid with interpretation.

        Parameters
        ----------
        lv_idx : indexer
            The index or indices of latent variables whose signs should be flipped. If ``None`` (default), signs are flipped for all latent variables.

        Examples
        --------
        >>> mod.flip_signs() # Flip all signs
        >>> mod.flip_signs(0) # Flip signs for the first latent variable
        >>> mod.flip_signs([0, 1]) # Flip signs for the first two latent variables

        """
        if not self._fitted:
            raise NotFittedError()
        if lv_idx is None:
            lv_idx = range(self.n_lv_)
        self.design_sals_[:, lv_idx] *= -1
        self.data_scores_[:, lv_idx] *= -1 # These are just computed once so need to be reversed
        self.design_scores_[:, lv_idx] *= -1 # These are just computed once so need to be reversed
        self.data_sals_[:, lv_idx] *= -1
        self.boot_stat_val_[:, lv_idx] *= -1
        if self._boot_done:
            self.data_sals_z_[:, lv_idx] *= -1
            self.boot_stat_ci_[..., lv_idx] *= -1
            self.boot_stat_ci_[..., lv_idx] = self.boot_stat_ci_[..., lv_idx][[1, 0], ...]
    def transform(self, data=None, lv_idx=None):
        """
        Compute data scores, i.e., coordinates of array data in the new basis defined by the data saliences. This is done by multiplying a data array by the data saliences (the :attr:`data_sals_` property)

        Parameters
        ----------
        data : numpy.ndarray, optional
            Data to transform. The default is ``None``, which yields scores for the data on which the model was fit (the :attr:`data_` property).
        lv_idx : indexer, optional
            Index of latent variable(s) for which to compute scores. The default is ``None``, which computes scores for all latent variables.

        Returns
        -------
        data_scores : numpy.ndarray
            A 2D array of scores where rows correspond to different observations and columns correspond to different latent variables.

        Examples
        --------
        >>> scores = mod.transform() # Get scores for data used to fit model
        >>> scores = mod.transform(new_data) # Get scores for new data
        """
        if not self._fitted:
            raise NotFittedError()
        if data is None:
            data = self.data_
        sals = self.data_sals_
        if lv_idx is not None:
            sals = sals[:, lv_idx]
        data_scores = data @ sals
        return data_scores
    def _get_design_sal_labels(self):
        if any(self.stratify_):
            df = utils.get_levels(self.label_frame_, self.stratify_)
            if self._has_covariates:
                subtables = []
                for i, row in df.iterrows():
                    subtable = []
                    for cov in self.covariate_names_:
                        row = row.copy()
                        row['covariate'] = cov
                        subtable.append(row.to_frame().T)
                    subtable = pd.concat(subtable)
                    subtables.append(subtable)
                df = pd.concat(subtables)
                df = df.reset_index(drop=True)
        else:
            if self._has_covariates:
                df = pd.DataFrame({'covariate': self.covariate_names_})
            elif not self.mean_center:
                df = pd.DataFrame({'Placeholder': ['(Intercept)']})
            else:
                raise ValueError('No stratification by condition, and no intercept.')
        return df
    def get_model_frame(self, with_covariates=True):
        """
        Get the model frame containing per-observation labels and optionally including any covariates, as a dataframe.

        Parameters
        ----------
        with_covariates : bool, optional
            Specifies whether to include covariates. The default is ``True``.

        Returns
        -------
        ``pd.DataFrame``
            Design matrix as a dataframe
        """
        df = self.label_frame_.copy()
        if self._has_covariates:
            if with_covariates:
                for i, cov in enumerate(self.covariate_names_):
                    df[cov] = self.covariates_[:, i]
        return df
    def get_scores_frame(self, lv_idx=None, with_covariates=True):
        """
        Get dataframe containing design and data scores for each observation in :attr:`data_`, alongside condition information from the data labels.

        Parameters
        ----------
        lv_idx : indexer, optional
            Index of latent variable(s) for which to include design and data scores. The default is ``None``, which includes scores for all latent variables.
        with_covariates : bool, optional
            Specifies whether to include covariates in the output. The default is ``True``.

        Returns
        -------
        df : pandas.dataframe
            Dataframe containing design and data scores for each observation.
            
        Notes
        -----
        Data is in long format, with a column specifying the latent variable corresponding to each score.
            
        Examples
        --------
        >>> mod.get_scores_frame().to_csv('scores.csv')
        """
        if not self._fitted:
            raise NotFittedError()
        if lv_idx is None:
            lv_idx = list(range(self.n_lv_))
        else:
            try:
                len(lv_idx)
            except:
                lv_idx = [lv_idx]
        lv_idxs = lv_idx
        lv_subdfs = []
        for lv_idx in lv_idxs:
            sub_df = self.get_model_frame(with_covariates=with_covariates)
            sub_df['lv_idx'] = lv_idx
            sub_df['design_score'] = self.design_scores_[:, lv_idx]
            sub_df['data_score'] = self.transform(lv_idx=lv_idx)
            lv_subdfs.append(sub_df)
        df = pd.concat(lv_subdfs)
        df = df.reset_index(drop=True)
        return df
    def permute(self, n_perm=5000, return_dist='tabular-wide', permute_covariates=None, permute_labels=None, flip_signs=None, pre_decompose=True, n_jobs=1, print_prog=True):
        """
        Perform permutation testing to assess the significance of the latent variables. p values become available after running this method through the :attr:`pvals_` property.

        Parameters
        ----------
        n_perm : int, optional
            Number of permutations to operform. The default is ``5000``.
        return_dist : str, optional
            Specifies how the permutation distributions of the singular values should be returned, if at all. These are the distributions used for computing :attr:`p_vals_`.
            
            - ``'tabular-wide'`` (default): Returns a data frame in wide format, with a different column per LV and a different row per permutation.
            - ``'tabular-long'``: Returns a data frame in long format with all singular values in a single column.
            - ``'array'``: Returns an array of size (n. permutations, n. LVs).
            - ``'none'``: Do not return the distribution.
        pre_decompose : bool, optional
            Specifies whether to submit the original data to singular value decomposition prior to resampling and to resample using the resulting coordinates. This comes with an up-front time and memory cost but can dramatically accelerate permutation, especially when there are many more variables than observations. Default is ``'auto'``, which uses this method if possible.
        n_jobs : int, optional
            Number of parallel jobs to deploy to compute permutations. -1 automatically deploys the maximum number of jobs. The default is ``1``.
        print_prog : bool, optional
            Specifies whether to display a progress bar. The default is ``True``.

        Returns
        -------
        null_dist
            If ``return_dist`` is not ``'none'``, this is the 

        Examples
        --------
        >>> mod.permute(n_perm=1000, n_jobs=-1)
        >>> print(mod.pvals_)
        """
        
        # Plan is to move this into the arguments one day, when multiple permutation methods are introduced
        method = 'simultaneous'
        
        if not self._fitted:
            raise NotFittedError()
        if n_perm < 1:
            raise ValueError('n_perm must be a positive integer')
        if permute_covariates is None:
            permute_covariates = self._has_covariates
        if permute_covariates and not self._has_covariates:
            raise ValueError()
        if permute_labels is None:
            permute_labels = True
        if flip_signs is None:
            if not self._has_covariates:
                if not self.mean_center:
                    flip_signs = True
        if permute_covariates and flip_signs:
            raise Warning('It does not make sense to flip signs for models with covariates.')
        silent = not print_prog
        # Pre-generate permutations
        perms = self._get_permutations(n_perm=n_perm,
                                       permute_covariates=permute_covariates,
                                       permute_labels=permute_labels,
                                       flip_signs=flip_signs,
                                       n_jobs=n_jobs,
                                       silent=silent)
        def get_perm_singvals(perms, desc):
            return Parallel(n_jobs=n_jobs)(
                delayed(self._single_permutation)(**perm, method=method)
                for perm in tqdm(perms, desc=desc, disable=silent)
            )
        if method == 'deflate':
            raise NotImplementedError() # Will implement this someday
            """
            pvals = np.nan*np.array([0]*self.n_lv_)
            for component in range(self.rank_):
                self._set_data_to_permute(method, component)
                perm_singvals = get_perm_singvals(perms, desc='Permuting comp. %s' % component)
                '''
                perm_singvals = Parallel(n_jobs=n_jobs)(
                    delayed(self._single_permutation)(*perm, method=method)
                    for perm in tqdm(perms, desc=desc, disable=silent)
                )
                '''
                # Only take the top compoment
                null_dist = np.stack(perm_singvals)
                null_dist = null_dist[:, 0]
                pvals[component] = (np.sum(null_dist >= self.singular_vals_[component], axis=0) + 1) / (n_perm + 1)
            """
        elif method == 'simultaneous':
            self._set_data_to_permute(method=method,
                                      pre_decompose=pre_decompose,
                                      permute_labels=permute_labels) # PLSC models need to know whether labels are permuted in order to determine whether it's worth scaling so that correlations can be computed as simple dot products
            perm_singvals = get_perm_singvals(perms, desc='permuting')
            null_dist = np.stack(perm_singvals)
            pvals = self._compute_pvals(observed=self.singular_vals_,
                                        null_dist=null_dist)
            # Nullify p vals based on the rank of the matrix being decomposed
            if self.rank_ is not None:
                pvals[self.rank_:] = np.nan
        self.pvals_ = pvals
        self._perm_done = True
        if return_dist != 'none':
            if return_dist == 'array':
                out = null_dist
            elif return_dist == 'tabular-wide':
                out = pd.DataFrame(null_dist,
                                   columns=['lv_%s' % lv_idx for lv_idx in range(self.n_lv_)])
                out.insert(0, 'perm_idx', range(n_perm))
            elif return_dist == 'tabular-long':
                out = pd.DataFrame({
                    'perm_idx': np.repeat(range(n_perm), self.n_lv_),
                    'lv_idx': list(range(self.n_lv_))*n_perm,
                    'singular_value': null_dist.flatten()})
            return out
    def _compute_pvals(self, observed, null_dist):
        n_perm = len(null_dist)
        pvals = (np.sum(null_dist >= observed, axis=0) + 1) / (n_perm + 1)
        return pvals
    def _get_permutations(self, n_perm, permute_labels, permute_covariates, flip_signs, n_jobs, silent):
        rng = np.random.default_rng(self.random_state)
        perms = []
        # kwargs passed to permutation functions
        kwargs = dict(labels=self.label_mat_,
                      permute=self.permute_,
                      rng=rng)
        for perm_i in tqdm(range(n_perm), desc='Getting permutations', disable=silent):
            perm = {}
            if permute_labels:
                perm['permuted_labels'] = utils._permute_labels(**kwargs)
            if permute_covariates:
                perm['covariate_permutation'] = utils._get_covariate_permutation(**kwargs)
            if flip_signs:
                perm['sign_flips'] = utils._get_sign_flips(**kwargs)
            perms.append(perm)
        '''
        ss = np.random.SeedSequence(self.random_state)
        child_sequences = ss.spawn(n_perm)
        perms = [{} for _ in n_perm]
        if permute_labels:
            permuted_labels = Parallel(n_jobs=n_jobs)(
                delayed(utils._permute_labels)(self.label_mat_,
                                               self.permute_,
                                               np.random.default_rng(child_seq))
                for child_seq in tqdm(child_sequences, desc='Permuting labels', disable=silent)
            )
            for perm_i in range(n_perm):
                perms[perm_i]['permuted_labels'] = permuted_labels[perm_i]
        if permute_covariates:
            cov_perms = Parallel(n_jobs=n_jobs)(
                delayed(utils._get_cov_perm)(self.label_mat_,
                                             self.permute_,
                                             np.random.default_rng(child_seq))
                for child_seq in tqdm(child_sequences, desc='Getting covariate permutations', disable=silent)
            )
            for perm_i in range(n_perm):
                perms[perm_i]['covariate_permutation'] = cov_perms[perm_i]
        if flip_signs:
            
        if self._has_covariates:
            perm_func = utils._permute_covariates
            kwargs = {}
        else:
            perm_func = utils._permute_labels
            kwargs = dict(return_flips=self._test_intercept)
        perms = Parallel(n_jobs=n_jobs)(
            delayed(perm_func)(self.label_mat_,
                               self.permute_,
                               np.random.default_rng(child_seq),
                               **kwargs)
            for child_seq in tqdm(child_sequences, desc='Getting permutations', disable=silent)
        )
        '''
        '''
        rng = np.random.default_rng(self.random_state)
        seeds = rng.integers(0, 2**31, size=n_perm)
        perms = Parallel(n_jobs=n_jobs)(
            delayed(utils.cluster_permute)(self.label_mat_,
                                           self.stratify_,
                                           rng,
                                           return_cov_perm=self._has_covariates)
            for _ in tqdm(perms, desc='Getting permutations', disable=silent)
        )
        perms = [
            utils.cluster_permute(self.label_mat_,
                                  self.stratify_,
                                  rng,
                                  return_cov_perm=self._has_covariates)
            for perm_n in tqdm(range(n_perm), desc='Getting permutations', disable=silent)
        ]
        '''
        return perms
    def bootstrap(self, n_boot=5000, confint_level=0.95, pre_decompose='auto', alignment_method='no-svd', return_dist='tabular-wide', n_jobs=1, print_prog=True):
        """
        Perform (stratified) bootstrap resampling to assess the reliability of the data saliences.

        Parameters
        ----------
        n_boot : int, optional
            Number of bootstrap resamples to compute. The default is ``5000``.
        confint_level : float, optional
            The confidence level of the quantile-based confidence intervals to compute. The default is ``0.95``.
        alignment_method : string, optional
            Method to be used for aligning recomputed data saliences with original data saliences. Must be one of:
            
            - ``'rotate-design-sals'`` (default): Find the rotation that solves the orthogonal procrustes problem to align the recomputed and original design saliences, then apply this to the recomputed data saliences. This is the what is computed in the original Matlab version of PLS.
            - ``'rotate-data-sals'``: Find the rotation that solves the orthogonal procrustes problem to align the recomputed and original data saliences, then apply this to the recomputed data saliences.
            - ``'flip-design-sals'``: Find the set of sign flips that ensures the inner product of the recomputed and original design saliences are positive, then apply these sign flips to the recomputed data saliences.
            - ``'flip-data-sals'``: Find the set of sign flips that ensures the inner product of the recomputed and original data saliences are positive, then apply these sign flips to the recomputed data saliences.
            - ``'no-alignment'``: Perform no alignment.
            - ``'no-svd'``: Perform no SVD on the resampled data. Instead, multiply the resampled data by the design saliences.
        return_dist : str, optional
            Specifies how the bootstrap distribution should be returned. This is the distribution used for estimating quantile-based confidence intervals.
            
            - ``'tabular-wide'`` (default): Returns a data frame in wide format, with a different column per condition/covariate and a different row per LV and resample.
            - ``'tabular-long'``: Returns a data frame in long format with all values of ``boot_stat`` in a single column.
            - ``'tabular-pivot'``: Returns the pivot table used to compute the wide format from the long format.
            - ``'array'``: Returns an array of size (n. bootstrap resamples, n. design sals, n. LVs).
            - ``'none'``: Do not return the distribution.
        pre_decompose : bool, optional
            Specifies whether to submit the original data to singular value decomposition prior to resampling and to resample using the resulting coordinates. This comes with an up-front time and memory cost but can dramatically accelerate permutation, especially when there are many more variables than observations. Default is ``'auto'``, which uses this method if possible.
        n_jobs : int, optional
            Number of parallel jobs to deploy to compute permutations. -1 automatically deploys the maximum number of jobs. The default is ``1``.
        print_prog : bool, optional
            Specifies whether to display a progress bar. The default is ``True``.

        Returns
        -------
        dist
            If ``return_dist`` is not ``none``, returns the bootstrap distribution of the statistic named by :attr:`boot_stat` in the format specified by ``return_dist``.

        Examples
        --------
        >>> mod.bootstrap(1000, n_jobs=-1)
        >>> print(mod.data_sals_z_)
        >>> print(mod.boot_stat_ci[..., 0]) # Print CI of boot_stat for first LV
        """
        if not self._fitted:
            raise NotFittedError()
        if n_boot < 1:
            raise ValueError('n_boot must be a positive integer')
        _check_str_arg('alignment_method',
                        alignment_method,
                        ('rotate-design-sals', 'rotate-data-sals', 'flip-design-sals', 'flip-data-sals', 'no-alignment', 'no-svd'))
        if pre_decompose == 'auto':
            if self._has_covariates:
                pre_decompose = False
            else:
                pre_decompose = True
        if pre_decompose:
            if self._has_covariates:
                raise ValueError('pre_decompose must be set to False for models with covariates')
        if return_dist:
            _check_str_arg('return_dist',
                            return_dist,
                            ('none', 'array', 'tabular-long', 'tabular-wide', 'tabular-pivot'))
        n_jobs = effective_n_jobs(n_jobs)
        silent = not print_prog
        self.n_boot_ = n_boot
        self.confint_level_ = confint_level
        # Pre-generate bootstrap samples
        boot_idxs = self._get_resamples(n_boot, min_unique=self._min_unique, silent=silent)
        # Run bootstraps in parallel
        # Set up container for boot_stat
        boot_stat_dist = []
        
        if pre_decompose:
            US, V = self._pre_decompose(verbose=not silent)
            self._data_to_resample = US
            accumulator = utils._RunningCov((US.shape[1], self.n_lv_))
        else:
            self._data_to_resample = self.data_
            accumulator = utils._RunningVar(self.data_sals_.shape)
        results = Parallel(n_jobs=n_jobs, prefer="threads", return_as="generator")(
            delayed(self._single_resample)(boot_idx, alignment_method)
            for boot_idx in boot_idxs
        )
        for boot_stat, resampled_data_sals in tqdm(results, total=n_boot, desc='Resampling', disable=silent):
            boot_stat_dist.append(boot_stat)
            accumulator.add(resampled_data_sals)
        # Compute standard deviations for data saliences to get bootstrap ratios
        if pre_decompose:
            C = accumulator.cov()
            std_data_sals = np.sqrt(np.sum((V @ C) * V, axis=-1)).T
        else:
            std_data_sals = accumulator.std()
        self.data_sals_z_ = (self.data_sals_ @ np.diag(self.singular_vals_)) / std_data_sals
        self.data_sals_std_ = std_data_sals
        # Compute confidence intervals for boot stat
        boot_stats = np.stack(boot_stat_dist)
        alpha = 1 - confint_level
        self.boot_stat_ci_ = np.quantile(boot_stats, [alpha/2, 1 - alpha/2], axis=0)
        self._boot_done = True
        # Return boot stats?
        out = None
        if return_dist == 'array':
            out = boot_stats
        else:
            # Construct long table from which other tabular outputs are computed
            sub_dfs = []
            for lv_idx in range(self.n_lv_):
                df = pd.concat([self.design_sal_labels_]*n_boot)
                df.insert(0, 'boot_idx', np.repeat(np.arange(n_boot), len(self.design_sal_labels_)))
                # df = pd.concat([self.design_sal_labels_.copy().assign(boot_idx=boot_idx) for boot_idx in range(n_boot)])
                df['lv_idx'] = lv_idx
                df[self.boot_stat] = boot_stats[:, :, lv_idx].flatten()
                sub_dfs.append(df)
            long = pd.concat(sub_dfs)
            if return_dist == 'tabular-long':
                out = long
            else:
                # Pivot long to wide
                pivot = long.pivot_table(
                    index=['boot_idx', 'lv_idx'],
                    columns=self.design_sal_labels_.columns.to_list(),
                    values=self.boot_stat)
                if return_dist == 'tabular-pivot':
                    out = pivot
                elif return_dist == 'tabular-wide':
                    # Reset index to more easily select, e.g., a specific lv_idx
                    wide = pivot.reset_index()
                    out = wide
        return out
    def _get_resamples(self, n_boot, min_unique, silent):
        rng = np.random.default_rng(self.random_state)
        resamples = []
        for resample_n in tqdm(range(n_boot), desc='Getting resamples', disable=silent):
            validated = False
            while not validated:
                resample = utils.cluster_resample(self.label_mat_,
                                                  self.resample_,
                                                  rng)
                # Check for min unique within stratification levels
                resampled_stratifiers = self.label_mat_[resample][:, self.stratify_]
                unique_labels, label_ids = np.unique(resampled_stratifiers, axis=0, return_inverse=True)
                # Assume valid, break on first invalid resample
                validated = True
                for label_id in range(len(unique_labels)):
                    obs_id = resample[label_ids == label_id]
                    if len(np.unique(obs_id)) < min_unique:
                        validated = False
                        break
            resamples.append(resample)
        return resamples        
    def _get_resampled_scaled_data_sals(self, to_factorize, method):
        if method == 'no-svd':
            # Compute V S = X^T U
            out = to_factorize.T @ self.design_sals_
        else:
            # Compute resampled SVD
            u, s, v = self._svd(to_factorize, compute_uv=True)
            out = self._align(u, s, v, method)
        return out
    def _align(self, u, s, v, method):
        from scipy.linalg import orthogonal_procrustes
        if method == 'rotate-data-sals':
            A, _ = orthogonal_procrustes(v, self.data_sals_, check_finite=False)
        elif method == 'rotate-design-sals':
            A, _ = orthogonal_procrustes(u, self.design_sals_, check_finite=False)
        elif method == 'flip-data-sals':
            A = np.sign(np.diag(v.T @ self.data_sals_))
        elif method == 'flip-design-sals':
            A = np.sign(np.diag(u.T @ self.design_sals_))
        elif method == 'no-align':
            A = np.diag([1]*self.n_lv_)
        aligned = v*s @ A
        return aligned
    def get_boot_stat_frame(self, lv_idx=None, ci='minmax'):
        """
        Get :attr:`boot_stat` as a dataframe, including upper and lower confidence limits if bootstrap resampling has been done.

        Parameters
        ----------
        lv_idx : indexer, optional
            Index of latent variable the dataframe should cover. The default is ``None``, which yields a dataframe covering all latent variables.
        ci : str, optional
            Specifies how to get confidence interval values. 'minmax' gives the actual minimum and maximum values that define the interval (useful for ggplot); 'len' gives the lengths of the upper and lower portions of the interval (useful for matplotlib).

        Returns
        -------
        df : pandas.dataframe
            :attr:`boot_stat` as a dataframe.

        """
        if not self._fitted:
            raise NotFittedError()
        if lv_idx is None:
            lv_idx = range(self.n_lv_)
        elif isinstance(lv_idx, int):
            lv_idx = [lv_idx]
        _check_str_arg('ci', ci, ['minmax', 'len'])
        # Fixed boot_stat values
        lvwise_dfs = []
        for curr_lv_idx in lv_idx:
            lv_df = self.design_sal_labels_.copy()
            lv_df['lv_idx'] = curr_lv_idx
            lv_df['stat'] = self.boot_stat_val_[:, curr_lv_idx]
            # Bootstrap CIs?
            if self._boot_done:
                val = self.boot_stat_val_[:, curr_lv_idx]
                lo = self.boot_stat_ci_[0, :, curr_lv_idx]
                hi = self.boot_stat_ci_[1, :, curr_lv_idx]
                if ci == 'minmax':
                    lv_df['L_CI'] = lo
                    lv_df['U_CI'] = hi
                elif ci == 'len':
                    lv_df['L_CI'] = val - lo
                    lv_df['U_CI'] = hi - val
            lvwise_dfs.append(lv_df)
        df = pd.concat(lvwise_dfs)
        return df
    def get_boot_stat_yerr(self, lv_idx):
        """
        Get yerr for statistic named by :attr:`boot_stat` that can be passed to a matplotlib bar plot.

        Parameters
        ----------
        lv_idx : int
            Integer indexing the latent variable of interest.

        Returns
        -------
        yerr : numpy.ndarray
            2D array with shape (2, n. design saliences) that can be passed to matplotib's pyplot.bar() as the yerr= argument.

        Examples
        --------
        >>> # Make bar plot of boot_stat
        >>> x = mod.design_sal_labels_['between']
        >>> lv_idx = 0 # First latent variable
        >>> height = mod.boot_stat_val_[:, lv_idx]
        >>> yerr = mod.get_boot_stat_yerr(lv_idx)
        >>> matplotlib.pyplot.bar(x=x, height=height, yerr=yerr)
        """
        if not self._fitted:
            raise NotFittedError()
        if not self._boot_done:
            raise ValueError('Bootstrap resampling must be done to obtain confidence intervals')
        est = self.boot_stat_val_[:, lv_idx]
        if len(est.shape) == 2:
            raise ValueError('lv_idx must index a single latent variable')
        ci = self.boot_stat_ci_[..., lv_idx]
        yerr = np.array([ci[1] - est,
                         est - ci[0]])
        return yerr
    def copy(self):
        """
        Create a deep copy of the model. This is a shallow wrapper around ``copy.deepcopy()``

        Returns
        -------
        copy
            Copied model of the same type.
        """
        return copy.deepcopy(self)
    def save(self, path):
        """
        Save a model to .xz using the LZMA algorithm. This is a thin wrapper around Python's ``lzma`` library.

        Parameters
        ----------
        path : ``str``
            Path to model. If no extension is included, .xz will be added.

        Returns
        -------
        None
        """
        
        path = pathlib.Path(path)
        file, ext = os.path.splitext(path)
        if ext == '':
            path = path.with_suffix('.xz')
            basename = os.path.basename(path)
            print('Saving to %s' % basename)
        with lzma.open(path, "wb") as f:
            pickle.dump(self, f)
    def plot_boot_stat(self, lv_idx, ax=None):
        """
        Create a bar plot (including quantile-based confidence interval set by :attr:`confint_level_` if bootstrap resampling has been performed) of the statistic specified by :attr:`boot_stat`.

        Parameters
        ----------
        lv_idx : int
            Index of latent variable to plot.
        ax : matplotlib.axes.Axes, optional
            Axes to plot to. The default is ``None``, in which case a new figure is created.

        Returns
        -------
        matplotlib.figure.Figure
            Figure containing the plot.

        """
        if not isinstance(lv_idx, int):
            raise ValueError('lv_idx must be an integer')
        df = self.get_boot_stat_frame(lv_idx, ci='len')
        mapping = self.design_sal_labels_.columns
        boot_stat_labels = {
            'score-covariate-corr': 'Data score vs covariate correlation',
            'condwise-scores': 'Data score',
            'condwise-scores-centred': 'Data score'}
        ylabel = boot_stat_labels[self.boot_stat]
        return viz.plot_boot_stat(df, mapping, ylabel=ylabel, ax=ax)

class PLSC(BaseClass):
    """
    Class for PLSC models, based on singular value decomposition of cross-correlation matrices stacked by condition.
    
    Parameters
    ----------
    svd_method : str, optional
        Method to use for singular value decomposition. Must be one of:
            
        - ``'lapack'`` (default): use ``numpy.linalg.svd``.
        - ``'randomized'``: use ``sklearn.utils.extmath.randomized_svd``.
    random_state : int, optional
        Random state of model for reproducible premutation and bootstrap resampling. Passed to ``numpy.random.default_rng`` internally. The default is ``None``.
    """
    _min_unique = 2 # For resampling
    _has_covariates = True
    _permute_labels = False
    _z_transform = True
    def __init__(self, svd_method='lapack', random_state=None):
        super().__init__(boot_stat='score-covariate-corr',
                         svd_method=svd_method,
                         random_state=random_state)
    def _setup_covariates(self, covariates):
        covariates, covariate_names = utils._standardize_covariates(covariates)
        self.covariates_ = covariates
        self.covariate_names_ = covariate_names
    def _get_design_scores(self):
        if any(self.stratify_):
            # Scores must be computed per cond
            # Initialize
            design_scores = np.zeros((len(self.covariates_), self.n_lv_), dtype=self.design_sals_.dtype)
            # Align the observations with the design saliences, level-wise
            design_sal_labels = list(self.design_sal_labels_.itertuples(index=False, name=None))
            stratify_labels = self.label_frame_.iloc[:, self.stratify_]
            obs_labels = list(stratify_labels.itertuples(index=False, name=None))
            # Loop over levels of stratifying variables
            for curr_label in set(obs_labels):
                # Find where the observations are at this level, and which design saliences correspond to it
                obs_mask = [i for i, obs_label in enumerate(obs_labels) if obs_label == curr_label]
                sal_mask = [i for i, sal_label in enumerate(design_sal_labels) if sal_label[:-1] == curr_label]
                # Get the sub-matrices of the observed covariates and design saliences
                obs_submat = self.covariates_[obs_mask]
                sal_submat = self.design_sals_[sal_mask]
                # Ensure each covariate is being multiplied by the appropriate salience
                assert all(self.design_sal_labels_['covariate'].iloc[sal_mask] == self.covariate_names_)
                # Multiply them to get the current design scores
                design_scores[obs_mask] = obs_submat @ sal_submat
        else:
            # Much simpler
            design_scores = self.covariates_ @ self.design_sals_
        return design_scores
    def fit(self, data, covariates, labels=None, stratify=None):
        f"""
        Fit a PLSC model.

        Parameters
        ----------
        data : numpy.ndarray
            Data array of shape (n. observations, n. features).
        covariates : numpy.ndarray | pd.DataFrame
            Covariate array or dataframe of shape (n. observations, n. covariates).
        labels : numpy.ndarray | pd.DataFrame
            {doc_labels}
        stratify : numpy.ndarray | list of bool | list of str
            Iterable of booleans of length n. levels, each specifying whether the corresponding column in ``labels`` is used to stratify the data (``True``) or not (``False``). Alternatively, a list of strings specifying the columns in ``labels`` used to stratify the data.

        Returns
        -------
        self : :class:`PLSC`
            PLSC model fit to the data provided.
        
        Examples
        --------
        >>> # Simulate null data
        >>> n_var = 10
        >>> ptptwise_n_trials = [10, 10, 9, 8, 12]
        >>> ptptwise_conds = ['a', 'a', 'b', 'b', 'b']
        >>> data = np.concat([np.random.normal(size=(n_trials, n_var)) for n_trials in ptptwise_n_trials])
        >>> covs = np.concat([np.random.normal(size=(n_trials, 1)) for n_trials in ptptwise_n_trials])
        >>> # Generate labels for between-participants condition, participant IDs, and arbitrary trial indices
        >>> cond_labels = np.concat([cond]*n_trials for cond, n_trials in zip(ptptwise_conds, ptptwise_n_trials)])
        >>> ptpt_ids = np.concat([ptpt_id]*n_trials for ptpt_id, n_trials in enumerate(ptptwise_n_trials)])
        >>> trial_labels = np.arange(np.sum(ptptwise_n_trials))
        >>> labels = pd.DataFrame({{'cond': cond_labels, 'ptpt': ptpt_ids, 'trial': trial_labels}})
        >>> # Stratify only by condition, not by participant or trial
        >>> stratify = [True, False, False]
        >>> # Fit model
        >>> mod = pyplsc.PLSC()
        >>> mod.fit(data=data, labels=labels, covariates=covs, stratify=stratify)
        """
        if labels is None:
            # Assume no stratification
            labels = pd.DataFrame({'obs': range(len(data))})
            stratify = [False]
        # Compute within-participant stacked correlation matrices
        self._setup_data(data)
        stratify = self._setup_labels(labels, stratify)
        self._setup_stratification(stratify)
        self._setup_covariates(covariates)
        R = utils.stratified_corrs(data=self.data_,
                                   covariates=self.covariates_,
                                   labels=self.label_mat_,
                                   stratify=self.stratify_,
                                   z_transform=self._z_transform)
        self.rank_ = np.linalg.matrix_rank(R)
        self._initial_decomposition(R)
        self.design_sal_labels_ = self._get_design_sal_labels()
        self.design_scores_ = self._get_design_scores()
        self.data_scores_ = self.transform()
        # Compute boot stat
        scores = self.transform()
        if self.boot_stat == 'score-covariate-corr':
            self.boot_stat_val_ = utils.stratified_corrs(scores,
                                                         self.covariates_,
                                                         self.label_mat_,
                                                         self.stratify_,
                                                         z_transform=self._z_transform)
        elif self.boot_stat == 'condwise-scores':
            self.boot_stat_val_ = utils.stratified_average(scores,
                                                           self.label_mat_,
                                                           self.stratify_)
        return self
    def _set_data_to_permute(self, method, pre_decompose, permute_labels=False, component=None):
        if method == 'simultaneous':
            if permute_labels:
                # No use pre-scaling, since different sets of 
                self._data_to_permute = self.data_
                self._covs_to_permute = self.covariates_
            else:
                # Scale data within permuted level
                scaled_data = self.data_.copy()
                scaled_covs = self.covariates_.copy()
                masks = utils.get_stratified_corr_masks(self.label_mat_, self.stratify_)
                for mask in masks:
                    scaled_data[mask] = utils.scale(self.data_[mask])
                    scaled_covs[mask] = utils.scale(self.covariates_[mask])
                if pre_decompose:
                    US, V = self._pre_decompose(scaled_data)
                    self._data_to_permute = US # scaled_data
                else:
                    self._data_to_permute = scaled_data
                self._covs_to_permute = scaled_covs
        elif method == 'deflate':
            raise NotImplementedError()
            """
            data = self.data_.copy()
            covs = self.covariates_.copy()
            # Center data within exchangeability blocks
            if len(self.stratify_ == 1):
                data = utils.scale(data)
                covs = utils.scale(covs)
            else:
                unique_labels, label_ids = np.unique(self.label_mat_[:, self.stratify_], axis=0, return_inverse=True)
                for label_id in range(len(unique_labels)):
                    mask = label_ids == label_id
                    data[mask] = utils.scale(data[mask])
                    covs[mask] = utils.scale(covs[mask])
            self._covs_to_permute = covs
            # Deflate data?
            if component == 0:
                self._data_to_permute = data
            else:
                # Deflate data
                data_scores = data @ self.data_sals_[:, :component] @ self.data_sals_[:, :component].T
                self._data_to_permute = data - data_scores
                
            '''
            # Test validity
            R = utils.stratified_corrs(data=self._data_to_permute,
                                       covariates=self._covs_to_permute,
                                       labels=self.label_mat_,
                                       stratify=self.stratify_,
                                       z_transform=self._z_transform,
                                       do_scale=False)
            u, s, v = self._svd(R, compute_uv=True)
            '''
            """
    def _single_permutation(self, permuted_labels=None, covariate_permutation=None, method='simultaneous'):
        # If using deflation method, we'll already have scaled the data and can save time
        do_scale = method != 'deflate'
        '''
        R1 = utils.stratified_corrs(data=self.data_,
                                   covariates=self.covariates_[cov_perm],
                                   labels=self.label_mat_,
                                   stratify=self.stratify_,
                                   z_transform=self._z_transform,
                                   do_scale=do_scale)
        cov_perm = range(len(self.covariates_))
        R2 = utils.stratified_corrs_safe(data=self.data_,
                                        covariates=self.covariates_[cov_perm],
                                        labels=self.label_mat_,
                                        stratify=self.stratify_,
                                        z_transform=self._z_transform,
                                        do_scale=do_scale)
        '''
        if permuted_labels is None:
            labels = self.label_mat_
        else:
            labels = permuted_labels
        if covariate_permutation is None:
            covariates = self._covs_to_permute
        else:
            covariates = self._covs_to_permute[covariate_permutation]
        R = utils.stratified_corrs(data=self._data_to_permute,
                                  covariates=covariates,
                                  labels=labels,
                                  stratify=self.stratify_)
        return self._svd(R, compute_uv=False)
    def _single_resample(self, resample, alignment_method):
        # Compute stacked cormats within ptpts and then average
        resampled_data = self._data_to_resample[resample]
        resampled_covs = self.covariates_[resample]
        resampled_label_mat_ = self.label_mat_[resample]
        R = utils.stratified_corrs(data=resampled_data,
                                   covariates=resampled_covs,
                                   labels=resampled_label_mat_,
                                   stratify=self.stratify_,
                                   z_transform=self._z_transform)
        resampled_data_sals = self._get_resampled_scaled_data_sals(R, alignment_method)
        if self.boot_stat == 'score-covariate-corr':
            boot_stat = R @ self.data_sals_
        else:
            scores = self.transform(resampled_data)
            condwise_scores = utils.stratified_average(scores,
                                                       resampled_label_mat_,
                                                       self.stratify_)
            if self.boot_stat == 'condwise-scores':
                boot_stat = condwise_scores
            elif self.boot_stat == 'condwise-scores-centred':
                boot_stat = utils.mean_center(condwise_scores)
                
        return boot_stat, resampled_data_sals

class BDA(BaseClass):
    """
    Barycentric discriminant analysis model, also known as mean-centered PLS. Used for analyzing condition-wise differences.
    
    Parameters
    ----------
    intercept : bool, optional
        Specifies whether the intercept should be subtracted from the model (i.e., for mean-centered PLS) or included. The default is ``False``, which subtracts the intercept (i.e., performs conventional mean-centered PLS).
    boot_stat : str, optional
        Name of statistic to recompute on each bootstrap resample to get a confidence interval. Must be one of:

        - ``'condwise-scores-centred'`` (default if ``intercept`` is False): Mean-centred condition-wise average data (original or resampled) multiplied by :attr:`data_sals_`. This is the what is computed in the original Matlab version of PLS.
        - ``'condwise-scores'`` (default if ``intercept`` is True): Condition-wise average data (original or resampled) multiplied by :attr:`data_sals_`. 
    svd_method : str, optional
        Method to use for singular value decomposition. Must be one of:
            
        - ``'lapack'`` (default): use ``numpy.linalg.svd``.
        - ``'randomized'``: use ``sklearn.utils.extmath.randomized_svd``.
    random_state : int, optional
        Random state of model for reproducible permutation and bootstrap resampling. Passed to ``numpy.random.default_rng`` internally. The default is ``None``.
    """
    _min_unique = 1 # For resampling
    _has_covariates = False
    def __init__(self, svd_method='lapack', boot_stat=None, random_state=None, mean_center=True):
        self.mean_center = mean_center
        _check_str_arg('boot_stat',
                       boot_stat,
                       (None, 'condwise-scores-centred', 'condwise-scores'))
        super().__init__(svd_method=svd_method, boot_stat=boot_stat, random_state=random_state)
    def _get_design_scores(self):
        if not any(self.stratify_):
            design_scores = np.concat([self.design_sals_]*len(self.data_))
        else:
            # Align individual observations with design saliences
            design_sal_labels = list(self.design_sal_labels_.itertuples(index=False, name=None))
            design_scores = []
            for obs_label in self.label_frame_.iloc[:, self.stratify_].itertuples(index=False, name=None):
                idx = design_sal_labels.index(obs_label)
                design_scores.append(self.design_sals_[idx])
            design_scores = np.stack(design_scores)
        return design_scores
    def _setup_effects(self, effects=None, rm_effects=None):
        if effects is None and rm_effects is None:
            self.effects_ = 'all'
        else:
            columns = list(self.label_frame_.columns[self.stratify_])
            def str_to_idx(effects, columns):
                # Parse effects specified as strings into sets containing column indices
                idx = []
                if isinstance(effects, str):
                    effects = [effects]
                for effect in effects:
                    idx.append([columns.index(e) for e in effect.split(':')])
                idx = [tuple(sorted(i)) for i in idx]
                return idx
            if effects is not None:
                self.effects_ = str_to_idx(effects, columns)
            elif rm_effects is not None: # Guaranteed but helpful to explicitly state
                rm_effects = str_to_idx(rm_effects, columns)
                all_effects = utils.get_combinations(range(len(columns)))
                self.effects_ = list(set(all_effects) - set(rm_effects))
                
    def fit(self, data, labels, stratify=None, effects=None, rm_effects=None):
        """
        Fit a BDA model.

        Parameters
        ----------
        data : numpy.ndarray
            Data array of shape (n. observations, n. features).
        labels : numpy.ndarray | pd.DataFrame
            Data label array or dataframe of shape (n. observations, n. levels) where n. levels refers to the number of levels at which the data are labeled. The hierarchy of labels moves from left to right---i.e., the broadest classifications should be in the leftmost column and the most granular classifications in the rightmost column.
        stratify : numpy.ndarray | list of bool | list of str
            Iterable of booleans of length n. levels, each specifying whether the corresponding column in ``labels`` is used to stratify the observations (``True``) or not (``False``). Alternatively, a list of strings specifying the columns in ``labels`` used to stratify the data.
        effects : str | list of str
            Specifies the effects to be included in the model by naming columns in ``labels``. E.g. suppose labels included columns "between" and "within". To only examine the interaction between these, specify ``include_effects='between:within'``. To include the main effect of ``between`` and the interaction, specify ``include_effects=['between', 'between:within']``. The default is to include all effects.
        rm_effects : str | list of str
            Specifies the effects to be excluded from the model, using the same syntax as ``include_effects``. Note that ``include_effects`` and ``rm_effects`` cannot both be specified. E.g. to remove the main effect of ``between``, specify ``rm_effects='between'``.

        Returns
        -------
        self : :class:`BDA`
            BDA model fit to the data provided.
        
        Examples
        --------
        >>> # Simulate null data
        >>> n_var = 10
        >>> ptptwise_n_trials = [10, 10, 9, 8, 12]
        >>> data = [np.random.normal(size=(n_trials, n_var)) for n_trials in ptptwise_n_trials]
        >>> covs = [np.random.normal(size=(n_trials, 1)) for n_trials in ptptwise_n_trials] 
        >>> # Fit model
        >>> mod = pyplsc.WPLSC()
        >>> mod.fit(data=data, covariates=covs, weighted=True)
        """
        if effects is not None and rm_effects is not None:
            raise ValueError('Only one of include_effects and rm_effects may be specified, not both')
        # Compute within-participant stacked correlation matrices
        self._setup_data(data)
        stratify = self._setup_labels(labels, stratify)
        self._setup_stratification(stratify)
        self._setup_effects(effects, rm_effects)
        M = utils.stratified_average(self.data_,
                                     self.label_mat_,
                                     self.stratify_,
                                     self.effects_)
        if self.mean_center:
            M = utils.mean_center(M)
        self.rank_ = np.linalg.matrix_rank(M)
        self._initial_decomposition(M)
        self.design_sal_labels_ = self._get_design_sal_labels()
        self.design_scores_ = self._get_design_scores()
        self.data_scores_ = self.transform()
        # Compute boot stat
        SM = utils.stratified_average(self.data_scores_,
                                      self.label_mat_,
                                      self.stratify_,
                                      self.effects_)
        if self.boot_stat == 'condwise-scores-centred':
            self.boot_stat_val_ = utils.mean_center(SM)
        elif self.boot_stat == 'condwise-scores':
            self.boot_stat_val_ = SM
        return self
    def _set_data_to_permute(self, method, pre_decompose, component=None, **kwargs):
        if method == 'simultaneous':
            if pre_decompose:
                US, V = self._pre_decompose()
                self._data_to_permute = US
            else:
                self._data_to_permute = self.data_
        elif method == 'deflate':
            raise NotImplementedError()
            """
            if component == 0:
                self._data_to_permute = self.data_
            else:
                data_scores = self.data_ @ self.data_sals_[:, :component] @ self.data_sals_[:, :component].T
                # data_deflated = self.transform() @ self.data_sals_[:, component:].T
                self._data_to_permute = self.data_ - data_scores
            """
        """
        # Test validity
        M = utils.stratified_average(self._data_to_permute,
                                     self.label_mat_,
                                     self.stratify_)
        u, s, v = self._svd(M, compute_uv=True)
        """
    def _single_permutation(self, permuted_labels=None, sign_flips=None, method=None):
        
        if permuted_labels is None:
            labels = self.label_mat_
        else:
            labels = permuted_labels
        
        if sign_flips is None:
            data = self._data_to_permute
        else:
            data = self._data_to_permute.copy()
            data[sign_flips] *= -1
        
        M = utils.stratified_average(data=data,
                                     labels=labels,
                                     stratify=self.stratify_,
                                     effects=self.effects_)
        if self.mean_center:
            M = utils.mean_center(M)
        return self._svd(M, compute_uv=False)
        
    def _single_resample(self, resample, alignment_method):
        # Compute boot stat
        US = utils.stratified_average(self.data_scores_[resample],
                                      self.label_mat_[resample],
                                      self.stratify_,
                                      self.effects_)
        if self.boot_stat == 'condwise-scores':
            boot_stat = US
        elif self.boot_stat == 'condwise-scores-centred':
            boot_stat = utils.mean_center(US)
        
        # Compute data sals
        M = utils.stratified_average(self._data_to_resample[resample],
                                     self.label_mat_[resample],
                                     self.stratify_,
                                     self.effects_)
        if self.mean_center:
            M = utils.mean_center(M)
            
        resampled_data_sals = self._get_resampled_scaled_data_sals(M, alignment_method)
        
        return boot_stat, resampled_data_sals
    
class NRM(BaseClass):
    """
    Non-rotated model, used for analyzing condition-wise differences via planned contrasts.
    
    Parameters
    ----------
    boot_stat : str, optional
        Name of statistic to recompute on each bootstrap resample to get a confidence interval. Must be one of:

        - ``'condwise-scores-centred'`` (default): Mean-centred condition-wise average data (original or resampled) multiplied by :attr:`data_sals_`. This is the what is computed in the original Matlab version of PLS.
        - ``'condwise-scores'``: Condition-wise average data (original or resampled) multiplied by :attr:`data_sals_`. 
    random_state : int, optional
        Random state of model for reproducible premutation and bootstrap resampling. Passed to ``numpy.random.default_rng`` internally. The default is ``None``.
    """
    _min_unique = 1 # For resampling
    _has_covariates = False
    def __init__(self, boot_stat=None, random_state=None, mean_center=True):
        self.mean_center = mean_center
        super().__init__(svd_method=None, boot_stat=boot_stat, random_state=random_state)
    def _setup_contrasts(self, contrasts, normalize):
        # Set contrasts to evaluate.
        if self.data_ is None:
            raise ValueError('Data must be set with the set_data method before contrasts can be set')
        if isinstance(contrasts, pd.DataFrame) or isinstance(contrasts, pd.Series):
            contrasts = contrasts.to_numpy()
        elif isinstance(contrasts, list):
            # Single-level or nested list?
            if isinstance(contrasts[0], list):
                contrasts = np.array(contrasts).T
            else:
                contrasts = np.array(contrasts).reshape((-1, 1))
        # Cast to float
        contrasts = np.float64(contrasts)
        n_contrs = len(contrasts)
        n_conds = len(self.design_sal_labels_)
        if n_contrs != n_conds:
            raise ValueError('Number of values in contrasts (%s) does not match the number of condition-wise averages (%s)' % (n_contrs, n_conds))
        if normalize:
            norms = np.linalg.norm(contrasts, axis=0)
            contrasts /= norms
        self.contrasts = contrasts
        self.design_sals_ = contrasts
    def _get_design_scores(self):
        if not any(self.stratify_):
            design_scores = np.concat([self.design_sals_]*len(self.data_))
        else:
            # Align individual observations with design saliences
            design_sal_labels = list(self.design_sal_labels_.itertuples(index=False, name=None))
            design_scores = []
            for obs_label in self.label_frame_.iloc[:, self.stratify_].itertuples(index=False, name=None):
                idx = design_sal_labels.index(obs_label)
                design_scores.append(self.design_sals_[idx])
            design_scores = np.stack(design_scores)
        return design_scores
    def _initial_contrast(self, M):
        norms, sals = self._apply_contrasts(M)
        self.data_sals_ = sals
        self.singular_vals_ = norms
        self.n_lv_ = len(norms)
        self._fitted = True
    def fit(self, data=None, labels=None, stratify=None, contrasts=None, normalize=True):
        """
        Fit an NRM.
        
        Parameters
        ----------
        data : numpy.ndarray
            Data array of shape (n. observations, n. features).
        labels : numpy.ndarray | pd.DataFrame
            Data label array or dataframe of shape (n. observations, n. levels) where n. levels refers to the number of levels at which the data are labeled. The hierarchy of labels moves from left to right---i.e., the broadest classifications should be in the leftmost column and the most granular classifications in the rightmost column.
        stratify : numpy.ndarray | list of bool | list of str
            Iterable of booleans of length n. levels, each specifying whether the corresponding column in ``labels`` is used to stratify the data (``True``) or not (``False``). Alternatively, a list of strings specifying the columns in ``labels`` used to stratify the data.
        contrasts : numpy.ndarray | list | list of lists
            An array of contrasts of shape (n. design saliences, n. contrasts), a single list of length (n. design saliences) (for a single contrast), or list of contrasts, each one a list of length (n. design saliences).
        normalize : bool
            Specifies whether the contrasts should be divided by their norm. The default is ``True``.
        
        Returns
        -------
        self : :class:`NRM`
            NRM model after fitting.
        
        """
        self._setup_data(data)
        stratify = self._setup_labels(labels, stratify)
        self._setup_stratification(stratify)
        self.design_sal_labels_ = self._get_design_sal_labels()
        self._setup_contrasts(contrasts, normalize)
        M = utils.stratified_average(self.data_,
                                     self.label_mat_,
                                     self.stratify_)
        if self.mean_center:
            M = utils.mean_center(M)
        self.rank_ = None
        self._initial_contrast(M)
        self.design_scores_ = self._get_design_scores()
        self.data_scores_ = self.transform()
        # Compute boot stat
        SM = utils.stratified_average(self.data_scores_,
                                      self.label_mat_,
                                      self.stratify_)
        if self.boot_stat == 'condwise-scores-centred':
            self.boot_stat_val_ = utils.mean_center(SM)
        elif self.boot_stat == 'condwise-scores':
            self.boot_stat_val_ = SM
        return self
    def _apply_contrasts(self, M, return_contrasts=True):
        contrs = M.T @ self.contrasts
        norms = np.linalg.norm(contrs, axis=0).flatten()
        if return_contrasts:
            return norms, contrs/norms
        else:
            return norms
    def _set_data_to_permute(self, method, pre_decompose, component=None, **kwargs):
        if pre_decompose:
            US, V = self._pre_decompose()
            self._data_to_permute = US
        else:
            self._data_to_permute = self.data_
    def _single_permutation(self, permuted_labels=None, sign_flips=None, **kwargs):
        
        if permuted_labels is None:
            labels = self.label_mat_
        else:
            labels = permuted_labels
        
        if sign_flips is None:
            data = self._data_to_permute
        else:
            data = self._data_to_permute.copy()
            data[sign_flips] *= -1
        
        M = utils.stratified_average(data=data,
                                     labels=labels,
                                     stratify=self.stratify_)
        if self.mean_center:
            M = utils.mean_center(M)
            
        return self._apply_contrasts(M, return_contrasts=False)
    
    def _single_resample(self, resample, alignment_method=None):
        # Apply resample
        resampled_data = self._data_to_resample[resample]
        resampled_label_mat_ = self.label_mat_[resample]
        # Compute cond-wise averages
        M = utils.stratified_average(resampled_data,
                                     resampled_label_mat_,
                                     self.stratify_)
        if self.mean_center:
            M = utils.mean_center(M)
        # Apply contrasts
        _, resampled_data_sals = self._apply_contrasts(M)
        resampled_data_sals @= np.diag(self.singular_vals_)
        # Compute boot stat
        scores = self.transform(resampled_data)
        SM = utils.stratified_average(scores,
                                      resampled_label_mat_,
                                      self.stratify_)
        if self.boot_stat == 'condwise-scores-centred':
            boot_stat = utils.mean_center(SM)
        elif self.boot_stat == 'condwise-scores':
            boot_stat = SM
        return boot_stat, resampled_data_sals

class KCons(BDA):
    def __init__(self, k=None, stat='singval', *args, **kwargs):
        self.k = k
        _check_str_arg('stat',
                        stat,
                        ('singval', 'inner-sum', 'inner-mean'))
        self.stat = stat
        super().__init__(*args, **kwargs)
    def _diametrical_cluster(self, X, n_init=1, n_iter=100, normalize=False):
        # Based loosely on https://doi.org/10.1093/bioinformatics/btg209
        rng = np.random.default_rng(self.random_state)
        k = self.k
        norms = np.linalg.norm(X, axis=0)
        Xn = X / norms
        probs = norms / norms.sum()
        # Initialize best score, labels, and singular values
        best = (-float('inf'), None, None)
        for init_n in range(n_init):
            # Initialize cluster templates
            template_idx = rng.choice(X.shape[1], k,
                                      p=probs,
                                      replace=False)
            templates = Xn[:, template_idx].copy() / norms[template_idx]
            labels, old_labels = None, None
            for iter_n in range(n_iter):
                # Find nearest template per observation
                sims = np.abs(templates.T @ X)
                labels = sims.argmax(axis=0)
                if old_labels is not None and np.array_equal(labels, old_labels):
                    # Exit if no change to labels
                    break
                else:
                    # Update labels
                    old_labels = labels
                # Compute new templates via cluster-wise SVD
                for label in range(k):
                    idx = labels == label
                    X_cluster = X[:, idx]
                    if X_cluster.shape[1] == 0: # re-seed empty cluster
                        template_idx = rng.choice(X.shape[1], 1, p=probs)[0]
                        templates[:, label] = Xn[:, template_idx].copy()
                    else:
                        # Get new singular vector
                        u, s, v = self._svd(X_cluster, compute_uv=True)
                        templates[:, label] = u[:, 0]
            # Compute score for this solution
            # as sum of similarities to templates
            sims = np.abs(templates.T @ X)
            sims_to_templates = sims.max(axis=0)
            score = np.sum(sims_to_templates**2)
            if score > best[0]:
                best = (score, labels, templates)
        # Re-order outputs for convenience
        score, labels, templates = best
        return labels, templates, score
    def _cluster_decomp(self, M, cluster_labels=None, compute_uv=True):
        if cluster_labels is None:
            cluster_labels = self.cluster_labels_
        u = np.empty((M.shape[0], self.k), dtype=M.dtype)
        s = np.empty((self.k,), dtype=M.dtype)
        v = np.zeros((M.shape[1], self.k), dtype=M.dtype)
        for label in range(self.k):
            idx = cluster_labels == label
            M_cluster = M[:, idx]
            if M_cluster.shape[1] == 0:
                set_trace()
            ui, si, vi = self._svd(M_cluster, compute_uv=True)
            u[:, label] = ui[:, 0]
            v[idx, label] = vi[:, 0]
            if self.stat == 'singval':
                s[label] = si[0]
            else:
                sims = np.abs(u[:, label].T @ M_cluster)
                if self.stat == 'inner-sum':
                    s[label] = sims.sum()
                elif self.stat == 'inner-mean':
                    s[label] = sims.mean()
        if compute_uv:
            out = (u, s, v)
        else:
            out = s
        return out
    def _sort_clusters(self, M, cluster_labels):
        u, s, v = self._cluster_decomp(M, cluster_labels)
        # Sort in descending order
        sort_idx = np.argsort(-s)
        # Reorder templates
        u = u[:, sort_idx]
        # Use to relabel
        sims = np.abs(u.T @ M)
        cluster_labels = sims.argmax(axis=0)
        return cluster_labels
    def _initial_decomposition(self, M):
        cluster_labels, _, score = self._diametrical_cluster(M)
        self.cluster_score_ = score
        cluster_labels = self._sort_clusters(M, cluster_labels)
        u, s, v = self._cluster_decomp(M, cluster_labels=cluster_labels)
        self.cluster_labels_ = cluster_labels
        self.singular_vals_ = s
        self.n_lv_ = len(s)
        self.variance_explained_ = s**2 / sum(s**2)
        self.design_sals_ = u
        self.data_sals_ = v
        self._fitted = True
    def transform(self, data=None, lv_idx=None):
        """
        Compute data scores, i.e., coordinates of array data in the new basis defined by the latent variables, by multiplying a data array by the data saliences (the :attr:`data_sals_` property)

        Parameters
        ----------
        data : numpy.ndarray, optional
            Data to transform. The default is ``None``, which yields scores for the data on which the model was fit (the :attr:`data_` property).
        lv_idx : indexer, optional
            Index of latent variable(s) for which to compute scores. The default is ``None``, which computes scores for all latent variables.

        Returns
        -------
        data_scores : numpy.ndarray
            A 2D array of scores where rows correspond to different observations and columns correspond to different latent variables.

        Examples
        --------
        >>> scores = mod.transform() # Get scores for data used to fit model
        >>> scores = mod.transform(new_data) # Get scores for new data
        """
        if not self._fitted:
            raise NotFittedError()
        if data is None:
            data = self.data_
        sals = self.data_sals_
        set_trace()
        if lv_idx is not None:
            lv_idx = range(self.n_lv_)
        data_scores = np.empty((len(data), len(lv_idx)), dtype=np.float64)
        for i in lv_idx:
            sals = sals[lv_idx]
            idx = self.cluster_labels_ == lv_idx
            data[lv_idx, :] = data[:, idx]
        data_scores = data @ sals
        return data_scores
    def fit(self, data, labels, stratify=None, effects=None, rm_effects=None):
        """
        Fit a KCons model.

        Parameters
        ----------
        data : numpy.ndarray
            Data array of shape (n. observations, n. features).
        labels : numpy.ndarray | pd.DataFrame
            Data label array or dataframe of shape (n. observations, n. levels) where n. levels refers to the number of levels at which the data are labeled. The hierarchy of labels moves from left to right---i.e., the broadest classifications should be in the leftmost column and the most granular classifications in the rightmost column.
        stratify : numpy.ndarray | list of bool | list of str
            Iterable of booleans of length n. levels, each specifying whether the corresponding column in ``labels`` is used to stratify the data (``True``) or not (``False``). Alternatively, a list of strings specifying the columns in ``labels`` used to stratify the data.
        effects : str | list of str
            Specifies the effects to be included in the model by naming columns in ``labels``. E.g. suppose labels included columns "between" and "within". To only examine the interaction between these, specify ``include_effects='between:within'``. To include the main effect of ``between`` and the interaction, specify ``include_effects=['between', 'between:within']``. The default is to include all effects.
        rm_effects : str | list of str
            Specifies the effects to be excluded from the model, using the same syntax as ``include_effects``. Note that ``include_effects`` and ``rm_effects`` cannot both be specified. E.g. to remove the main effect of ``between``, specify ``rm_effects='between'``.

        Returns
        -------
        self : :class:`BDA`
            BDA model fit to the data provided.
        
        Examples
        --------
        >>> # Simulate null data
        >>> n_var = 10
        >>> ptptwise_n_trials = [10, 10, 9, 8, 12]
        >>> data = [np.random.normal(size=(n_trials, n_var)) for n_trials in ptptwise_n_trials]
        >>> covs = [np.random.normal(size=(n_trials, 1)) for n_trials in ptptwise_n_trials] 
        >>> # Fit model
        >>> mod = pyplsc.WPLSC()
        >>> mod.fit(data=data, covariates=covs, weighted=True)
        """
        if effects is not None and rm_effects is not None:
            raise ValueError('Only one of include_effects and rm_effects may be specified, not both')
        # Compute within-participant stacked correlation matrices
        self._setup_data(data)
        stratify = self._setup_labels(labels, stratify)
        self._setup_stratification(stratify)
        self._setup_effects(effects, rm_effects)
        M = utils.stratified_average(self.data_,
                                     self.label_mat_,
                                     self.stratify_,
                                     self.effects_)
        if not self._include_intercept:
            M = utils.mean_center(M)
        self.rank_ = None
        self._initial_decomposition(M)
        self.design_sal_labels_ = self._get_design_sal_labels()
        self.design_scores_ = self._get_design_scores()
        self.data_scores_ = self.transform()
        '''
        # Compute boot stat
        scores = self.transform()
        SM = utils.stratified_average(scores,
                                      self.label_mat_,
                                      self.stratify_,
                                      self.effects_)
        if self.boot_stat == 'condwise-scores-centred':
            self.boot_stat_val_ = utils.mean_center(SM)
        elif self.boot_stat == 'condwise-scores':
            self.boot_stat_val_ = SM
        '''
        return self
    def _single_permutation(self, permuted_labels, flips=None, **kwargs):
        if self._test_intercept:
            # Find highest unstratify label level
            flip_level = np.where(~self.stratify_)[0][0]
            # Flip at highest unstratify level
            flip_idx = flips[permuted_labels[:, flip_level]]
            # need to copy so as not to alter original data
            data = self.data_.copy()
            # Flip signs
            # data *= flips
            # data[flips] *= -1
            data[flip_idx] *= -1
        else:
            # Skip copying to save time
            data = self.data_
        M = utils.stratified_average(data,
                                     permuted_labels,
                                     self.stratify_)
        if not self._include_intercept:
            M = utils.mean_center(M)
        cluster_labels, *_ = self._diametrical_cluster(M, n_init=1)
        cluster_labels = self._sort_clusters(M, cluster_labels)
        s = self._cluster_decomp(M,
                                 cluster_labels=cluster_labels,
                                 compute_uv=False)
        return s
    def _compute_pvals(self, observed, null_dist):
        n_perm = len(null_dist)
        pvals = (np.sum(null_dist >= observed, axis=0) + 1) / (n_perm + 1)
        # null_dist = null_dist.max(axis=1)
        # pvals = (np.sum(null_dist.reshape((-1, 1)) >= self.singular_vals_.reshape((1, -1)), axis=0) + 1) / (n_perm + 1)
        return pvals