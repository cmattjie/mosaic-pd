# lca_pipeline.py
# Strong baseline: Latent Class Analysis (mixture of multinomials) for 0/1/2 SNPs
# Keeps your data-loading and clinical analysis flow.

import numpy as np

# ----------------------------
# LCA implementation (EM, multinomial features with 3 categories)
# ----------------------------

class LatentClassAnalysis:
    """
    Latent Class Analysis (mixture of multinomials) for discrete features.
    Here we assume each SNP is categorical with values in {0,1,2}.
    - K classes
    - Parameterization: pi_k (class prior), theta[k, j, c] = P(X_j = c | class k), with c in {0,1,2}
    """

    def __init__(self, n_classes, max_iter=500, tol=1e-6, random_state=43, laplace=1e-2):
        self.n_classes = n_classes
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.laplace = laplace
        self.pi_ = None              # (K,)
        self.theta_ = None           # (K, D, C=3)
        self.loglik_ = None
        self.n_iter_ = 0
        self.resp_ = None            # responsibilities (N, K)

    @staticmethod
    def _one_hot_col(x_col, n_cat=3):
        # x_col: shape (N,), values in {0,1,2} (may include NaN -> we'll mask)
        N = x_col.shape[0]
        oh = np.zeros((N, n_cat), dtype=float)
        valid = ~np.isnan(x_col)
        idx = x_col[valid].astype(int)
        oh[np.where(valid)[0], idx] = 1.0
        return oh, valid

    def _init_params(self, X):
        np.random.seed(self.random_state)
        N, D = X.shape
        K = self.n_classes
        C = 3

        # Initialize priors uniformly
        self.pi_ = np.ones(K) / K

        # Initialize theta randomly with Laplace smoothing
        self.theta_ = np.zeros((K, D, C), dtype=float)
        for j in range(D):
            # crude init from data frequencies
            col = X[:, j]
            valid = ~np.isnan(col)
            counts = np.bincount(col[valid].astype(int), minlength=C).astype(float) + self.laplace
            base = counts / counts.sum()
            for k in range(K):
                noise = np.random.dirichlet(np.ones(C))
                mix = 0.7 * base + 0.3 * noise
                self.theta_[k, j, :] = mix / mix.sum()

    def _e_step(self, X):
        N, D = X.shape
        K = self.n_classes

        log_prob = np.empty((N, K), dtype=float)
        for k in range(K):
            lp = np.full(N, np.log(self.pi_[k] + 1e-15), dtype=float)  # vector per-sample
            for j in range(D):
                col = X[:, j]
                valid = ~np.isnan(col)
                if np.any(valid):
                    g = col[valid].astype(int)  # genotypes 0/1/2
                    lp[valid] += np.log(self.theta_[k, j, g] + 1e-15)
            log_prob[:, k] = lp

        m = np.max(log_prob, axis=1, keepdims=True)
        stabilized = np.exp(log_prob - m)
        denom = np.sum(stabilized, axis=1, keepdims=True) + 1e-15
        resp = stabilized / denom
        ll = float(np.sum(m + np.log(denom)))
        return resp, ll

    def _m_step(self, X, resp):
        N, D = X.shape
        K = self.n_classes
        C = 3

        Nk = resp.sum(axis=0) + 1e-15
        self.pi_ = Nk / Nk.sum()

        # Update theta with Laplace smoothing
        for k in range(K):
            for j in range(D):
                col = X[:, j]
                oh, valid = self._one_hot_col(col, n_cat=C)
                # weight by responsibilities where valid
                w = resp[valid, k][:, None]
                num = (w * oh[valid]).sum(axis=0) + self.laplace  # (C,)
                self.theta_[k, j, :] = num / num.sum()

    def fit(self, X):
        """
        X: ndarray (N, D) with values in {0,1,2} or NaN for missing.
        """
        X = X.copy().astype(float)
        self._init_params(X)

        prev_ll = -np.inf
        for it in range(1, self.max_iter + 1):
            resp, ll = self._e_step(X)
            self._m_step(X, resp)

            self.n_iter_ = it
            self.loglik_ = ll
            if np.abs(ll - prev_ll) < self.tol * (1 + np.abs(prev_ll)):
                break
            prev_ll = ll

        # after the EM loop completes
        self.resp_, self.loglik_ = self._e_step(X)  # recompute under final params
        return self

    def predict_proba(self, X):
        resp, _ = self._e_step(X)
        return resp

    def predict(self, X):
        resp = self.predict_proba(X)
        return resp.argmax(axis=1)

    def criterions(self, X):
        """
        Return BIC and ICL.
        - BIC = -2 * LL + p * log(N)
        - ICL ≈ BIC - 2 * sum_i sum_k r_ik log r_ik  (entropy penalty)
        Parameter count p:
          p = (K-1) [mixing] + K * D * (C-1) [per-feature multinomial with C categories]
        Here C=3. Missingness does not change p.
        """
        N, D = X.shape
        K = self.n_classes
        C = 3
        p = (K - 1) + K * D * (C - 1)
        ll = self.loglik_
        bic = -2.0 * ll + p * np.log(N + 1e-15)

        # entropy of responsibilities
        resp = self.resp_
        entropy = -np.sum(resp * (np.log(resp + 1e-15)))
        icl = bic + 2.0 * entropy  # Biernacki et al., 2000 (common ICL form)

        return {"loglik": ll, "bic": bic, "icl": icl}


    def save(self, path_npz):
        np.savez(path_npz, pi=self.pi_, theta=self.theta_)

    @classmethod
    def load(cls, path_npz):
        blob = np.load(path_npz)
        K = blob["pi"].shape[0]
        model = cls(n_classes=K)
        model.pi_ = blob["pi"]
        model.theta_ = blob["theta"]
        return model

    def predict_only(self, X):
        """E-step only on new data using frozen pi_ and theta_."""
        assert self.pi_ is not None and self.theta_ is not None, "Load or fit the model first."
        # reuse your internal E-step
        resp, _ = self._e_step(X.astype(float))
        return resp.argmax(axis=1), resp
    
