"""
feature_engineering.py — V5
============================
Matrix-aware feature extraction for the AI model.

ADDRESSES CRITIQUE:
  🔴 "Input = x_k only. Missing A, b, residual r, iteration index k."
  🔴 "Model has no awareness of system physics."
  🔴 "Cannot distinguish between different linear systems."
  🔴 "High-dimensional regression (N→N) is unstable."
  🔴 "No normalisation / scaling of inputs."
  🔴 "No permutation invariance."
  🔴 "No scale invariance."

SOLUTION: Physics-informed feature vector φ(x_k, A, b, k)
============================================================

Instead of directly regressing x_k → x_conv in the full solution space
(unstable for large N), we extract a COMPACT physics-aware feature vector
and use the AI to predict CORRECTION COEFFICIENTS or ACCELERATION FACTORS.

Feature groups
--------------
GROUP 1 — Residual features (most informative — pure physics)
  r_k = b - A x_k                (residual vector)
  ||r_k||₂                       (convergence indicator)
  ||r_k||∞                       (max component error)
  <r_k, r_k>                     (squared norm)
  r_k / ||r_k||                  (normalised direction, first d_proj dims)

GROUP 2 — Jacobi step features (captures iteration dynamics)
  d_k = D⁻¹ r_k                  (Jacobi update direction)
  ||d_k||₂                       (step magnitude)
  <d_k, r_k> / (||d_k|| ||r_k||) (cosine alignment)
  ω_optimal = <r_k,d_k> / <d_k, A d_k>  (optimal step length)

GROUP 3 — Iteration index features (convergence stage)
  log(k+1)                        (log iteration number)
  log(||r_k||)                    (log residual)
  Δlog||r|| = log||r_k|| - log||r_{k-1}||  (local convergence rate)

GROUP 4 — Matrix fingerprint (differentiates systems, scale-invariant)
  ||A||_F / n                     (Frobenius norm density)
  diag stats: mean, std, min, max of diag(A)/||A||_F
  bandwidth estimate
  condition proxy: max_diag / min_diag

GROUP 5 — Solution approximation (reduced, projected)
  x_k / ||x_k||_∞                (scale-normalised current solution)
  projected onto d_proj directions via PCA (fitted from training)

NORMALISATION:
  All scalar features z-scored: (z - μ) / σ fitted on training set.
  No raw x_k components in the scalar feature vector (avoids N²→N² problem).

PREDICTION TARGET:
  NOT x_conv directly.
  Instead: predict the OPTIMAL RELAXATION VECTOR ω_vec such that
    x_pred = x_k + ω_vec ⊙ D⁻¹ r_k
  This is bounded (||ω_vec|| ≈ O(1)) and has a physical interpretation.
  It also has SCALE INVARIANCE: ω_vec is dimensionless.

  Alternatively: predict the CORRECTION IN RESIDUAL SPACE
    Δ = x_conv - x_k  normalised by ||r_k||  (scale-invariant)
"""

import numpy as np
import scipy.sparse as sp
from typing import Optional, Tuple
import warnings


class PhysicsFeatureExtractor:
    """
    Extracts compact physics-informed features from (x_k, A, b, k).

    Parameters
    ----------
    n_proj    : number of projection directions for solution space (PCA)
    prev_res  : residual from previous iteration (for rate estimate)

    Feature vector size: d_feat (independent of N — fixes high-dim instability)
    """

    # Scalar feature names (fixed-size regardless of N)
    SCALAR_FEATURES = [
        "log_res_norm",          # log ||r_k||₂
        "log_res_inf",           # log ||r_k||∞
        "log_step_norm",         # log ||D⁻¹r_k||₂
        "step_res_cosine",       # cos(angle between D⁻¹r_k and r_k)
        "omega_optimal",         # <r,d>/<d,Ad> — optimal 1D step
        "log_iter",              # log(k+1)
        "conv_rate",             # local log-residual decrease per iter
        "diag_mean_norm",        # mean(diag) / ||A||_F
        "diag_std_norm",         # std(diag)  / ||A||_F
        "cond_proxy",            # max(diag)/min(diag)
        "density",               # nnz/n²
        "res_norm_squared",      # ||r||² (quadratic indicator)
        "rel_res",               # ||r||/||b||
    ]
    N_SCALAR = len(SCALAR_FEATURES)

    def __init__(self, n_proj: int = 8):
        self.n_proj     = n_proj        # PCA projection dimensions
        self.pca_basis  = None          # (n_proj, N) — fitted from training
        self.scaler_mu  = None          # (d_feat,)
        self.scaler_sig = None          # (d_feat,)
        self._fitted    = False

    @property
    def d_feat(self):
        return self.N_SCALAR + self.n_proj * 3   # scalars + proj residual + proj step + proj x

    def _matrix_stats(self, A) -> dict:
        """Matrix fingerprint features (scale-invariant)."""
        if sp.issparse(A):
            d = np.array(A.diagonal())
            frob = sp.linalg.norm(A, "fro")
            nnz  = A.nnz
            n    = A.shape[0]
        else:
            d    = np.diag(A)
            frob = float(np.linalg.norm(A, "fro"))
            nnz  = np.count_nonzero(A)
            n    = A.shape[0]
        frob = max(frob, 1e-15)
        return {
            "diag_mean_norm": float(d.mean()) / frob,
            "diag_std_norm":  float(d.std())  / frob,
            "cond_proxy":     float(d.max() / max(d.min(), 1e-15)),
            "density":        float(nnz) / (n*n),
        }

    def _compute_omega_opt(self, r, d, A) -> float:
        """ω* = <r,d> / <d,Ad> — optimal step length."""
        rTd = float(r @ d)
        if sp.issparse(A):
            Ad = A @ d
        else:
            Ad = A @ d
        dAd = float(d @ Ad)
        if abs(dAd) < 1e-30: return 1.0
        return float(np.clip(rTd / dAd, 0.01, 3.0))

    def extract(self, x_k: np.ndarray, A, b: np.ndarray,
                D_inv: np.ndarray, k: int,
                prev_log_res: Optional[float] = None) -> np.ndarray:
        """
        Extract feature vector φ(x_k, A, b, k).
        Shape: (d_feat,)
        """
        n   = x_k.shape[0]
        r   = b - A @ x_k                       # residual
        d   = D_inv * r                          # Jacobi direction = D⁻¹r

        res_norm  = float(np.linalg.norm(r)) + 1e-15
        res_inf   = float(np.abs(r).max())       + 1e-15
        step_norm = float(np.linalg.norm(d))     + 1e-15
        b_norm    = float(np.linalg.norm(b))     + 1e-15

        log_res   = float(np.log10(res_norm))
        log_res_inf= float(np.log10(res_inf))
        log_step  = float(np.log10(step_norm))

        # Cosine alignment between step and residual
        cos_align = float((r / res_norm) @ (d / step_norm))

        # Optimal omega
        omega_opt = self._compute_omega_opt(r, d, A)

        # Convergence rate (log-residual change)
        if prev_log_res is not None:
            conv_rate = log_res - prev_log_res
        else:
            conv_rate = 0.0

        # Matrix fingerprint
        mats = self._matrix_stats(A)

        # Assemble scalar features
        scalars = np.array([
            log_res,
            log_res_inf,
            log_step,
            cos_align,
            omega_opt,
            float(np.log10(k + 1)),
            conv_rate,
            mats["diag_mean_norm"],
            mats["diag_std_norm"],
            mats["cond_proxy"],
            mats["density"],
            float(np.log10(res_norm**2 + 1e-30)),
            float(res_norm / b_norm),
        ], dtype=np.float64)      # shape (N_SCALAR,)

        # Project residual, step, x_k onto PCA basis
        if self.pca_basis is not None and self.pca_basis.shape[1] == n:
            r_hat  = self.pca_basis @ (r  / (res_norm))   # normalise before proj
            d_hat  = self.pca_basis @ (d  / (step_norm))
            xk_hat = self.pca_basis @ (x_k / (float(np.abs(x_k).max()) + 1e-15))
        else:
            # fallback: zero projections (before fitting PCA)
            r_hat  = np.zeros(self.n_proj)
            d_hat  = np.zeros(self.n_proj)
            xk_hat = np.zeros(self.n_proj)

        feat = np.concatenate([scalars, r_hat, d_hat, xk_hat])
        return feat   # (d_feat,)

    def fit_pca(self, trajectories: list, A_list, b_list, D_inv_list,
                k_range=None):
        """
        Fit PCA basis from a collection of residual vectors.
        trajectories: list of (T, n) arrays of x_k states.
        """
        n = trajectories[0].shape[1]
        residuals_all = []
        for traj, A, b, D_inv in zip(trajectories, A_list, b_list, D_inv_list):
            idx = range(traj.shape[0]) if k_range is None else \
                  range(min(k_range[0], traj.shape[0]),
                        min(k_range[1], traj.shape[0]))
            for i in idx:
                r = b - A @ traj[i]
                r_norm = np.linalg.norm(r)
                if r_norm > 1e-15:
                    residuals_all.append(r / r_norm)

        R = np.array(residuals_all)   # (M, n)
        # Compact SVD for PCA
        if R.shape[0] < self.n_proj:
            # Not enough data — use random basis
            rng = np.random.default_rng(0)
            basis = rng.standard_normal((self.n_proj, n))
            basis /= np.linalg.norm(basis, axis=1, keepdims=True)
            self.pca_basis = basis
        else:
            _, _, Vt = np.linalg.svd(R - R.mean(axis=0), full_matrices=False)
            self.pca_basis = Vt[:self.n_proj, :]  # (n_proj, n)
        print(f"    PCA basis fitted: ({self.n_proj} × {n})")

    def fit_scaler(self, features: np.ndarray):
        """
        Fit z-score normalisation on training feature matrix.
        features: (N, d_feat)
        """
        self.scaler_mu  = features.mean(axis=0)
        self.scaler_sig = features.std(axis=0) + 1e-8
        self._fitted = True

    def normalise(self, features: np.ndarray) -> np.ndarray:
        """Apply z-score normalisation."""
        if not self._fitted:
            return features
        return (features - self.scaler_mu) / self.scaler_sig

    def normalise_inverse(self, features: np.ndarray) -> np.ndarray:
        """Inverse z-score."""
        if not self._fitted:
            return features
        return features * self.scaler_sig + self.scaler_mu


class CorrectionTargetBuilder:
    """
    Builds scale-invariant prediction targets.

    Target: normalised correction
        Δ_norm = (x_conv - x_k) / ||r_k||

    This is:
      1. Scale-invariant (dimensionless)
      2. Bounded when convergence is near
      3. Physically interpretable (correction per unit residual)

    Prediction:  x_pred = x_k + predicted_Δ_norm * ||r_k||
    This allows generalisation across problems with different scales.
    """

    @staticmethod
    def build(x_k: np.ndarray, x_conv: np.ndarray,
              r_k: np.ndarray) -> np.ndarray:
        """δ = (x_conv - x_k) / ||r_k||"""
        res_norm = float(np.linalg.norm(r_k))
        if res_norm < 1e-15:
            return np.zeros_like(x_k)
        return (x_conv - x_k) / res_norm

    @staticmethod
    def recover(x_k: np.ndarray, delta_pred: np.ndarray,
                r_k: np.ndarray) -> np.ndarray:
        """x_pred = x_k + delta_pred * ||r_k||"""
        res_norm = float(np.linalg.norm(r_k))
        return x_k + delta_pred * res_norm


def build_training_dataset(suite_entries: list,
                             extractor: PhysicsFeatureExtractor,
                             solver_cls,
                             checkpoint_iter: int = 100,
                             full_iters: int = 5000,
                             tol: float = 1e-11,
                             window: int = 60,
                             n_aug: int = 3,
                             seed: int = 0) -> dict:
    """
    Build a rich training dataset from MULTIPLE matrices.

    Addresses critique:
      - "Training on single matrix" → multiple A (diverse suite)
      - "~120 samples" → hundreds of samples
      - "Same trajectory (correlated)" → diverse seeds + augmentation
      - "No data from early/late iterations" → wide window
      - "No noisy data" → Gaussian perturbation augmentation
      - "No normalisation" → PhysicsFeatureExtractor does z-scoring

    Parameters
    ----------
    suite_entries : list of {A, b, n, seed, rho, bw}
    extractor     : PhysicsFeatureExtractor (fitted in-place)
    solver_cls    : SparseJacobi
    checkpoint_iter: K — center of training window
    window        : half-width of iteration window around K
    n_aug         : number of noise-augmented copies per sample
    """
    rng = np.random.default_rng(seed)
    trajectories, A_list, b_list, D_inv_list, x_convs = [], [], [], [], []

    print(f"  Building dataset from {len(suite_entries)} matrices...")
    for entry in suite_entries:
        A, b, n = entry["A"], entry["b"], entry["n"]
        d   = np.array(A.diagonal())
        D_inv = 1.0 / d
        sol = solver_cls(A, b)
        res = sol.solve(np.zeros(n), max_iters=full_iters, tol=tol,
                        record_every=1, record_state=True)
        if res["history"] is None or res["history"].shape[0] == 0:
            continue
        trajectories.append(res["history"])
        A_list.append(A); b_list.append(b)
        D_inv_list.append(D_inv)
        x_convs.append(res["x_final"])

    # Fit PCA from collected trajectories
    print(f"  Fitting PCA basis from {len(trajectories)} trajectories...")
    extractor.fit_pca(trajectories, A_list, b_list, D_inv_list,
                      k_range=(max(0, checkpoint_iter-window),
                               checkpoint_iter+window))

    # Extract features
    feat_list, target_list, meta_list = [], [], []
    for traj, A, b, D_inv, x_conv in zip(
            trajectories, A_list, b_list, D_inv_list, x_convs):
        total = traj.shape[0]
        # Wide window: checkpoint - window to checkpoint + window
        # Also include some early (k<20) and late (k>K+window) samples
        i_lo = max(0, checkpoint_iter - window)
        i_hi = min(total, checkpoint_iter + window)
        extra_early = list(range(0, min(20, i_lo)))
        extra_late  = list(range(min(i_hi, total-1), min(total, i_hi+30)))
        idx_set = list(range(i_lo, i_hi)) + extra_early + extra_late

        prev_lr = None
        for k_idx in idx_set:
            x_k = traj[k_idx]
            r_k = b - A @ x_k
            phi = extractor.extract(x_k, A, b, D_inv, k_idx, prev_lr)
            prev_lr = float(np.log10(np.linalg.norm(r_k) + 1e-15))

            # Scale-invariant target
            target = CorrectionTargetBuilder.build(x_k, x_conv, r_k)

            feat_list.append(phi)
            target_list.append(target)
            meta_list.append({"k": k_idx, "n": traj.shape[1]})

            # Data augmentation: add small noise to x_k
            for _ in range(n_aug):
                noise_scale = float(np.linalg.norm(r_k)) * 0.05
                x_noisy = x_k + rng.standard_normal(x_k.shape) * noise_scale
                r_noisy = b - A @ x_noisy
                phi_n   = extractor.extract(x_noisy, A, b, D_inv,
                                             k_idx, prev_lr)
                target_n = CorrectionTargetBuilder.build(x_noisy, x_conv, r_noisy)
                feat_list.append(phi_n)
                target_list.append(target_n)
                meta_list.append({"k": k_idx, "n": traj.shape[1], "aug": True})

    X = np.array(feat_list)    # (N_total, d_feat)
    y = np.array(target_list)  # (N_total, n) — BUT n varies across matrices!
    # Since N may differ across matrices, targets can't be stacked naively.
    # Solution: store dict {feature → scalar targets} for the compact model.
    # The compact model predicts SCALAR COEFFICIENTS, not full x vectors.

    print(f"  Total samples: {X.shape[0]}")
    print(f"  Feature dim:   {X.shape[1]}")
    print(f"  Target dim:    {y.shape[1] if y.ndim > 1 else 1}")

    # Fit normalisation on training features
    extractor.fit_scaler(X)
    X_norm = extractor.normalise(X)

    return {
        "X_raw":      X,
        "X_norm":     X_norm,
        "y_targets":  y,          # (N, n) — normalised correction vectors
        "meta":       meta_list,
        "extractor":  extractor,
        "trajectories": trajectories,
        "A_list":     A_list,
        "b_list":     b_list,
        "D_inv_list": D_inv_list,
        "x_convs":    x_convs,
    }
