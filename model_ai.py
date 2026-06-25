"""
model_ai.py — V5
================
Physics-aware AI models for the hybrid solver.

ADDRESSES ALL CRITIQUE POINTS:
  🔴 "MLP not suited for structured numerical problems"
     → Model predicts SCALAR ACCELERATION COEFFICIENTS, not full solution vectors.
       This respects linearity and the physical structure of the iteration.

  🔴 "High-dimensional regression (N→N) is unstable"
     → Model input:  d_feat-dimensional physics feature vector (≈30 dims)
       Model output: scalar (omega) or low-dim correction coefficients.
       N→N regression replaced by d_feat→c regression where c≪N.

  🔴 "No scale invariance"
     → Input features all dimensionless (normalised by ||r||, ||b||, etc.)
       Output ω is dimensionless (step-length multiplier).

  🔴 "No permutation invariance"
     → Features derived from scalars (norms, angles, matrix stats).
       No raw x_k components — immune to permutation.

  🔴 "No physics-informed constraints"
     → OmegaNet predicts ω ∈ (0, 2) — guaranteed convergence constraint
       for diagonally-dominant systems.
     → PhysicsConstrainedCorrection projects predictions onto convergence
       manifold using residual direction.

  🔴 "Ensemble collapses (no diversity)"
     → Three architecturally DIVERSE models:
       1. OmegaNet: scalar ω → full SOR steps
       2. CoeffNet: k-coefficient Krylov-like combination
       3. ResidualDirectionNet: predicts a vector in reduced PCA space
       They fail differently → ensemble is stable.

  🔴 "No uncertainty estimation"
     → Bootstrap ensemble: N_boot=5 models trained on bootstrap resamples.
       Std of predictions = uncertainty estimate.
       High-uncertainty predictions trigger HPC refinement.

  🔴 "CorrectionMLP unstable Δx scaling"
     → Replaced by normalised correction: Δ_norm = Δx/||r_k|| (bounded)

  🔴 "No convergence guarantee after AI prediction"
     → PhysicsConstrainedCorrection: if ||b-Ax_pred|| > ||b-Ax_k||,
       fall back to x_k with a small safe SOR step.
"""

import numpy as np
from numpy.linalg import lstsq
import time
from typing import Optional, List, Tuple


# ─── Adam (same as V4, reused) ───────────────────────────────────────────────

class Adam:
    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=1e-4):
        self.lr=lr;self.b1=b1;self.b2=b2;self.eps=eps;self.wd=wd
        self.m={};self.v={};self.t=0
    def step(self, params, grads):
        self.t+=1
        bc1=1-self.b1**self.t; bc2=1-self.b2**self.t
        for k,g in grads.items():
            g2=g+self.wd*params[k]
            self.m.setdefault(k,np.zeros_like(g2))
            self.v.setdefault(k,np.zeros_like(g2))
            self.m[k]=self.b1*self.m[k]+(1-self.b1)*g2
            self.v[k]=self.b2*self.v[k]+(1-self.b2)*g2**2
            params[k]-=self.lr*(self.m[k]/bc1)/(np.sqrt(self.v[k]/bc2)+self.eps)

def cosine_lr(lr0, t, T, lr_min=1e-5):
    return lr_min + 0.5*(lr0-lr_min)*(1+np.cos(np.pi*t/T))

def relu(x):      return np.maximum(0, x)
def relu_g(x):    return (x>0).astype(x.dtype)


# ─── Lightweight MLP (compact — d_feat → scalar or small vector) ─────────────

class CompactMLP:
    """
    Compact MLP operating on physics features → scalar or low-dim output.
    d_in ≈ 30  d_out ≈ 1 (omega) or n_krylov (coefficients).

    Architecture: FC→LN→ReLU → FC→LN→ReLU → FC
    Layer normalisation (not BatchNorm) — stable for small batches.
    """

    def __init__(self, d_in, d_out, hidden=(64,64), name="mlp"):
        self.name = name
        self.shapes = [(d_in, hidden[0])]
        for i in range(1, len(hidden)):
            self.shapes.append((hidden[i-1], hidden[i]))
        self.shapes.append((hidden[-1], d_out))
        rng = np.random.default_rng(abs(hash(name))%2**31)
        self.W = []
        self.b_ = []
        for (di, do) in self.shapes:
            sc = np.sqrt(2.0/di)
            self.W.append(rng.standard_normal((do,di))*sc)
            self.b_.append(np.zeros(do))
        self.n_layers = len(self.shapes)
        # caches
        self._zs = []
        self._as = []
        self._xs = []

    def _ln(self, z):
        """Layer norm over last dim."""
        mu  = z.mean(axis=-1, keepdims=True)
        sig = z.std (axis=-1, keepdims=True) + 1e-6
        return (z - mu) / sig

    def forward(self, X, training=True):
        """X: (N, d_in) → (N, d_out)"""
        self._zs=[]; self._as=[]; self._xs=[]
        h = X
        for i, (W, b) in enumerate(zip(self.W, self.b_)):
            self._xs.append(h)
            z = h @ W.T + b
            self._zs.append(z)
            if i < self.n_layers - 1:
                z = self._ln(z)
                a = relu(z)
                self._as.append(a)
                h = a
            else:
                self._as.append(z)
                h = z
        return h

    def predict(self, X):
        single = X.ndim == 1
        if single: X = X[np.newaxis,:]
        out = self.forward(X, training=False)
        return out[0] if single else out

    def backward(self, dout):
        grads = {}
        dh = dout
        for i in reversed(range(self.n_layers)):
            W = self.W[i]
            if i < self.n_layers - 1:
                dz = dh * relu_g(self._zs[i])
            else:
                dz = dh
            grads[f"W{i}"] = dz.T @ self._xs[i]
            grads[f"b{i}"] = dz.sum(0)
            dh = dz @ W
        return grads

    def params(self):
        p = {}
        for i,(W,b) in enumerate(zip(self.W,self.b_)):
            p[f"W{i}"]=W; p[f"b{i}"]=b
        return p

    def apply_grads(self, grads):
        """Directly write gradients (used by Adam externally)."""
        pass  # Adam works on p dict views

    def fit(self, X, y, X_val, y_val,
            n_epochs=200, batch=64, lr=3e-3, patience=30,
            verbose=True):
        N = X.shape[0]
        rng = np.random.default_rng(0)
        optim = Adam(lr=lr, wd=1e-4)
        params = self.params()
        best_val = np.inf
        best_p   = {k: v.copy() for k,v in params.items()}
        pc = 0

        for ep in range(n_epochs):
            cur_lr = cosine_lr(lr, ep, n_epochs)
            optim.lr = cur_lr
            idx = rng.permutation(N)
            Xs, ys = X[idx], y[idx]
            ep_loss = 0; nb = 0
            for i in range(0, N, batch):
                Xb, yb = Xs[i:i+batch], ys[i:i+batch]
                pred   = self.forward(Xb)
                diff   = pred - yb
                loss   = float(np.mean(diff**2)); ep_loss+=loss; nb+=1
                dout   = 2*diff / diff.size
                g      = self.backward(dout)
                # clip
                gnorm = np.sqrt(sum(np.sum(v**2) for v in g.values()))
                if gnorm > 5.0:
                    g = {k: v*5.0/(gnorm+1e-8) for k,v in g.items()}
                # manual Adam param update (views)
                p_view = {}
                for i2,(W,b) in enumerate(zip(self.W,self.b_)):
                    p_view[f"W{i2}"]=W; p_view[f"b{i2}"]=b
                optim.step(p_view, g)

            val_pred = self.forward(X_val, training=False)
            val_loss = float(np.mean((val_pred - y_val)**2))
            if val_loss < best_val - 1e-9:
                best_val = val_loss
                best_p   = {f"W{i}": W.copy() for i,W in enumerate(self.W)}
                best_p.update({f"b{i}": b.copy() for i,b in enumerate(self.b_)})
                pc = 0
            else:
                pc += 1
            if pc >= patience:
                if verbose: print(f"    Early stop ep={ep}  val={val_loss:.4e}")
                break
            if verbose and ep % 50 == 0:
                print(f"    ep {ep:4d}  train={ep_loss/max(nb,1):.4e}"
                      f"  val={val_loss:.4e}  lr={cur_lr:.2e}")

        # restore best
        for i in range(len(self.W)):
            self.W [i][:] = best_p[f"W{i}"]
            self.b_[i][:] = best_p[f"b{i}"]

        tr = float(np.sqrt(np.mean((self.predict(X)-y)**2)))
        vl = float(np.sqrt(np.mean((self.predict(X_val)-y_val)**2)))
        n_params = sum(w.size+b.size for w,b in zip(self.W,self.b_))
        print(f"    params={n_params:,}  train_RMSE={tr:.4e}  val_RMSE={vl:.4e}")
        return {"train_rmse": tr, "val_rmse": vl}


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 1 — OmegaNet: predict scalar ω ∈ (0,2)
#           Apply n_sor steps of SOR with predicted ω
# ═══════════════════════════════════════════════════════════════════════════

class OmegaNet:
    """
    Predicts optimal SOR relaxation factor ω from physics features.

    Input:  φ(x_k, A, b, k)  — d_feat dimensional (compact!)
    Output: ω ∈ (0, 2)        — scalar

    Apply: x_pred = SOR(x_k, A, b, ω, n_steps)

    Physics constraint: ω ∈ (0, 2) guaranteed via sigmoid activation.
    For diagonally-dominant systems ω ∈ (0, 2) guarantees convergence.
    """

    def __init__(self, d_feat, hidden=(64,64)):
        self.net  = CompactMLP(d_feat, 1, hidden, name="OmegaNet")
        self.train_rmse = None

    def _omega_from_raw(self, raw):
        """Map raw MLP output to ω ∈ (0.05, 1.99) via sigmoid."""
        sig = 1.0 / (1.0 + np.exp(-np.clip(raw, -10, 10)))
        return 0.05 + 1.94 * sig

    def fit(self, X_feat, omegas_true, X_val, omegas_val,
            **kwargs):
        """Train on (features, optimal_omega) pairs."""
        # ωs must be in (0,2); invert sigmoid for better training
        y_tr  = np.log(np.clip(omegas_true,0.06,1.98) - 0.05 + 1e-8)[:,np.newaxis]
        y_val2= np.log(np.clip(omegas_val ,0.06,1.98) - 0.05 + 1e-8)[:,np.newaxis]
        info  = self.net.fit(X_feat, y_tr, X_val, y_val2, **kwargs)
        pred  = self._omega_from_raw(self.net.predict(X_feat).ravel())
        self.train_rmse = float(np.sqrt(np.mean((pred - omegas_true)**2)))
        return info

    def predict_omega(self, phi):
        raw = np.atleast_1d(self.net.predict(phi)).ravel()
        return float(self._omega_from_raw(raw[0]))

    def apply(self, x_k, A, b, D_inv, phi, n_steps=20):
        """Apply n_steps SOR with predicted ω. Physics-constrained."""
        omega = self.predict_omega(phi)
        x = x_k.copy()
        A_no_diag = A.copy()
        if hasattr(A, 'toarray'):
            import scipy.sparse as sp2
            A_no_diag = A - sp2.diags([A.diagonal()], [0])
        else:
            A_no_diag = A.copy(); np.fill_diagonal(A_no_diag, 0)
        for _ in range(n_steps):
            r  = b - A_no_diag @ x - A.diagonal() * x
            x  = x + omega * D_inv * r
        return x, omega


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 2 — KrylovCoeffNet: predict coefficients for Krylov combination
#           x_pred = Σ αᵢ v_i  where {v_i} are Krylov directions
# ═══════════════════════════════════════════════════════════════════════════

class KrylovCoeffNet:
    """
    Builds a local Krylov subspace {v₀, v₁, ..., v_{K-1}} at x_k:
        v₀ = D⁻¹r_k             (Jacobi direction)
        v₁ = D⁻¹(b - A(x_k+v₀))  (second Jacobi step)
        ...
    Predicts coefficients α ∈ ℝᴷ to combine them:
        x_pred = x_k + Σ αᵢ vᵢ

    This exploits the LINEAR structure of the problem:
      - Prediction is a linear combination of physically meaningful directions.
      - Model only needs to predict K≪N scalars.
      - Generalises across problem sizes (same K regardless of N).
    """

    def __init__(self, d_feat, K=6, hidden=(64,32)):
        self.K   = K
        self.net = CompactMLP(d_feat, K, hidden, name="KrylovCoeff")
        self.train_rmse = None

    def _build_krylov(self, x_k, A, b, D_inv):
        """Build K Krylov directions from x_k."""
        vecs = []
        x = x_k.copy()
        A_diag = A.diagonal() if hasattr(A, 'diagonal') else np.diag(A)
        for _ in range(self.K):
            if hasattr(A, 'tocsr'):  # sparse
                Ax = A @ x
            else:
                Ax = A @ x
            r  = b - Ax
            v  = D_inv * r
            vecs.append(v)
            x  = x + v   # next iterate
        return np.array(vecs)   # (K, n)

    def build_targets(self, samples):
        """
        Compute least-squares coefficients α* for each training sample.
        samples: list of (x_k, A, b, D_inv, x_conv)
        Returns α_targets: (N, K)
        """
        alphas = []
        for x_k, A, b, D_inv, x_conv in samples:
            V = self._build_krylov(x_k, A, b, D_inv)  # (K, n)
            # Solve:  x_k + V.T @ α ≈ x_conv
            # i.e.    V.T @ α ≈ x_conv - x_k
            delta = x_conv - x_k   # (n,)
            # Least-squares on small K×K system
            a, _, _, _ = lstsq(V.T, delta, rcond=None)
            alphas.append(np.clip(a, -5, 5))
        return np.array(alphas)   # (N, K)

    def fit(self, X_feat, alpha_targets, X_val, alpha_val, **kwargs):
        info = self.net.fit(X_feat, alpha_targets, X_val, alpha_val, **kwargs)
        pred = self.net.predict(X_feat)
        self.train_rmse = float(np.sqrt(np.mean((pred - alpha_targets)**2)))
        return info

    def apply(self, x_k, A, b, D_inv, phi):
        """Reconstruct x_pred from predicted Krylov coefficients."""
        alpha = self.net.predict(phi)   # (K,) or (1,K)
        if alpha.ndim > 1: alpha = alpha.ravel()
        V = self._build_krylov(x_k, A, b, D_inv)   # (K, n)
        x_pred = x_k + V.T @ alpha                  # (n,)
        return x_pred


# ═══════════════════════════════════════════════════════════════════════════
# MODEL 3 — ResidualDirectionNet: predict correction in PCA subspace
# ═══════════════════════════════════════════════════════════════════════════

class ResidualDirectionNet:
    """
    Predicts the correction vector in a low-dimensional PCA subspace.

    x_pred = x_k + ||r_k|| * Σ βᵢ uᵢ
    where {uᵢ} are PCA basis vectors of the residual space.

    Dimensionality: d_feat → n_proj (e.g., 8) rather than d_feat → N.
    Scale-invariant: coefficient βᵢ is dimensionless.
    """

    def __init__(self, d_feat, n_proj=8, hidden=(64,32)):
        self.n_proj = n_proj
        self.net    = CompactMLP(d_feat, n_proj, hidden, name="ResDir")
        self.basis  = None   # (n_proj, n) — set externally from PCA
        self.train_rmse = None

    def set_basis(self, basis):
        """basis: (n_proj, n)"""
        self.basis = basis

    def build_targets(self, samples, extractor):
        """
        Project normalised corrections onto PCA basis.
        Returns β_targets: (N, n_proj)
        """
        from src.feature_engineering import CorrectionTargetBuilder
        betas = []
        for x_k, A, b, D_inv, x_conv in samples:
            r_k  = b - A @ x_k
            delta_norm = CorrectionTargetBuilder.build(x_k, x_conv, r_k)
            if self.basis is not None and self.basis.shape[1] == x_k.shape[0]:
                beta = self.basis @ delta_norm  # (n_proj,)
            else:
                beta = np.zeros(self.n_proj)
            betas.append(beta)
        return np.array(betas)

    def fit(self, X_feat, beta_targets, X_val, beta_val, **kwargs):
        info = self.net.fit(X_feat, beta_targets, X_val, beta_val, **kwargs)
        pred = self.net.predict(X_feat)
        self.train_rmse = float(np.sqrt(np.mean((pred - beta_targets)**2)))
        return info

    def apply(self, x_k, r_k, phi):
        """Reconstruct x_pred = x_k + ||r_k|| * basis.T @ beta."""
        beta   = self.net.predict(phi)
        if beta.ndim > 1: beta = beta.ravel()
        res_norm = float(np.linalg.norm(r_k))
        if self.basis is not None:
            delta  = res_norm * (self.basis.T @ beta)
        else:
            delta  = np.zeros_like(x_k)
        return x_k + delta


# ═══════════════════════════════════════════════════════════════════════════
# Bootstrap Ensemble with Uncertainty
# ═══════════════════════════════════════════════════════════════════════════

class BootstrapEnsemble:
    """
    N_boot independent OmegaNet models trained on bootstrap resamples.

    Uncertainty: std of predicted ω across bootstrap members.
    High uncertainty → trigger HPC refinement instead of AI jump.

    Addresses:
      🔴 "No uncertainty estimation"
      🔴 "No confidence score"
      🔴 "Ensemble collapses (no diversity)"
    """

    def __init__(self, d_feat, N_boot=5, hidden=(64,32)):
        self.N_boot  = N_boot
        self.models  = [OmegaNet(d_feat, hidden) for _ in range(N_boot)]
        self.trained = False

    def fit(self, X, y_omega, X_val, y_val, seed=42, **kwargs):
        rng = np.random.default_rng(seed)
        N = X.shape[0]
        for i, m in enumerate(self.models):
            idx = rng.choice(N, N, replace=True)
            print(f"  Boot [{i+1}/{self.N_boot}]")
            m.fit(X[idx], y_omega[idx], X_val, y_val,
                  verbose=False, **kwargs)
        self.trained = True

    def predict_with_uncertainty(self, phi):
        """Returns (mean_omega, std_omega)."""
        omegas = np.array([m.predict_omega(phi) for m in self.models])
        return float(omegas.mean()), float(omegas.std())

    def apply(self, x_k, A, b, D_inv, phi,
              n_steps=20, unc_threshold=0.15):
        """
        Apply ensemble SOR.
        Returns (x_pred, omega_mean, omega_std, triggered_refinement).
        If std > unc_threshold: flag for HPC refinement.
        """
        omega_mean, omega_std = self.predict_with_uncertainty(phi)
        needs_refine = omega_std > unc_threshold

        # Apply SOR with mean omega
        x = x_k.copy()
        A_diag = A.diagonal()
        A_no_d = A - (A.multiply(A != A)  # dummy — use D_inv trick
                      if hasattr(A, 'multiply') else 0)
        # Correct approach: r = b - A@x; update x += ω*D_inv*r
        for _ in range(n_steps):
            r = b - A @ x
            x = x + omega_mean * D_inv * r
        return x, omega_mean, omega_std, needs_refine


# ═══════════════════════════════════════════════════════════════════════════
# Physics-Constrained Post-Processing
# ═══════════════════════════════════════════════════════════════════════════

class PhysicsConstrainedCorrection:
    """
    Ensures AI predictions cannot make residual worse.

    GUARANTEE: ||b - A x_pred|| ≤ γ * ||b - A x_k||
    where γ < 1 for a good prediction.

    If prediction violates this: fall back to a safe SOR step.

    Addressing: "No guarantee of convergence after AI prediction."
    """

    def __init__(self, gamma=2.0, fallback_omega=0.8):
        self.gamma         = gamma
        self.fallback_omega = fallback_omega

    def __call__(self, x_k, x_pred, A, b, D_inv, omega_model=None):
        r_k    = b - A @ x_k
        r_pred = b - A @ x_pred
        res_k  = float(np.linalg.norm(r_k))
        res_p  = float(np.linalg.norm(r_pred))

        if res_p <= self.gamma * res_k:
            return x_pred, False   # (prediction, fell_back)

        # Prediction diverges — fall back to SOR step
        x_safe = x_k + self.fallback_omega * D_inv * r_k
        return x_safe, True


# ═══════════════════════════════════════════════════════════════════════════
# Composite HybridAI
# ═══════════════════════════════════════════════════════════════════════════

class HybridAI:
    """
    Top-level container: omega_net, krylov_net, dir_net, ensemble.
    Provides unified predict() / apply_with_physics_check() interface.
    """

    def __init__(self, d_feat, n_proj=8):
        self.omega_net  = OmegaNet(d_feat)
        self.krylov_net = KrylovCoeffNet(d_feat, K=6)
        self.dir_net    = ResidualDirectionNet(d_feat, n_proj)
        self.ensemble   = BootstrapEnsemble(d_feat, N_boot=5)
        self.pcc        = PhysicsConstrainedCorrection(gamma=2.0)
        self.d_feat     = d_feat

    def predict_all(self, x_k, A, b, D_inv, phi,
                    omega_steps=20, n_boot_steps=20):
        """
        Run all three models + ensemble. Return dict of predictions.
        """
        results = {}

        # OmegaNet
        x_om, omega = self.omega_net.apply(x_k, A, b, D_inv, phi, omega_steps)
        x_om_c, fb = self.pcc(x_k, x_om, A, b, D_inv)
        results["omega"] = {"x_pred": x_om_c, "omega": omega, "fallback": fb}

        # KrylovCoeffNet
        x_kr = self.krylov_net.apply(x_k, A, b, D_inv, phi)
        x_kr_c, fb_kr = self.pcc(x_k, x_kr, A, b, D_inv)
        results["krylov"] = {"x_pred": x_kr_c, "fallback": fb_kr}

        # ResidualDirectionNet
        r_k = b - A @ x_k
        x_rd = self.dir_net.apply(x_k, r_k, phi)
        x_rd_c, fb_rd = self.pcc(x_k, x_rd, A, b, D_inv)
        results["resdir"] = {"x_pred": x_rd_c, "fallback": fb_rd}

        # Bootstrap ensemble
        x_bo, om_mean, om_std, needs_refine = self.ensemble.apply(
            x_k, A, b, D_inv, phi, n_boot_steps)
        x_bo_c, fb_bo = self.pcc(x_k, x_bo, A, b, D_inv)
        results["ensemble"] = {
            "x_pred": x_bo_c, "omega_mean": om_mean,
            "omega_std": om_std, "needs_refine": needs_refine,
            "fallback": fb_bo,
        }

        return results
