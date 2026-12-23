"""NB-LoRA: Null-Basis Reasoning-Preserving Low-Rank Adaptation (arXiv:2609.25618)."""

from __future__ import annotations

import math
import random
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _matvec(mat: list[list[float]], vec: list[float]) -> list[float]:
    return [_dot(row, vec) for row in mat]


def _norm(vec: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def _normalize(vec: list[float]) -> list[float]:
    n = _norm(vec)
    if n < 1e-12:
        return [0.0 for _ in vec]
    return [x / n for x in vec]


def extract_dominant_basis_pure(
    activations: list[list[float]],
    energy_keep: float = 0.95,
    max_dims: int = 32,
    power_iters: int = 25,
) -> list[list[float]]:
    """Extract orthonormal columns U_r spanning dominant reasoning activations X.

    Uses pure-Python symmetric power iteration with Hotelling deflation on
    C = (1/N) X^T X so NB-LoRA math runs identically without external libraries.
    Returns U_r as a list of k orthonormal d-dimensional basis vectors.
    """
    if not activations:
        return []
    dim = len(activations[0])
    n = len(activations)
    cov = [[0.0] * dim for _ in range(dim)]
    for x in activations:
        for i in range(dim):
            xi = x[i]
            if xi == 0.0:
                continue
            row = cov[i]
            for j in range(dim):
                row[j] += xi * x[j]
    inv_n = 1.0 / n
    for i in range(dim):
        for j in range(dim):
            cov[i][j] *= inv_n

    total_trace = sum(cov[i][i] for i in range(dim))
    if total_trace <= 1e-12:
        return []

    rng = random.Random(1337)
    basis: list[list[float]] = []
    captured = 0.0
    limit = min(dim, max_dims)

    for _ in range(limit):
        v = _normalize([rng.gauss(0.0, 1.0) for _ in range(dim)])
        for b in basis:
            proj = _dot(v, b)
            v = [vi - proj * bi for vi, bi in zip(v, b)]
        v = _normalize(v)
        if _norm(v) < 1e-9:
            break

        for _ in range(power_iters):
            w = _matvec(cov, v)
            for b in basis:
                proj = _dot(w, b)
                w = [wi - proj * bi for wi, bi in zip(w, b)]
            if _norm(w) < 1e-12:
                break
            v = _normalize(w)

        mv = _matvec(cov, v)
        eigval = max(0.0, _dot(v, mv))
        if eigval <= 1e-10:
            break

        basis.append(v)
        captured += eigval
        # Deflate C <- C - eigval * v v^T
        for i in range(dim):
            vi = eigval * v[i]
            row = cov[i]
            for j in range(dim):
                row[j] -= vi * v[j]

        if captured / total_trace >= energy_keep:
            break

    return basis


class NullBasisSubspace:
    """Pure-Python orthogonal null-space projector P_perp = I - U_r U_r^T."""

    def __init__(self, basis_vectors: list[list[float]]) -> None:
        self.basis = basis_vectors

    @classmethod
    def from_activations(
        cls,
        activations: list[list[float]],
        energy_keep: float = 0.95,
        max_dims: int = 32,
    ) -> NullBasisSubspace:
        return cls(extract_dominant_basis_pure(activations, energy_keep=energy_keep, max_dims=max_dims))

    def project_vector(self, vec: list[float]) -> list[float]:
        """Project vector v onto the null space orthogonal to U_r."""
        out = list(vec)
        for b in self.basis:
            coeff = _dot(out, b)
            out = [vi - coeff * bi for vi, bi in zip(out, b)]
        return out

    def project_matrix_rows(self, mat: list[list[float]]) -> list[list[float]]:
        """Project each row of LoRA A (r x d_in) via A <- A (I - U_r U_r^T)."""
        return [self.project_vector(row) for row in mat]

    def leakage_ratio(self, vec: list[float]) -> float:
        """Fraction of ||vec|| lying inside the protected reasoning subspace U_r."""
        n_sq = sum(x * x for x in vec)
        if n_sq <= 1e-18 or not self.basis:
            return 0.0
        in_sub_sq = sum(_dot(vec, b) ** 2 for b in self.basis)
        return round(math.sqrt(max(0.0, in_sub_sq) / n_sq), 8)


class TorchNBLoRAProjector:
    """Memory-bounded PyTorch NB-LoRA projector for PeftModel on A100.

    Accumulates streaming input activation covariances C_l = sum(X_l^T X_l)
    during a single calibration pass, extracts compact top-k reasoning basis
    U_r (d_in x k), and projects lora_A weights/gradients onto P_perp without
    allocating d_in x d_in projector tensors.
    """

    def __init__(
        self,
        energy_keep: float = 0.95,
        max_basis_dims: int = 64,
        max_cov_dim: int = 4096,
    ) -> None:
        if torch is None:  # pragma: no cover
            raise RuntimeError("PyTorch is required for TorchNBLoRAProjector")
        self.energy_keep = energy_keep
        self.max_basis_dims = max_basis_dims
        self.max_cov_dim = max_cov_dim
        self.basis_by_module: dict[str, Any] = {}

    def calibrate_from_model(
        self,
        model: Any,
        tokenizer: Any,
        calibration_prompts: list[str],
        target_suffixes: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"),
        device: str = "cuda",
    ) -> dict[str, int]:
        """Run one no-grad calibration pass and compute U_r per LoRA module."""
        covs: dict[str, Any] = {}
        counts: dict[str, int] = {}
        handles: list[Any] = []

        def make_hook(mod_name: str):
            def _hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
                x = inputs[0]
                if x is None:
                    return
                flat = x.detach().reshape(-1, x.shape[-1]).float()
                if flat.shape[1] > self.max_cov_dim:
                    return
                c = flat.T @ flat
                if mod_name not in covs:
                    covs[mod_name] = c
                    counts[mod_name] = flat.shape[0]
                else:
                    covs[mod_name] += c
                    counts[mod_name] += flat.shape[0]

            return _hook

        for name, mod in model.named_modules():
            if hasattr(mod, "lora_A") and any(name.endswith(sfx) or f".{sfx}" in name for sfx in target_suffixes):
                handles.append(mod.register_forward_pre_hook(make_hook(name)))

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                for prompt in calibration_prompts:
                    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
                    enc = {k: v.to(device) for k, v in enc.items()}
                    model(**enc)
        finally:
            for h in handles:
                h.remove()
            if was_training:
                model.train()

        ranks: dict[str, int] = {}
        for mod_name in list(covs.keys()):
            cov = covs.pop(mod_name) / max(1, counts[mod_name])
            eigvals, eigvecs = torch.linalg.eigh(cov.float())
            del cov
            # Ascending -> reverse to descending.
            eigvals = eigvals.flip(0).clamp(min=0.0)
            eigvecs = eigvecs.flip(1)
            total = eigvals.sum().clamp(min=1e-12)
            cum = torch.cumsum(eigvals, dim=0) / total
            above = (cum >= self.energy_keep).nonzero(as_tuple=False)
            k = int(above[0].item()) + 1 if above.numel() > 0 else self.max_basis_dims
            k = max(1, min(k, self.max_basis_dims, eigvecs.shape[1]))
            self.basis_by_module[mod_name] = eigvecs[:, :k].cpu().contiguous()
            del eigvals, eigvecs
            ranks[mod_name] = k
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return ranks

    @staticmethod
    def project_lora_a_tensor(weight_a: Any, u_r: Any) -> None:
        """In-place project LoRA A (r x d_in) via A <- A - (A @ U_r) @ U_r^T."""
        u = u_r.to(device=weight_a.device, dtype=weight_a.dtype)
        coeff = weight_a.data @ u
        weight_a.data.sub_(coeff @ u.T)

    def project_adapter(self, model: Any, adapter_name: str) -> int:
        """Project all targeted lora_A parameters of a specific adapter onto P_perp."""
        projected = 0
        with torch.no_grad():
            for name, mod in model.named_modules():
                if name in self.basis_by_module and hasattr(mod, "lora_A"):
                    lora_dict = mod.lora_A
                    if adapter_name in lora_dict:
                        self.project_lora_a_tensor(lora_dict[adapter_name].weight, self.basis_by_module[name])
                        projected += 1
        return projected

    def measure_subspace_leakage(self, model: Any, adapter_name: str) -> float:
        """Return mean normalized Frobenius projection ||A U_r||_F / ||A||_F across modules."""
        ratios: list[float] = []
        with torch.no_grad():
            for name, mod in model.named_modules():
                if name in self.basis_by_module and hasattr(mod, "lora_A"):
                    lora_dict = mod.lora_A
                    if adapter_name in lora_dict:
                        w = lora_dict[adapter_name].weight.data.float()
                        u = self.basis_by_module[name].to(device=w.device, dtype=torch.float32)
                        denom = float(torch.linalg.norm(w).item())
                        if denom > 1e-12:
                            num = float(torch.linalg.norm(w @ u).item())
                            ratios.append(num / denom)
        return round(sum(ratios) / max(1, len(ratios)), 6)
