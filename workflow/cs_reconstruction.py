"""Independent compressive-sensing reconstruction of sparse property maps.

This module is the second-stage workflow. It reads the zero-filled sparse
thermal-property maps and explicit sampling masks produced by
``workflow.pointwise_fitting`` and reconstructs selected channels with a
DCT-sparse FISTA solver.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat, savemat

try:
    from scipy.fft import dctn, idctn
except ImportError:  # pragma: no cover
    from scipy.fftpack import dctn, idctn


@dataclass
class ReconstructionSettings:
    """Numerical settings for DCT-FISTA reconstruction."""

    transform: str = "log"
    lambda_ratio: float = 1e-4
    max_iter: int = 800
    tol: float = 1e-7
    objective_stride: int = 20
    clip_to_fit_bounds: bool = True

    def validate(self) -> None:
        if self.transform not in {"log", "linear"}:
            raise ValueError("transform must be either 'log' or 'linear'")
        if self.lambda_ratio < 0:
            raise ValueError("lambda_ratio must be non-negative")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if self.tol <= 0:
            raise ValueError("tol must be positive")
        if self.objective_stride <= 0:
            raise ValueError("objective_stride must be positive")


def _decode_matlab_names(value: Any) -> List[str]:
    """Convert MATLAB string/cell representations into a Python name list."""

    if value is None:
        return []
    names: List[str] = []
    for item in np.asarray(value, dtype=object).reshape(-1):
        while isinstance(item, np.ndarray) and item.size == 1:
            item = item.reshape(-1)[0]
        if isinstance(item, bytes):
            item = item.decode("utf-8", errors="replace")
        names.append(str(item).strip())
    return names


def load_sparse_property_file(path: str | Path) -> Dict[str, Any]:
    """Load sparse thermal-property maps and masks from a MAT file.

    The preferred variables are ``thermal_property_maps`` and
    ``sampling_masks``. Compatibility aliases from previous versions are also
    accepted.
    """

    path = Path(path).expanduser().resolve()
    raw = loadmat(str(path), squeeze_me=True, struct_as_record=False)

    map_key = next(
        (
            key
            for key in (
                "thermal_property_maps",
                "sparse_parameter_maps",
                "sparse_fitted_parameter_maps",
            )
            if key in raw
        ),
        None,
    )
    if map_key is None:
        raise KeyError("No sparse thermal-property map variable was found")

    maps = np.asarray(raw[map_key], dtype=float).squeeze()
    if maps.ndim == 2:
        maps = maps[:, :, None]
    if maps.ndim != 3:
        raise ValueError("Sparse property maps must have shape (ny, nx, n_parameters)")

    mask_key = next(
        (
            key
            for key in (
                "sampling_masks",
                "property_available_maps",
                "property_valid_mask",
                "sampling_mask",
            )
            if key in raw
        ),
        None,
    )
    if mask_key is None:
        masks = np.isfinite(maps) & (maps != 0)
    else:
        masks = np.asarray(raw[mask_key]).squeeze().astype(bool)
        if masks.ndim == 2:
            masks = np.repeat(masks[:, :, None], maps.shape[2], axis=2)
        if masks.shape == (maps.shape[2],) + maps.shape[:2]:
            masks = np.moveaxis(masks, 0, -1)
        if masks.shape != maps.shape:
            raise ValueError("sampling_masks must match thermal_property_maps")

    names = _decode_matlab_names(raw.get("parameter_names"))
    if not names:
        names = [f"parameter_{index + 1}" for index in range(maps.shape[2])]
    if len(names) != maps.shape[2]:
        raise ValueError("parameter_names length does not match the property channels")

    lower = np.asarray(
        raw.get("parameter_lower_bounds", np.full(maps.shape[2], -np.inf)),
        dtype=float,
    ).reshape(-1)
    upper = np.asarray(
        raw.get("parameter_upper_bounds", np.full(maps.shape[2], np.inf)),
        dtype=float,
    ).reshape(-1)
    if lower.size != maps.shape[2] or upper.size != maps.shape[2]:
        lower = np.full(maps.shape[2], -np.inf)
        upper = np.full(maps.shape[2], np.inf)

    ny, nx, _ = maps.shape
    x_default = np.tile(np.arange(nx, dtype=float), (ny, 1))
    y_default = np.tile(np.arange(ny, dtype=float)[:, None], (1, nx))
    x_image = np.asarray(raw.get("x_image", raw.get("x", x_default)), dtype=float)
    y_image = np.asarray(raw.get("y_image", raw.get("y", y_default)), dtype=float)
    if x_image.shape != (ny, nx) or y_image.shape != (ny, nx):
        x_image, y_image = x_default, y_default

    return {
        "path": path,
        "thermal_property_maps": maps,
        "sampling_masks": masks,
        "parameter_names": names,
        "parameter_lower_bounds": lower,
        "parameter_upper_bounds": upper,
        "x_image": x_image,
        "y_image": y_image,
        "image_shape": (ny, nx),
    }


def soft_threshold(values: np.ndarray, threshold: float) -> np.ndarray:
    """Apply the elementwise proximal operator of the L1 norm."""

    values = np.asarray(values, dtype=float)
    return np.sign(values) * np.maximum(np.abs(values) - float(threshold), 0.0)


def sample_image_column_major(
    image: np.ndarray, sample_indices: np.ndarray
) -> np.ndarray:
    """Sample an image using MATLAB-compatible column-major indices."""

    return np.asarray(image).reshape(-1, order="F")[np.asarray(sample_indices, int)]


def scatter_samples_column_major(
    values: np.ndarray,
    sample_indices: np.ndarray,
    image_shape: Tuple[int, int],
) -> np.ndarray:
    """Scatter values into a zero image using column-major indices."""

    flat = np.zeros(int(np.prod(image_shape)), dtype=float)
    np.add.at(flat, np.asarray(sample_indices, dtype=np.int64), np.asarray(values, float))
    return flat.reshape(image_shape, order="F")


def reconstruct_dct_fista(
    measurements: np.ndarray,
    sample_indices: np.ndarray,
    image_shape: Tuple[int, int],
    settings: Optional[ReconstructionSettings] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Reconstruct one image from sparse samples with DCT-FISTA.

    The optimized objective is
    ``0.5 * ||P IDCT(c) - y||_2^2 + lambda * ||c||_1``.
    """

    settings = settings or ReconstructionSettings()
    settings.validate()
    measurements = np.asarray(measurements, dtype=float).reshape(-1)
    sample_indices = np.asarray(sample_indices, dtype=np.int64).reshape(-1)
    image_shape = tuple(map(int, image_shape))
    number_of_pixels = int(np.prod(image_shape))

    if measurements.size != sample_indices.size:
        raise ValueError("measurements and sample_indices must have equal length")
    if measurements.size == 0:
        raise ValueError("At least one measurement is required")
    if not np.all(np.isfinite(measurements)):
        raise ValueError("measurements contains NaN or infinity")
    if np.any(sample_indices < 0) or np.any(sample_indices >= number_of_pixels):
        raise ValueError("sample_indices contains an out-of-range index")

    backprojection = scatter_samples_column_major(
        measurements, sample_indices, image_shape
    )
    initial_coefficients = dctn(backprojection, type=2, norm="ortho")
    scale = float(np.max(np.abs(initial_coefficients)))
    regularization = settings.lambda_ratio * scale if scale > 0 else 0.0

    coefficients = np.zeros(image_shape, dtype=float)
    auxiliary = coefficients.copy()
    momentum = 1.0
    previous_objective: Optional[float] = None
    objective_history: List[float] = []
    relative_change_history: List[float] = []

    for iteration in range(int(settings.max_iter)):
        predicted_image = idctn(auxiliary, type=2, norm="ortho")
        prediction = sample_image_column_major(predicted_image, sample_indices)
        residual = prediction - measurements
        gradient_image = scatter_samples_column_major(
            residual, sample_indices, image_shape
        )
        gradient = dctn(gradient_image, type=2, norm="ortho")
        new_coefficients = soft_threshold(auxiliary - gradient, regularization)
        new_momentum = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * momentum**2))
        auxiliary = new_coefficients + (
            (momentum - 1.0) / new_momentum
        ) * (new_coefficients - coefficients)
        coefficients = new_coefficients
        momentum = new_momentum

        if (
            iteration % int(settings.objective_stride) == 0
            or iteration == int(settings.max_iter) - 1
        ):
            objective_image = idctn(coefficients, type=2, norm="ortho")
            objective_prediction = sample_image_column_major(
                objective_image, sample_indices
            )
            objective_residual = objective_prediction - measurements
            objective = float(
                0.5 * np.dot(objective_residual, objective_residual)
                + regularization * np.sum(np.abs(coefficients))
            )
            objective_history.append(objective)
            if previous_objective is not None:
                relative_change = abs(objective - previous_objective) / (
                    abs(previous_objective) + 1e-15
                )
                relative_change_history.append(relative_change)
                if relative_change < settings.tol:
                    break
            previous_objective = objective

    reconstructed = idctn(coefficients, type=2, norm="ortho")
    return reconstructed, {
        "iterations": iteration + 1,
        "lambda": regularization,
        "lambda_ratio": settings.lambda_ratio,
        "objective_history": np.asarray(objective_history),
        "relative_change_history": np.asarray(relative_change_history),
    }


class SparsePropertyReconstructor:
    """Select and reconstruct property channels from a sparse fitting result."""

    def __init__(
        self,
        data: Dict[str, Any],
        settings: Optional[ReconstructionSettings] = None,
    ) -> None:
        self.data = data
        self.settings = settings or ReconstructionSettings()
        self.settings.validate()
        self.reconstructed_property_maps = np.full_like(
            data["thermal_property_maps"], np.nan, dtype=float
        )
        self.reconstructed_masks = np.zeros_like(data["sampling_masks"], dtype=bool)
        self.reconstruction_info: Dict[str, Dict[str, Any]] = {}

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        settings: Optional[ReconstructionSettings] = None,
    ) -> "SparsePropertyReconstructor":
        """Create a reconstructor from a pointwise-fitting MAT result."""

        return cls(load_sparse_property_file(path), settings=settings)

    @property
    def parameter_names(self) -> List[str]:
        return list(self.data["parameter_names"])

    def reconstruct(
        self,
        selected_parameters: Optional[Sequence[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Reconstruct selected channels; ``None`` reconstructs all channels."""

        selected = self.parameter_names if selected_parameters is None else list(selected_parameters)
        unknown = sorted(set(selected) - set(self.parameter_names))
        if unknown:
            raise ValueError(f"Unknown parameter names: {unknown}")

        maps = self.data["thermal_property_maps"]
        masks = self.data["sampling_masks"]
        ny, nx, _ = maps.shape

        for name in selected:
            index = self.parameter_names.index(name)
            mask = masks[:, :, index] & np.isfinite(maps[:, :, index])
            sample_indices = np.flatnonzero(mask.reshape(-1, order="F"))
            values = maps[:, :, index].reshape(-1, order="F")[sample_indices]
            if values.size == 0:
                self.reconstruction_info[name] = {
                    "status": "skipped_no_samples",
                    "sample_count": 0,
                }
                continue

            if self.settings.transform == "log":
                if np.any(values <= 0):
                    raise ValueError(
                        f"{name} contains non-positive samples and cannot be reconstructed in log space"
                    )
                measurements = np.log(values)
            else:
                measurements = values

            reconstructed_domain, info = reconstruct_dct_fista(
                measurements,
                sample_indices,
                (ny, nx),
                settings=self.settings,
            )
            reconstructed = (
                np.exp(reconstructed_domain)
                if self.settings.transform == "log"
                else reconstructed_domain
            )
            if self.settings.clip_to_fit_bounds:
                low = float(self.data["parameter_lower_bounds"][index])
                high = float(self.data["parameter_upper_bounds"][index])
                reconstructed = np.clip(reconstructed, low, high)

            predicted_samples = sample_image_column_major(
                reconstructed, sample_indices
            )
            rmse = float(np.sqrt(np.mean((predicted_samples - values) ** 2)))
            nrmse = rmse / max(float(np.sqrt(np.mean(values**2))), 1e-30)
            self.reconstructed_property_maps[:, :, index] = reconstructed
            self.reconstructed_masks[:, :, index] = True
            info.update(
                {
                    "status": "ok",
                    "parameter_name": name,
                    "sample_count": int(values.size),
                    "sample_indices_zero_based": sample_indices,
                    "sample_rmse": rmse,
                    "sample_nrmse": nrmse,
                }
            )
            self.reconstruction_info[name] = info

        return self.reconstruction_info

    def save_results(
        self,
        output_directory: str | Path,
        colorbar_ranges: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
    ) -> Dict[str, Path]:
        """Save reconstructed maps to MAT, CSV, and diagnostic PNG files.

        ``colorbar_ranges`` is used only for plotting. Values use the native
        thermal-property units, matching Stage 1. For example, use
        ``(20.0e6, 40.0e6)`` for G_after_layer_2 in W/(m^2*K).
        Use ``(None, None)`` or omit a parameter to select the range automatically.
        """

        output_directory = Path(output_directory).expanduser().resolve()
        output_directory.mkdir(parents=True, exist_ok=True)
        mat_path = output_directory / "cs_reconstruction_results.mat"
        savemat(
            str(mat_path),
            {
                "reconstructed_property_maps": self.reconstructed_property_maps,
                "reconstructed_parameter_names": np.asarray(
                    self.parameter_names, dtype=object
                ),
                "source_sparse_property_maps": self.data["thermal_property_maps"],
                "source_sampling_masks": self.data["sampling_masks"].astype(np.uint8),
                "x_image": self.data["x_image"],
                "y_image": self.data["y_image"],
            },
            do_compression=True,
        )

        for index, name in enumerate(self.parameter_names):
            if not self.reconstructed_masks[:, :, index].any():
                continue
            np.savetxt(
                output_directory / f"{name}_reconstructed.csv",
                self.reconstructed_property_maps[:, :, index],
                delimiter=",",
            )
            plot_range = None if colorbar_ranges is None else colorbar_ranges.get(name)
            fig = self.plot_parameter(name, colorbar_range=plot_range)
            fig.savefig(output_directory / f"{name}_comparison.png", dpi=200)
            plt.close(fig)
        return {"mat": mat_path, "directory": output_directory}

    def plot_parameter(
        self,
        name: str,
        colorbar_range: Optional[Tuple[Optional[float], Optional[float]]] = None,
    ) -> plt.Figure:
        """Plot one sparse map and reconstructed map in the Stage-1 style.

        ``colorbar_range`` uses native thermal-property units, exactly as in
        Stage 1. For example, ``(20.0e6, 40.0e6)`` sets the G range to
        20--40 MW/(m^2*K) while keeping the stored values in W/(m^2*K).
        Use ``None`` or ``(None, None)`` for automatic Matplotlib limits.
        """

        if name not in self.parameter_names:
            raise ValueError(f"Unknown parameter name: {name}")
        index = self.parameter_names.index(name)
        if not self.reconstructed_masks[:, :, index].any():
            raise RuntimeError(f"{name} has not been reconstructed")

        sparse_map = self.data["thermal_property_maps"][:, :, index]
        sampling_mask = self.data["sampling_masks"][:, :, index]
        reconstructed = self.reconstructed_property_maps[:, :, index]
        sparse_display = np.ma.masked_where(~sampling_mask, sparse_map)

        if colorbar_range is None:
            vmin, vmax = None, None
        else:
            if len(colorbar_range) != 2:
                raise ValueError("colorbar_range must be a (vmin, vmax) pair")
            vmin, vmax = colorbar_range
            if vmin is not None:
                vmin = float(vmin)
            if vmax is not None:
                vmax = float(vmax)
            if vmin is not None and vmax is not None and vmin >= vmax:
                raise ValueError("colorbar vmin must be smaller than vmax")

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), constrained_layout=True)
        shown0 = axes[0].imshow(
            sparse_display,
            origin="lower",
            aspect="equal",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
        )
        axes[0].set_title(f"Sparse property map: {name}")
        axes[0].set_xlabel("x pixel")
        axes[0].set_ylabel("y pixel")
        fig.colorbar(shown0, ax=axes[0])

        shown1 = axes[1].imshow(
            reconstructed,
            origin="lower",
            aspect="equal",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
        )
        axes[1].set_title(f"DCT-FISTA reconstruction: {name}")
        axes[1].set_xlabel("x pixel")
        axes[1].set_ylabel("y pixel")
        fig.colorbar(shown1, ax=axes[1])
        return fig

    def plot_objective(self, name: str) -> plt.Figure:
        """Plot the sampled objective history for one reconstructed channel."""

        if name not in self.reconstruction_info:
            raise RuntimeError(f"{name} has not been reconstructed")
        history = np.asarray(
            self.reconstruction_info[name].get("objective_history", []), dtype=float
        )
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        ax.semilogy(np.arange(history.size), history, marker="o")
        ax.set_title(f"FISTA objective history: {name}")
        ax.set_xlabel("Recorded objective step")
        ax.set_ylabel("Objective")
        ax.grid(True, alpha=0.3)
        return fig
