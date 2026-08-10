"""Incremental pointwise FDTR phase fitting.

This module contains the complete first-stage workflow:

1. Read sparse multi-frequency FDTR phase data from MATLAB files.
2. Configure the multilayer model with MATLAB-style arrays.
3. Fit selected thermal parameters independently at sampled pixels.
4. Skip previously fitted pixels when additional measurement matrices are added.
5. Save zero-filled sparse thermal-property maps together with explicit masks.

The MATLAB-style parameter matrix uses the row order
``d, C, kxx, kyy, kzz, kxy, kyz, kxz, Rth``.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import platform
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, MutableMapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    threadpool_limits = None
from scipy.io import loadmat, savemat
from scipy.optimize import least_squares

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable: Iterable[Any], **_: Any) -> Iterable[Any]:
        return iterable


ParameterSpec = Dict[str, Any]
ModelLibrary = Tuple[np.ndarray, np.ndarray]


@dataclass
class FDTRModelParameters:
    """MATLAB-style multilayer FDTR model parameters.

    Parameters
    ----------
    Paras:
        Array with shape ``(9, n_layers)``. Rows are ordered as
        ``d, C, kxx, kyy, kzz, kxy, kyz, kxz, Rth``.
    Fit_flags:
        Integer array with the same shape as ``Paras``. A value of one marks a
        model parameter for fitting.
    iso_flags:
        Layer flags: 0 for fully anisotropic, 1 for three-dimensional
        isotropic, and 2 for in-plane isotropic.
    R0, R1:
        Pump and probe x/y radii in metres. Each can be shaped ``(2,)`` or
        ``(1, 2)``.
    vec_offset:
        Pump-probe x/y offset in metres.
    TransducerLayer_No:
        One-based transducer-layer index, following the MATLAB convention.
    bounds_override:
        Optional per-parameter fitting bounds keyed by generated parameter name.
    """

    Paras: np.ndarray
    Fit_flags: np.ndarray
    iso_flags: np.ndarray
    R0: np.ndarray
    R1: np.ndarray
    vec_offset: np.ndarray
    TransducerLayer_No: int = 1
    Mesh: int = 10
    IntegrationBound: float = 7.0
    bounds_override: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    def validate(self) -> None:
        self.Paras = np.asarray(self.Paras, dtype=float)
        self.Fit_flags = np.asarray(self.Fit_flags, dtype=int)
        self.iso_flags = np.asarray(self.iso_flags, dtype=int).reshape(-1)
        self.R0 = np.asarray(self.R0, dtype=float).reshape(1, 2)
        self.R1 = np.asarray(self.R1, dtype=float).reshape(1, 2)
        self.vec_offset = np.asarray(self.vec_offset, dtype=float).reshape(2, 1)

        if self.Paras.ndim != 2 or self.Paras.shape[0] != 9:
            raise ValueError("Paras must have shape (9, n_layers)")
        if self.Fit_flags.shape != self.Paras.shape:
            raise ValueError("Fit_flags must have the same shape as Paras")
        if self.iso_flags.size != self.Paras.shape[1]:
            raise ValueError("iso_flags length must equal the number of layers")
        if not 1 <= int(self.TransducerLayer_No) <= self.Paras.shape[1]:
            raise ValueError("TransducerLayer_No is outside the valid layer range")
        if int(self.Mesh) <= 0:
            raise ValueError("Mesh must be a positive integer")
        if float(self.IntegrationBound) <= 0:
            raise ValueError("IntegrationBound must be positive")


@dataclass
class FittingSettings:
    """Numerical settings for incremental pointwise fitting.

    Parallel execution is controlled by ``n_jobs``:

    - ``1`` runs serially;
    - a positive integer uses that many worker processes;
    - ``-1`` uses all logical CPU cores;
    - ``-2`` uses all logical CPU cores except one.

    ``parallel_start_method='auto'`` is cross-platform. It resolves to
    ``'spawn'`` on Windows and macOS, and to ``'forkserver'`` on Linux when
    available (otherwise ``'spawn'``). Explicit start methods are accepted,
    but methods unavailable on the current platform automatically fall back
    to the platform-safe choice with a warning.
    """

    min_valid_frequencies: int = 6
    max_nfev: int = 40
    library_points: int = 180
    max_accepted_rmse_deg: Optional[float] = None
    max_fit_points: Optional[int] = None
    retry_failed_points: bool = False
    n_jobs: int = -2
    parallel_start_method: Optional[str] = "auto"
    parallel_chunksize: int = 1
    limit_worker_threads: bool = True
    parallel_fallback_to_serial: bool = True

    def validate(self) -> None:
        if self.min_valid_frequencies <= 0:
            raise ValueError("min_valid_frequencies must be positive")
        if self.max_nfev <= 0:
            raise ValueError("max_nfev must be positive")
        if self.library_points < 2:
            raise ValueError("library_points must be at least 2")
        if self.max_fit_points is not None and self.max_fit_points <= 0:
            raise ValueError("max_fit_points must be positive when provided")
        if self.n_jobs == 0:
            raise ValueError("n_jobs cannot be zero")
        if self.parallel_chunksize <= 0:
            raise ValueError("parallel_chunksize must be positive")
        allowed_methods = {None, "auto", "fork", "spawn", "forkserver"}
        if self.parallel_start_method not in allowed_methods:
            raise ValueError(
                "parallel_start_method must be None, 'auto', 'fork', 'spawn', "
                "or 'forkserver'"
            )


def default_bounds_for_spec(kind: str, initial: float) -> Tuple[float, float]:
    """Return conservative default bounds for one fitted parameter."""

    initial = float(initial)
    if kind == "d":
        return max(initial / 10.0, 1e-12), max(initial * 10.0, 1e-11)
    if kind == "C":
        return max(initial / 5.0, 1e3), max(initial * 5.0, 1e4)
    if kind in {"k_iso", "k_inplane", "k_crossplane", "k_direct"}:
        return 0.05, 5000.0
    if kind == "G":
        return 1e4, 5e9
    if kind == "cross_k":
        span = max(abs(initial) * 10.0, 1000.0)
        return -span, span
    raise ValueError(f"Unknown parameter kind: {kind}")


def build_parameter_specs(
    Paras: np.ndarray,
    Fit_flags: np.ndarray,
    iso_flags: np.ndarray,
    bounds_override: Optional[Dict[str, Tuple[float, float]]] = None,
) -> List[ParameterSpec]:
    """Convert MATLAB-style fit flags into an ordered fitted-parameter list."""

    Paras = np.asarray(Paras, dtype=float)
    Fit_flags = np.asarray(Fit_flags, dtype=int)
    iso_flags = np.asarray(iso_flags, dtype=int).reshape(-1)
    bounds_override = bounds_override or {}

    if Paras.ndim != 2 or Paras.shape[0] != 9:
        raise ValueError("Paras must have shape (9, n_layers)")
    if Fit_flags.shape != Paras.shape:
        raise ValueError("Fit_flags must have the same shape as Paras")
    if iso_flags.size != Paras.shape[1]:
        raise ValueError("iso_flags length must equal the number of layers")

    specs: List[ParameterSpec] = []

    def add(
        name: str,
        kind: str,
        layer: int,
        initial: float,
        row: Optional[int] = None,
        transform: str = "log",
    ) -> None:
        bounds = tuple(
            map(float, bounds_override.get(name, default_bounds_for_spec(kind, initial)))
        )
        if not bounds[0] < bounds[1]:
            raise ValueError(f"Invalid bounds for {name}: {bounds}")
        spec: ParameterSpec = {
            "name": name,
            "kind": kind,
            "layer": int(layer),
            "initial": float(initial),
            "bounds": bounds,
            "transform": transform,
        }
        if row is not None:
            spec["row"] = int(row)
        specs.append(spec)

    for layer in range(Paras.shape[1]):
        layer_no = layer + 1
        if Fit_flags[0, layer]:
            add(f"d_layer_{layer_no}", "d", layer, Paras[0, layer], row=0)
        if Fit_flags[1, layer]:
            add(f"C_layer_{layer_no}", "C", layer, Paras[1, layer], row=1)

        conductivity_flags = Fit_flags[2:5, layer]
        if np.any(conductivity_flags):
            if iso_flags[layer] == 1:
                add(f"k_iso_layer_{layer_no}", "k_iso", layer, Paras[4, layer])
            elif iso_flags[layer] == 2:
                if conductivity_flags[0] or conductivity_flags[1]:
                    add(
                        f"k_inplane_layer_{layer_no}",
                        "k_inplane",
                        layer,
                        Paras[3, layer],
                    )
                if conductivity_flags[2]:
                    add(
                        f"k_crossplane_layer_{layer_no}",
                        "k_crossplane",
                        layer,
                        Paras[4, layer],
                        row=4,
                    )
            else:
                for row, label in zip((2, 3, 4), ("kxx", "kyy", "kzz")):
                    if Fit_flags[row, layer]:
                        add(
                            f"{label}_layer_{layer_no}",
                            "k_direct",
                            layer,
                            Paras[row, layer],
                            row=row,
                        )

        for row, label in zip((5, 6, 7), ("kxy", "kyz", "kxz")):
            if Fit_flags[row, layer]:
                add(
                    f"{label}_layer_{layer_no}",
                    "cross_k",
                    layer,
                    Paras[row, layer],
                    row=row,
                    transform="linear",
                )

        if Fit_flags[8, layer]:
            rth = float(Paras[8, layer])
            if not np.isfinite(rth) or rth <= 0:
                raise ValueError(
                    f"Rth for layer {layer_no} must be finite and positive when fitted"
                )
            add(f"G_after_layer_{layer_no}", "G", layer, 1.0 / rth)

    if not specs:
        raise ValueError("No fitted parameter was selected in Fit_flags")
    return specs


def parameter_names(specs: Sequence[ParameterSpec]) -> List[str]:
    """Return fitted-parameter names in storage order."""

    return [str(spec["name"]) for spec in specs]


def cell_maps_to_cube(cell_value: Any, name: str) -> np.ndarray:
    """Convert a MATLAB cell array or numeric array into (ny, nx, n) form."""

    array = np.asarray(cell_value)
    if array.dtype == object:
        items = np.ravel(array)
        maps = [np.asarray(item, dtype=float).squeeze() for item in items]
        if not maps:
            raise ValueError(f"{name} is empty")
        shapes = {item.shape for item in maps}
        if len(shapes) != 1 or maps[0].ndim != 2:
            raise ValueError(
                f"All maps in {name} must be two-dimensional with identical shape"
            )
        return np.stack(maps, axis=-1)

    array = np.asarray(array, dtype=float).squeeze()
    if array.ndim == 2:
        return array[:, :, None]
    if array.ndim != 3:
        raise ValueError(f"{name} must be a MATLAB cell array or 3D numeric array")
    return array


def pixel_coordinate_grid(image_shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Return x/y pixel-coordinate arrays for an image shape."""

    ny, nx = map(int, image_shape)
    x = np.tile(np.arange(nx, dtype=float), (ny, 1))
    y = np.tile(np.arange(ny, dtype=float)[:, None], (1, nx))
    return x, y


def load_fdtr_signal_mat(path: str | Path) -> Dict[str, Any]:
    """Load sparse FDTR signals and detect actual nonzero positions.

    Required variables are ``Frequencies``, ``R``, and ``Phi``. Stored random
    sampling matrices are intentionally ignored.
    """

    path = Path(path).expanduser().resolve()
    mat_data = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    required = ("Frequencies", "R", "Phi")
    missing = [key for key in required if key not in mat_data]
    if missing:
        raise KeyError(f"MAT file is missing required variables: {missing}")

    frequencies_hz = np.asarray(mat_data["Frequencies"], dtype=float).reshape(-1)
    r_cube = cell_maps_to_cube(mat_data["R"], "R")
    phi_cube = cell_maps_to_cube(mat_data["Phi"], "Phi")
    if r_cube.shape != phi_cube.shape:
        raise ValueError(f"R and Phi shapes differ: {r_cube.shape} versus {phi_cube.shape}")

    if r_cube.shape[-1] != frequencies_hz.size:
        if r_cube.shape[0] == frequencies_hz.size:
            r_cube = np.moveaxis(r_cube, 0, -1)
            phi_cube = np.moveaxis(phi_cube, 0, -1)
        else:
            raise ValueError("The number of frequencies does not match the R/Phi cube")

    ny, nx, nf = r_cube.shape
    x_default, y_default = pixel_coordinate_grid((ny, nx))
    x_image = np.asarray(mat_data.get("x", x_default), dtype=float)
    y_image = np.asarray(mat_data.get("y", y_default), dtype=float)
    coordinates_provided = x_image.shape == (ny, nx) and y_image.shape == (ny, nx)
    if not coordinates_provided:
        warnings.warn(
            "The x/y coordinate arrays do not match the signal image; pixel coordinates will be used",
            RuntimeWarning,
        )
        x_image, y_image = x_default, y_default

    support_mask = (np.abs(r_cube) > 0) | (np.abs(phi_cube) > 0)
    support_mask &= np.isfinite(r_cube) & np.isfinite(phi_cube)

    return {
        "path": path,
        "frequencies_hz": frequencies_hz,
        "R_sparse": r_cube,
        "Phi_sparse_deg": phi_cube,
        "support_mask": support_mask,
        "counts_by_frequency": support_mask.reshape(ny * nx, nf, order="F").sum(axis=0),
        "x_image": x_image,
        "y_image": y_image,
        "shape": (ny, nx, nf),
        "image_shape": (ny, nx),
        "coordinates_provided": coordinates_provided,
    }


def apply_isotropy(Paras: np.ndarray, iso_flags: np.ndarray) -> np.ndarray:
    """Apply per-layer isotropy constraints."""

    parameters = np.asarray(Paras, dtype=float).copy()
    flags = np.asarray(iso_flags, dtype=int).reshape(-1)
    isotropic_3d = flags == 1
    parameters[2, isotropic_3d] = parameters[4, isotropic_3d]
    parameters[3, isotropic_3d] = parameters[4, isotropic_3d]
    isotropic_in_plane = flags == 2
    parameters[2, isotropic_in_plane] = parameters[3, isotropic_in_plane]
    parameters[5:8, flags > 0] = 0.0
    return parameters


def homega_offset(
    frequencies_hz: np.ndarray,
    Paras: np.ndarray,
    r0_xy: np.ndarray,
    r1_xy: np.ndarray,
    offset_xy: np.ndarray,
    transducer_layer_no: int,
    mesh: int = 10,
    integration_bound: float = 7.0,
) -> np.ndarray:
    """Evaluate the multilayer complex FDTR thermal response."""

    parameters = np.asarray(Paras, dtype=float)
    d, heat_capacity, kxx, kyy, kzz, kxy, kyz, kxz, rth = parameters
    number_of_layers = parameters.shape[1]
    transducer_index = int(transducer_layer_no) - 1
    if transducer_index < 0 or transducer_index >= number_of_layers:
        raise ValueError("transducer_layer_no is outside the valid layer range")

    r0x, r0y = np.asarray(r0_xy, dtype=float).reshape(2)
    r1x, r1y = np.asarray(r1_xy, dtype=float).reshape(2)
    x0, y0 = np.asarray(offset_xy, dtype=float).reshape(2)

    dxi = 2.0 * np.sqrt(8.0 / (r0x**2 + r1x**2)) / float(mesh)
    deta = 2.0 * np.sqrt(8.0 / (r0y**2 + r1y**2)) / float(mesh)
    max_xi = float(integration_bound) / np.sqrt(r0x**2 + r1x**2)
    max_eta = float(integration_bound) / np.sqrt(r0y**2 + r1y**2)
    xi = np.arange(-max_xi, max_xi + 0.5 * dxi, dxi)
    eta = np.arange(-max_eta, max_eta + 0.5 * deta, deta)
    xi_grid, eta_grid = np.meshgrid(xi, eta, indexing="xy")

    pump_kernel = 1.0 / (2.0 * np.pi) * np.exp(
        -(xi_grid**2 * r0x**2 + eta_grid**2 * r0y**2) / 8.0
    )
    probe_kernel = 1.0 / (2.0 * np.pi) * np.exp(
        -(xi_grid**2 * r1x**2 + eta_grid**2 * r1y**2) / 8.0
    ) * np.exp(-1j * (xi_grid * x0 + eta_grid * y0))

    tiny = np.finfo(float).tiny
    response = np.empty(np.asarray(frequencies_hz).size, dtype=np.complex128)

    def layer_matrix(layer: int, omega: float) -> Tuple[np.ndarray, ...]:
        kz_safe = max(abs(kzz[layer]), tiny)
        l1 = (
            1j * omega * heat_capacity[layer] / kz_safe
            + kxx[layer] / kz_safe * xi_grid**2
            + 2.0 * kxy[layer] / kz_safe * xi_grid * eta_grid
            + kyy[layer] / kz_safe * eta_grid**2
        )
        l2 = 2j * (
            kxz[layer] / kz_safe * xi_grid + kyz[layer] / kz_safe * eta_grid
        )
        q = np.sqrt(l1 + (l2 / 2.0) ** 2)
        q_safe = np.where(np.abs(q) < tiny, tiny + 0j, q)
        qd = q * d[layer]
        l2d = l2 * d[layer]
        qd_limited = np.clip(qd.real, -50.0, 50.0) + 1j * qd.imag
        sinh_qd = np.sinh(qd_limited)
        cosh_qd = np.cosh(qd_limited)
        large = qd.real > 7.0
        sinh_qd[large] = 1.0
        cosh_qd[large] = 1.0
        ai = np.exp(-l2d / 2.0) * cosh_qd
        bi = -np.exp(-l2d / 2.0) / kz_safe / q_safe * sinh_qd - rth[layer]
        ci = -np.exp(-l2d / 2.0) * kz_safe * q * sinh_qd
        di = np.exp(l2d / 2.0) * cosh_qd
        return ai, bi, ci, di

    for index, frequency in enumerate(np.asarray(frequencies_hz, dtype=float)):
        omega = 2.0 * np.pi * frequency
        shape = xi_grid.shape
        ap = np.ones(shape, dtype=np.complex128)
        bp = np.zeros(shape, dtype=np.complex128)
        cp = np.zeros(shape, dtype=np.complex128)
        dp = np.ones(shape, dtype=np.complex128)

        for layer in range(transducer_index, number_of_layers):
            ai, bi, ci, di = layer_matrix(layer, omega)
            ap, bp, cp, dp = (
                ai * ap + bi * cp,
                ai * bp + bi * dp,
                ci * ap + di * cp,
                ci * bp + di * dp,
            )

        if transducer_index > 0:
            am = np.ones(shape, dtype=np.complex128)
            bm = np.zeros(shape, dtype=np.complex128)
            cm = np.zeros(shape, dtype=np.complex128)
            dm = np.ones(shape, dtype=np.complex128)
            for layer in range(transducer_index - 1, -1, -1):
                ai, bi, ci, di = layer_matrix(layer, omega)
                am, bm, cm, dm = (
                    ai * am + bi * cm,
                    ai * bm + bi * dm,
                    ci * am + di * cm,
                    ci * bm + di * dm,
                )
            denominator = dp * cm + dm * cp
            denominator = np.where(np.abs(denominator) < tiny, tiny + 0j, denominator)
            thermal_kernel = -dp * dm / denominator
        else:
            denominator = np.where(np.abs(cp) < tiny, tiny + 0j, cp)
            thermal_kernel = -dp / denominator

        response[index] = np.sum(
            thermal_kernel * pump_kernel * probe_kernel
        ) * dxi * deta

    return response


def fdtr_observables(
    frequencies_hz: np.ndarray,
    Paras: np.ndarray,
    iso_flags: np.ndarray,
    R0: np.ndarray,
    R1: np.ndarray,
    vec_offset: np.ndarray,
    TransducerLayer_No: int,
    mesh: int = 10,
    integration_bound: float = 7.0,
) -> Dict[str, np.ndarray]:
    """Return phase, amplitude, and normalized in-phase/quadrature signals."""

    constrained = apply_isotropy(Paras, iso_flags)
    response = homega_offset(
        frequencies_hz,
        constrained,
        np.asarray(R0, dtype=float).reshape(-1, 2)[0],
        np.asarray(R1, dtype=float).reshape(-1, 2)[0],
        np.asarray(vec_offset, dtype=float).reshape(2, -1)[:, 0],
        TransducerLayer_No,
        mesh=mesh,
        integration_bound=integration_bound,
    )
    normalization = max(abs(response[0]), np.finfo(float).tiny)
    x_component = response.real / normalization
    y_component = response.imag / normalization
    safe_x = np.where(np.abs(x_component) < 1e-300, 1e-300, x_component)
    phase = np.rad2deg(np.arctan(y_component / safe_x))
    phase_difference = np.diff(phase)
    if phase_difference.size and np.max(phase_difference) > 120.0:
        location = int(np.argmax(phase_difference))
        phase[location + 1 :] -= 180.0
    return {
        "phase": phase,
        "amplitude": np.abs(response) / normalization,
        "X": x_component,
        "Y": y_component,
        "complex_response": response,
    }


def phase_residual_deg(measured: np.ndarray, modeled: np.ndarray) -> np.ndarray:
    """Return wrapped phase residuals in [-90, 90) degrees."""

    return (
        np.asarray(measured, dtype=float)
        - np.asarray(modeled, dtype=float)
        + 90.0
    ) % 180.0 - 90.0


def apply_parameter_values(
    base_Paras: np.ndarray,
    specs: Sequence[ParameterSpec],
    values: Sequence[float],
) -> np.ndarray:
    """Insert fitted values into a copy of the multilayer parameter matrix."""

    parameters = np.asarray(base_Paras, dtype=float).copy()
    for spec, value in zip(specs, values):
        layer = int(spec["layer"])
        kind = str(spec["kind"])
        value = float(value)
        if kind == "k_iso":
            parameters[2:5, layer] = value
        elif kind == "k_inplane":
            parameters[2:4, layer] = value
        elif kind == "k_crossplane":
            parameters[4, layer] = value
        elif kind == "G":
            if value <= 0:
                raise ValueError("Interface conductance must be positive")
            parameters[8, layer] = 1.0 / value
        elif kind in {"d", "C", "k_direct", "cross_k"}:
            parameters[int(spec["row"]), layer] = value
        else:
            raise ValueError(f"Unknown parameter kind: {kind}")
    return parameters


def encode_parameter_values(
    values: Sequence[float], specs: Sequence[ParameterSpec]
) -> np.ndarray:
    """Map physical parameter values to optimizer coordinates."""

    encoded = []
    for value, spec in zip(values, specs):
        value = float(value)
        if spec["transform"] == "log":
            if value <= 0:
                raise ValueError(f"Initial value for {spec['name']} must be positive")
            encoded.append(np.log(value))
        else:
            encoded.append(value)
    return np.asarray(encoded, dtype=float)


def decode_parameter_values(
    encoded: Sequence[float], specs: Sequence[ParameterSpec]
) -> np.ndarray:
    """Map optimizer coordinates back to physical parameter values."""

    return np.asarray(
        [
            np.exp(value) if spec["transform"] == "log" else value
            for value, spec in zip(encoded, specs)
        ],
        dtype=float,
    )


def encoded_bounds(specs: Sequence[ParameterSpec]) -> Tuple[np.ndarray, np.ndarray]:
    """Return optimizer-space lower and upper bounds."""

    lower, upper = [], []
    for spec in specs:
        low, high = map(float, spec["bounds"])
        if spec["transform"] == "log":
            if low <= 0:
                raise ValueError(f"Lower bound for {spec['name']} must be positive")
            lower.append(np.log(low))
            upper.append(np.log(high))
        else:
            lower.append(low)
            upper.append(high)
    return np.asarray(lower), np.asarray(upper)


_PARALLEL_WORKER_CONTEXT: Dict[str, Any] = {}
_PARALLEL_THREADPOOL_GUARD: Any = None


def resolve_worker_count(n_jobs: int, task_count: Optional[int] = None) -> int:
    """Resolve a joblib-style worker count into an absolute process count."""

    cpu_count = os.cpu_count() or 1
    if n_jobs == 0:
        raise ValueError("n_jobs cannot be zero")
    if n_jobs < 0:
        workers = max(1, cpu_count + 1 + int(n_jobs))
    else:
        workers = max(1, int(n_jobs))
    if task_count is not None:
        workers = min(workers, max(1, int(task_count)))
    return workers


def resolve_parallel_start_method(
    requested: Optional[str] = "auto",
    *,
    platform_name: Optional[str] = None,
    available_methods: Optional[Sequence[str]] = None,
) -> str:
    """Resolve a safe multiprocessing start method across operating systems.

    Parameters
    ----------
    requested:
        ``None`` or ``"auto"`` selects a platform-safe method. Explicit
        values ``"spawn"``, ``"forkserver"``, and ``"fork"`` are also
        accepted. If an explicit method is unavailable on the current
        platform, the function warns and falls back to the automatic choice.
    platform_name:
        Optional platform override used primarily by tests. By default this is
        obtained from :func:`platform.system`.
    available_methods:
        Optional multiprocessing-method override used primarily by tests.

    Returns
    -------
    str
        A start method supported by the current Python runtime.
    """

    system_name = (platform_name or platform.system()).strip().lower()
    available = list(
        mp.get_all_start_methods() if available_methods is None else available_methods
    )
    if not available:
        raise RuntimeError("No multiprocessing start method is available")

    def automatic_choice() -> str:
        # Windows only supports spawn. Spawn is also the safest choice on
        # macOS because forking a multithreaded scientific Python process can
        # be unsafe. Linux prefers forkserver for isolation from Jupyter
        # kernel threads while retaining lower overhead than repeated spawn.
        if system_name.startswith("win"):
            return "spawn" if "spawn" in available else available[0]
        if system_name in {"darwin", "mac", "macos"}:
            return "spawn" if "spawn" in available else available[0]
        if system_name.startswith("linux"):
            if "forkserver" in available:
                return "forkserver"
            if "spawn" in available:
                return "spawn"
            return available[0]
        if "spawn" in available:
            return "spawn"
        return available[0]

    normalized = "auto" if requested is None else str(requested).lower()
    if normalized == "auto":
        return automatic_choice()

    if normalized not in {"spawn", "forkserver", "fork"}:
        raise ValueError(
            "requested start method must be 'auto', 'spawn', 'forkserver', or 'fork'"
        )

    if normalized not in available:
        fallback = automatic_choice()
        warnings.warn(
            f"Multiprocessing start method '{normalized}' is unavailable on "
            f"{platform_name or platform.system()}; using '{fallback}' instead.",
            RuntimeWarning,
        )
        return fallback

    return normalized


def parallel_runtime_info(
    settings: FittingSettings,
    task_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Return a compact description of the resolved parallel environment."""

    return {
        "platform": platform.system(),
        "python": platform.python_version(),
        "runtime": "jupyter" if "ipykernel" in sys.modules else "python",
        "logical_cpu_count": int(os.cpu_count() or 1),
        "workers": int(resolve_worker_count(settings.n_jobs, task_count)),
        "start_method": resolve_parallel_start_method(
            settings.parallel_start_method
        ),
        "threadpool_limit_enabled": bool(settings.limit_worker_threads),
    }


def _model_phase_for_values(
    values: Sequence[float],
    frequencies_hz: np.ndarray,
    model: FDTRModelParameters,
    specs: Sequence[ParameterSpec],
) -> np.ndarray:
    parameters = apply_parameter_values(model.Paras, specs, values)
    return fdtr_observables(
        frequencies_hz,
        parameters,
        model.iso_flags,
        model.R0,
        model.R1,
        model.vec_offset,
        model.TransducerLayer_No,
        mesh=model.Mesh,
        integration_bound=model.IntegrationBound,
    )["phase"]


def _initialize_parallel_worker(
    context: Dict[str, Any],
    limit_worker_threads: bool,
) -> None:
    """Install read-only fitting data once in each worker process."""

    global _PARALLEL_WORKER_CONTEXT, _PARALLEL_THREADPOOL_GUARD
    _PARALLEL_WORKER_CONTEXT = context
    if limit_worker_threads and threadpool_limits is not None:
        # Each fitting worker should use one BLAS/OpenMP thread. Without this
        # limit, N processes can each create another N threads and slow down.
        _PARALLEL_THREADPOOL_GUARD = threadpool_limits(limits=1)


def _evaluate_library_entry(task: Tuple[int, float]) -> Tuple[int, np.ndarray]:
    index, value = task
    context = _PARALLEL_WORKER_CONTEXT
    phase = _model_phase_for_values(
        [value],
        context["frequencies_hz"],
        context["model"],
        context["specs"],
    )
    return int(index), phase


def _fit_one_multi_parameter_pixel(
    pixel: int,
    context: Dict[str, Any],
) -> Tuple[
    int,
    Optional[np.ndarray],
    Optional[np.ndarray],
    float,
    bool,
    bool,
    int,
    Optional[str],
]:
    valid = context["valid_by_pixel"][pixel]
    measured = context["phase_by_pixel"][pixel, valid]
    specs = context["specs"]
    frequencies_hz = context["frequencies_hz"]
    model = context["model"]
    max_nfev = int(context["max_nfev"])
    max_accepted_rmse_deg = context["max_accepted_rmse_deg"]

    def residual_function(encoded: np.ndarray) -> np.ndarray:
        values = decode_parameter_values(encoded, specs)
        modeled = _model_phase_for_values(values, frequencies_hz, model, specs)
        return phase_residual_deg(measured, modeled[valid])

    try:
        result = least_squares(
            residual_function,
            context["initial_encoded"],
            bounds=(context["lower_encoded"], context["upper_encoded"]),
            max_nfev=max_nfev,
            xtol=1e-5,
            ftol=1e-5,
            gtol=1e-5,
            loss="linear",
        )
        values = decode_parameter_values(result.x, specs)
        modeled = _model_phase_for_values(values, frequencies_hz, model, specs)
        current_rmse = float(
            np.sqrt(np.mean(phase_residual_deg(measured, modeled[valid]) ** 2))
        )
        accepted = np.all(np.isfinite(values)) and np.isfinite(current_rmse)
        if max_accepted_rmse_deg is not None:
            accepted = accepted and current_rmse <= float(max_accepted_rmse_deg)
        return (
            int(pixel),
            values,
            modeled,
            current_rmse,
            bool(result.success),
            bool(accepted),
            int(result.nfev),
            None,
        )
    except Exception as exc:  # pragma: no cover - depends on optimizer failure
        return int(pixel), None, None, np.nan, False, False, 0, str(exc)


def _fit_multi_parameter_pixel_worker(
    pixel: int,
) -> Tuple[
    int,
    Optional[np.ndarray],
    Optional[np.ndarray],
    float,
    bool,
    bool,
    int,
    Optional[str],
]:
    return _fit_one_multi_parameter_pixel(int(pixel), _PARALLEL_WORKER_CONTEXT)


def _create_process_pool(
    workers: int,
    context: Dict[str, Any],
    settings: FittingSettings,
) -> ProcessPoolExecutor:
    multiprocessing_context = mp.get_context(
        resolve_parallel_start_method(settings.parallel_start_method)
    )
    return ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing_context,
        initializer=_initialize_parallel_worker,
        initargs=(context, settings.limit_worker_threads),
    )


def fit_phase_at_actual_points(
    phase_cube: np.ndarray,
    support: np.ndarray,
    frequencies_hz: np.ndarray,
    model: FDTRModelParameters,
    specs: Sequence[ParameterSpec],
    settings: FittingSettings,
    candidate_pixel_mask: Optional[np.ndarray] = None,
    model_library_cache: Optional[MutableMapping[Any, ModelLibrary]] = None,
    progress: bool = True,
) -> Dict[str, Any]:
    """Fit selected thermal parameters independently at eligible pixels.

    Multi-parameter optimization is parallelized over spatial pixels. For a
    single fitted parameter, all pixels share one phase library; therefore the
    expensive forward-model evaluations used to build that library are
    parallelized instead, while the final library matching remains serial and
    inexpensive.
    """

    model.validate()
    settings.validate()
    phase_cube = np.asarray(phase_cube, dtype=float)
    support = np.asarray(support, dtype=bool)
    frequencies_hz = np.asarray(frequencies_hz, dtype=float).reshape(-1)
    ny, nx, nf = phase_cube.shape
    number_of_pixels = ny * nx
    number_of_parameters = len(specs)

    phase_by_pixel = np.stack(
        [phase_cube[:, :, i].reshape(-1, order="F") for i in range(nf)], axis=1
    )
    valid_by_pixel = np.stack(
        [support[:, :, i].reshape(-1, order="F") for i in range(nf)], axis=1
    ).astype(bool)
    valid_by_pixel &= np.isfinite(phase_by_pixel)
    valid_frequency_count = valid_by_pixel.sum(axis=1)
    eligible = valid_frequency_count >= int(settings.min_valid_frequencies)

    if candidate_pixel_mask is not None:
        allowed = np.asarray(candidate_pixel_mask, dtype=bool)
        if allowed.shape != (ny, nx):
            raise ValueError("candidate_pixel_mask must match the image shape")
        eligible &= allowed.reshape(-1, order="F")

    candidate_pixels = np.flatnonzero(eligible)
    if settings.max_fit_points is not None:
        candidate_pixels = candidate_pixels[: int(settings.max_fit_points)]
        warnings.warn(
            f"Only the first {candidate_pixels.size} eligible pixels will be fitted",
            RuntimeWarning,
        )

    attempted_flat = np.zeros(number_of_pixels, dtype=bool)
    attempted_flat[candidate_pixels] = True
    fitted_values = np.full((number_of_pixels, number_of_parameters), np.nan)
    fitted_phase = np.full((number_of_pixels, nf), np.nan)
    rmse = np.full(number_of_pixels, np.nan)
    fit_success = np.zeros(number_of_pixels, dtype=bool)
    optimizer_success = np.zeros(number_of_pixels, dtype=bool)
    nfev_map = np.zeros(number_of_pixels, dtype=np.int32)
    parallel_workers_used = 1
    parallel_strategy = "serial"
    parallel_start_method_used = "serial"

    if candidate_pixels.size == 0:
        return {
            "sparse_parameter_maps": fitted_values.reshape(
                ny, nx, number_of_parameters, order="F"
            ),
            "fitted_phase_sparse_deg": fitted_phase.reshape(ny, nx, nf, order="F"),
            "fit_rmse_sparse_map": rmse.reshape(ny, nx, order="F"),
            "fit_success_map": fit_success.reshape(ny, nx, order="F"),
            "optimizer_success_map": optimizer_success.reshape(ny, nx, order="F"),
            "fit_nfev_map": nfev_map.reshape(ny, nx, order="F"),
            "valid_frequency_count_map": valid_frequency_count.reshape(
                ny, nx, order="F"
            ),
            "attempted_map": attempted_flat.reshape(ny, nx, order="F"),
            "candidate_count": 0,
            "success_count": 0,
            "parallel_workers_used": 1,
            "parallel_strategy": "serial",
            "parallel_start_method": "serial",
        }

    if number_of_parameters == 1 and specs[0]["transform"] == "log":
        spec = specs[0]
        low, high = map(float, spec["bounds"])
        cache_key = (
            spec["name"],
            low,
            high,
            int(settings.library_points),
            tuple(frequencies_hz.tolist()),
            int(model.Mesh),
            float(model.IntegrationBound),
        )
        cached = None if model_library_cache is None else model_library_cache.get(cache_key)
        if cached is None:
            grid = np.geomspace(low, high, int(settings.library_points))
            library = np.empty((grid.size, nf), dtype=float)
            workers = resolve_worker_count(settings.n_jobs, grid.size)
            parallel_workers_used = workers
            if workers > 1:
                parallel_strategy = "parallel_model_library"
                parallel_start_method_used = resolve_parallel_start_method(
                    settings.parallel_start_method
                )
                worker_context = {
                    "frequencies_hz": frequencies_hz,
                    "model": model,
                    "specs": list(specs),
                }
                tasks = list(enumerate(grid.tolist()))
                try:
                    with _create_process_pool(workers, worker_context, settings) as executor:
                        iterator = executor.map(
                            _evaluate_library_entry,
                            tasks,
                            chunksize=int(settings.parallel_chunksize),
                        )
                        iterator = tqdm(
                            iterator,
                            total=grid.size,
                            desc=f"Building phase library ({workers} processes)",
                            disable=not progress,
                        )
                        for index, phase in iterator:
                            library[index, :] = phase
                except Exception as exc:
                    if not settings.parallel_fallback_to_serial:
                        raise
                    warnings.warn(
                        f"Parallel phase-library construction failed; falling back to serial: {exc}",
                        RuntimeWarning,
                    )
                    parallel_strategy = "serial_fallback_model_library"
                    parallel_workers_used = 1
                    iterator = tqdm(
                        enumerate(grid),
                        total=grid.size,
                        desc="Building phase library (serial fallback)",
                        disable=not progress,
                    )
                    for index, value in iterator:
                        library[index, :] = _model_phase_for_values(
                            [value], frequencies_hz, model, specs
                        )
            else:
                iterator = tqdm(
                    enumerate(grid),
                    total=grid.size,
                    desc="Building phase library (serial)",
                    disable=not progress,
                )
                for index, value in iterator:
                    library[index, :] = _model_phase_for_values(
                        [value], frequencies_hz, model, specs
                    )
            if model_library_cache is not None:
                model_library_cache[cache_key] = (grid, library)
        else:
            grid, library = cached
            parallel_strategy = "cached_model_library"
            parallel_workers_used = 0
            parallel_start_method_used = "cache"

        iterator = tqdm(
            candidate_pixels,
            desc="Matching newly sampled pixels",
            disable=not progress,
        )
        for pixel in iterator:
            valid = valid_by_pixel[pixel]
            measured = phase_by_pixel[pixel, valid]
            residuals = phase_residual_deg(measured[None, :], library[:, valid])
            errors = np.sqrt(np.mean(residuals**2, axis=1))
            if not np.any(np.isfinite(errors)):
                continue
            best = int(np.nanargmin(errors))
            current_rmse = float(errors[best])
            accepted = np.isfinite(current_rmse)
            if settings.max_accepted_rmse_deg is not None:
                accepted = accepted and current_rmse <= float(
                    settings.max_accepted_rmse_deg
                )
            fitted_values[pixel, 0] = grid[best]
            fitted_phase[pixel, :] = library[best, :]
            rmse[pixel] = current_rmse
            optimizer_success[pixel] = True
            fit_success[pixel] = bool(accepted)
            nfev_map[pixel] = grid.size
    else:
        initial_values = np.asarray([spec["initial"] for spec in specs], dtype=float)
        initial_encoded = encode_parameter_values(initial_values, specs)
        lower_encoded, upper_encoded = encoded_bounds(specs)
        initial_encoded = np.clip(initial_encoded, lower_encoded, upper_encoded)
        worker_context = {
            "phase_by_pixel": phase_by_pixel,
            "valid_by_pixel": valid_by_pixel,
            "frequencies_hz": frequencies_hz,
            "model": model,
            "specs": list(specs),
            "initial_encoded": initial_encoded,
            "lower_encoded": lower_encoded,
            "upper_encoded": upper_encoded,
            "max_nfev": int(settings.max_nfev),
            "max_accepted_rmse_deg": settings.max_accepted_rmse_deg,
        }
        workers = resolve_worker_count(settings.n_jobs, candidate_pixels.size)
        parallel_workers_used = workers
        def consume_multi_parameter_results(results: Iterable[Any]) -> None:
            for result in results:
                pixel, values, modeled, current_rmse, optimizer_ok, accepted, nfev, error = result
                if error is not None:
                    warnings.warn(
                        f"Phase fitting failed at column-major pixel index {pixel}: {error}",
                        RuntimeWarning,
                    )
                    continue
                fitted_values[pixel, :] = values
                fitted_phase[pixel, :] = modeled
                rmse[pixel] = current_rmse
                optimizer_success[pixel] = optimizer_ok
                fit_success[pixel] = accepted
                nfev_map[pixel] = nfev

        if workers > 1:
            parallel_strategy = "parallel_pixel_optimization"
            parallel_start_method_used = resolve_parallel_start_method(
                settings.parallel_start_method
            )
            try:
                with _create_process_pool(workers, worker_context, settings) as executor:
                    results = executor.map(
                        _fit_multi_parameter_pixel_worker,
                        candidate_pixels.tolist(),
                        chunksize=int(settings.parallel_chunksize),
                    )
                    results = tqdm(
                        results,
                        total=candidate_pixels.size,
                        desc=f"Fitting pixels ({workers} processes)",
                        disable=not progress,
                    )
                    consume_multi_parameter_results(results)
            except Exception as exc:
                if not settings.parallel_fallback_to_serial:
                    raise
                warnings.warn(
                    f"Parallel pixel fitting failed; falling back to serial: {exc}",
                    RuntimeWarning,
                )
                parallel_strategy = "serial_fallback_pixel_optimization"
                parallel_workers_used = 1
                results = (
                    _fit_one_multi_parameter_pixel(int(pixel), worker_context)
                    for pixel in tqdm(
                        candidate_pixels,
                        desc="Fitting pixels (serial fallback)",
                        disable=not progress,
                    )
                )
                consume_multi_parameter_results(results)
        else:
            results = (
                _fit_one_multi_parameter_pixel(int(pixel), worker_context)
                for pixel in tqdm(
                    candidate_pixels,
                    desc="Fitting pixels (serial)",
                    disable=not progress,
                )
            )
            consume_multi_parameter_results(results)

    return {
        "sparse_parameter_maps": fitted_values.reshape(
            ny, nx, number_of_parameters, order="F"
        ),
        "fitted_phase_sparse_deg": fitted_phase.reshape(ny, nx, nf, order="F"),
        "fit_rmse_sparse_map": rmse.reshape(ny, nx, order="F"),
        "fit_success_map": fit_success.reshape(ny, nx, order="F"),
        "optimizer_success_map": optimizer_success.reshape(ny, nx, order="F"),
        "fit_nfev_map": nfev_map.reshape(ny, nx, order="F"),
        "valid_frequency_count_map": valid_frequency_count.reshape(ny, nx, order="F"),
        "attempted_map": attempted_flat.reshape(ny, nx, order="F"),
        "candidate_count": int(candidate_pixels.size),
        "success_count": int(fit_success.sum()),
        "parallel_workers_used": int(parallel_workers_used),
        "parallel_strategy": parallel_strategy,
        "parallel_start_method": parallel_start_method_used,
    }


class PointwiseFittingSession:
    """Stateful incremental pointwise-fitting workflow.

    Successful property values are stored in ``thermal_property_maps``. All
    unsampled or unsuccessful positions are stored as zero. The corresponding
    Boolean ``sampling_masks`` must be used to distinguish a true zero from a
    missing value.
    """

    def __init__(
        self,
        model: FDTRModelParameters,
        settings: Optional[FittingSettings] = None,
    ) -> None:
        model.validate()
        self.model = model
        self.settings = settings or FittingSettings()
        self.settings.validate()
        self.specs = build_parameter_specs(
            model.Paras,
            model.Fit_flags,
            model.iso_flags,
            model.bounds_override,
        )
        self.image_shape: Optional[Tuple[int, int]] = None
        self.signal_shape: Optional[Tuple[int, int, int]] = None
        self.frequencies_hz = np.array([], dtype=float)
        self.x_image: Optional[np.ndarray] = None
        self.y_image: Optional[np.ndarray] = None
        self.thermal_property_maps: Optional[np.ndarray] = None
        self.sampling_masks: Optional[np.ndarray] = None
        self.fit_attempted_mask: Optional[np.ndarray] = None
        self.fit_success_mask: Optional[np.ndarray] = None
        self.fit_rmse_deg: Optional[np.ndarray] = None
        self.fit_nfev_map: Optional[np.ndarray] = None
        self.valid_frequency_count_map: Optional[np.ndarray] = None
        self.history: List[Dict[str, Any]] = []
        self.source_files: List[str] = []
        self.model_library_cache: Dict[Any, ModelLibrary] = {}
        self.last_fit_result: Optional[Dict[str, Any]] = None
        self.last_signal_data: Optional[Dict[str, Any]] = None

    @property
    def parameter_names(self) -> List[str]:
        return parameter_names(self.specs)

    @property
    def cumulative_success_count(self) -> int:
        return 0 if self.fit_success_mask is None else int(self.fit_success_mask.sum())

    def _initialize_grid(self, data: Dict[str, Any]) -> None:
        self.image_shape = tuple(data["image_shape"])
        self.signal_shape = tuple(data["shape"])
        self.frequencies_hz = np.asarray(data["frequencies_hz"], dtype=float).copy()
        self.x_image = np.asarray(data["x_image"], dtype=float).copy()
        self.y_image = np.asarray(data["y_image"], dtype=float).copy()
        ny, nx = self.image_shape
        nparams = len(self.specs)
        self.thermal_property_maps = np.zeros((ny, nx, nparams), dtype=float)
        self.sampling_masks = np.zeros((ny, nx, nparams), dtype=bool)
        self.fit_attempted_mask = np.zeros((ny, nx), dtype=bool)
        self.fit_success_mask = np.zeros((ny, nx), dtype=bool)
        self.fit_rmse_deg = np.full((ny, nx), np.nan, dtype=float)
        self.fit_nfev_map = np.zeros((ny, nx), dtype=np.int32)
        self.valid_frequency_count_map = np.zeros((ny, nx), dtype=np.int16)

    def _validate_grid(self, data: Dict[str, Any]) -> None:
        if self.image_shape is None:
            self._initialize_grid(data)
            return
        if tuple(data["image_shape"]) != tuple(self.image_shape):
            raise ValueError("Incoming image shape does not match the session")
        if tuple(data["shape"]) != tuple(self.signal_shape):
            raise ValueError("Incoming signal cube shape does not match the session")
        if not np.allclose(
            data["frequencies_hz"], self.frequencies_hz, rtol=1e-10, atol=1e-8
        ):
            raise ValueError("Incoming frequency values or ordering do not match")
        if data.get("coordinates_provided", False):
            if not np.allclose(data["x_image"], self.x_image, equal_nan=True):
                raise ValueError("Incoming x-coordinate grid does not match")
            if not np.allclose(data["y_image"], self.y_image, equal_nan=True):
                raise ValueError("Incoming y-coordinate grid does not match")

    def add_mat_file(
        self,
        path: str | Path,
        retry_failed_points: Optional[bool] = None,
        progress: bool = True,
    ) -> Dict[str, Any]:
        """Fit only previously unprocessed pixels from one FDTR MAT file."""

        data = load_fdtr_signal_mat(path)
        self._validate_grid(data)
        assert self.fit_attempted_mask is not None
        assert self.fit_success_mask is not None
        assert self.thermal_property_maps is not None
        assert self.sampling_masks is not None
        assert self.fit_rmse_deg is not None
        assert self.fit_nfev_map is not None
        assert self.valid_frequency_count_map is not None

        valid_count = np.asarray(data["support_mask"], dtype=bool).sum(axis=2)
        candidate = valid_count >= int(self.settings.min_valid_frequencies)
        retry_failed = (
            self.settings.retry_failed_points
            if retry_failed_points is None
            else bool(retry_failed_points)
        )
        skip_mask = (
            self.fit_success_mask.copy()
            if retry_failed
            else self.fit_attempted_mask.copy()
        )
        new_mask = candidate & ~skip_mask

        result = fit_phase_at_actual_points(
            data["Phi_sparse_deg"],
            data["support_mask"],
            data["frequencies_hz"],
            self.model,
            self.specs,
            self.settings,
            candidate_pixel_mask=new_mask,
            model_library_cache=self.model_library_cache,
            progress=progress,
        )
        attempted = result["attempted_map"]
        success = result["fit_success_map"]
        self.fit_attempted_mask |= attempted
        self.fit_success_mask |= success
        self.fit_rmse_deg[attempted] = result["fit_rmse_sparse_map"][attempted]
        self.fit_nfev_map[attempted] = result["fit_nfev_map"][attempted]
        self.valid_frequency_count_map = np.maximum(
            self.valid_frequency_count_map,
            result["valid_frequency_count_map"].astype(np.int16),
        )

        for parameter_index in range(len(self.specs)):
            values = result["sparse_parameter_maps"][:, :, parameter_index]
            self.thermal_property_maps[:, :, parameter_index][success] = values[success]
            self.sampling_masks[:, :, parameter_index][success] = True

        summary = {
            "source_file": str(Path(path).expanduser().resolve()),
            "candidate_count": int(candidate.sum()),
            "skipped_count": int((candidate & skip_mask).sum()),
            "attempted_count": int(attempted.sum()),
            "new_success_count": int(success.sum()),
            "cumulative_success_count": self.cumulative_success_count,
            "retry_failed_points": retry_failed,
            "parallel_workers_used": int(result.get("parallel_workers_used", 1)),
            "parallel_strategy": result.get("parallel_strategy", "serial"),
            "parallel_start_method": result.get(
                "parallel_start_method", "serial"
            ),
        }
        self.history.append(summary)
        self.source_files.append(summary["source_file"])
        self.last_fit_result = result
        self.last_signal_data = data
        return summary

    def save_results(
        self,
        output_directory: str | Path,
        colorbar_ranges: Optional[
            Dict[str, Tuple[Optional[float], Optional[float]]]
        ] = None,
    ) -> Dict[str, Path]:
        """Save Stage-1 results and plots.

        ``colorbar_ranges`` affects only ``sparse_thermal_property_maps.png``
        and does not change fitted values or saved numerical data.
        """

        if self.image_shape is None or self.thermal_property_maps is None:
            raise RuntimeError("No fitting result is available")
        output_directory = Path(output_directory).expanduser().resolve()
        output_directory.mkdir(parents=True, exist_ok=True)

        lower_bounds = np.asarray([spec["bounds"][0] for spec in self.specs], dtype=float)
        upper_bounds = np.asarray([spec["bounds"][1] for spec in self.specs], dtype=float)
        names = np.asarray(self.parameter_names, dtype=object)
        mat_path = output_directory / "pointwise_fitting_results.mat"
        savemat(
            str(mat_path),
            {
                "thermal_property_maps": self.thermal_property_maps,
                "sampling_masks": self.sampling_masks.astype(np.uint8),
                "fit_attempted_mask": self.fit_attempted_mask.astype(np.uint8),
                "fit_success_mask": self.fit_success_mask.astype(np.uint8),
                "fit_rmse_deg": self.fit_rmse_deg,
                "fit_nfev_map": self.fit_nfev_map,
                "valid_frequency_count_map": self.valid_frequency_count_map,
                "parameter_names": names,
                "parameter_lower_bounds": lower_bounds,
                "parameter_upper_bounds": upper_bounds,
                "x_image": self.x_image,
                "y_image": self.y_image,
                "frequencies_hz": self.frequencies_hz,
                "Paras": self.model.Paras,
                "Fit_flags": self.model.Fit_flags,
                "iso_flags": self.model.iso_flags,
                "R0": self.model.R0,
                "R1": self.model.R1,
                "vec_offset": self.model.vec_offset,
                "TransducerLayer_No": self.model.TransducerLayer_No,
                "Mesh": self.model.Mesh,
                "IntegrationBound": self.model.IntegrationBound,
            },
            do_compression=True,
        )

        for index, name in enumerate(self.parameter_names):
            np.savetxt(
                output_directory / f"{name}_sparse_zero_filled.csv",
                self.thermal_property_maps[:, :, index],
                delimiter=",",
            )
            np.savetxt(
                output_directory / f"{name}_sampling_mask.csv",
                self.sampling_masks[:, :, index].astype(int),
                delimiter=",",
                fmt="%d",
            )
        np.savetxt(
            output_directory / "fit_success_mask.csv",
            self.fit_success_mask.astype(int),
            delimiter=",",
            fmt="%d",
        )
        np.savetxt(
            output_directory / "fit_rmse_deg.csv",
            self.fit_rmse_deg,
            delimiter=",",
        )

        state_path = output_directory / "pointwise_fitting_state.npz"
        np.savez_compressed(
            state_path,
            thermal_property_maps=self.thermal_property_maps,
            sampling_masks=self.sampling_masks,
            fit_attempted_mask=self.fit_attempted_mask,
            fit_success_mask=self.fit_success_mask,
            fit_rmse_deg=self.fit_rmse_deg,
            fit_nfev_map=self.fit_nfev_map,
            valid_frequency_count_map=self.valid_frequency_count_map,
            x_image=self.x_image,
            y_image=self.y_image,
            frequencies_hz=self.frequencies_hz,
            Paras=self.model.Paras,
            Fit_flags=self.model.Fit_flags,
            iso_flags=self.model.iso_flags,
            R0=self.model.R0,
            R1=self.model.R1,
            vec_offset=self.model.vec_offset,
        )
        metadata_path = output_directory / "pointwise_fitting_state.json"
        metadata = {
            "parameter_specs": self.specs,
            "fitting_settings": asdict(self.settings),
            "model_scalars": {
                "TransducerLayer_No": self.model.TransducerLayer_No,
                "Mesh": self.model.Mesh,
                "IntegrationBound": self.model.IntegrationBound,
                "bounds_override": self.model.bounds_override,
            },
            "image_shape": list(self.image_shape),
            "signal_shape": list(self.signal_shape),
            "history": self.history,
            "source_files": self.source_files,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        property_figure = plot_fitted_property_maps(
            self, colorbar_ranges=colorbar_ranges
        )
        property_figure_path = output_directory / "sparse_thermal_property_maps.png"
        property_figure.savefig(property_figure_path, dpi=200)
        plt.close(property_figure)

        diagnostic_figure = plot_fit_diagnostics(self)
        diagnostic_figure_path = output_directory / "pointwise_fit_diagnostics.png"
        diagnostic_figure.savefig(diagnostic_figure_path, dpi=200)
        plt.close(diagnostic_figure)

        return {
            "mat": mat_path,
            "state": state_path,
            "metadata": metadata_path,
            "property_figure": property_figure_path,
            "diagnostic_figure": diagnostic_figure_path,
        }

    @classmethod
    def load_state(cls, state_npz: str | Path) -> "PointwiseFittingSession":
        """Restore a saved fitting session and continue adding measurement files."""

        state_npz = Path(state_npz).expanduser().resolve()
        metadata_path = state_npz.with_suffix(".json")
        if not state_npz.exists() or not metadata_path.exists():
            raise FileNotFoundError("Both state NPZ and JSON files are required")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        data = np.load(state_npz, allow_pickle=False)
        scalars = metadata["model_scalars"]
        model = FDTRModelParameters(
            Paras=data["Paras"],
            Fit_flags=data["Fit_flags"],
            iso_flags=data["iso_flags"],
            R0=data["R0"],
            R1=data["R1"],
            vec_offset=data["vec_offset"],
            TransducerLayer_No=int(scalars["TransducerLayer_No"]),
            Mesh=int(scalars["Mesh"]),
            IntegrationBound=float(scalars["IntegrationBound"]),
            bounds_override={
                key: tuple(value) for key, value in scalars.get("bounds_override", {}).items()
            },
        )
        session = cls(model, FittingSettings(**metadata["fitting_settings"]))
        session.image_shape = tuple(metadata["image_shape"])
        session.signal_shape = tuple(metadata["signal_shape"])
        session.frequencies_hz = data["frequencies_hz"].copy()
        session.x_image = data["x_image"].copy()
        session.y_image = data["y_image"].copy()
        session.thermal_property_maps = data["thermal_property_maps"].copy()
        session.sampling_masks = data["sampling_masks"].astype(bool)
        session.fit_attempted_mask = data["fit_attempted_mask"].astype(bool)
        session.fit_success_mask = data["fit_success_mask"].astype(bool)
        session.fit_rmse_deg = data["fit_rmse_deg"].copy()
        session.fit_nfev_map = data["fit_nfev_map"].copy()
        session.valid_frequency_count_map = data["valid_frequency_count_map"].copy()
        session.history = list(metadata.get("history", []))
        session.source_files = list(metadata.get("source_files", []))
        return session





def plot_fitted_property_maps(
    session: PointwiseFittingSession,
    figsize_per_map: Tuple[float, float] = (5.5, 4.8),
    colorbar_ranges: Optional[
        Dict[str, Tuple[Optional[float], Optional[float]]]
    ] = None,
) -> plt.Figure:
    """Plot sparse Stage-1 fitted-property maps with optional colorbar ranges.

    This restores the original Stage-1 Matplotlib/``viridis`` appearance.
    The optional limits use the native fitted-property units. For example::

        {
            "G_after_layer_2": (20.0e6, 40.0e6),
            "k_iso_layer_3": (250.0, 350.0),
        }

    Use ``(None, None)`` or omit a parameter to use automatic limits.
    """

    if session.thermal_property_maps is None or session.sampling_masks is None:
        raise RuntimeError("No fitting result is available")

    colorbar_ranges = {} if colorbar_ranges is None else dict(colorbar_ranges)
    nparams = len(session.parameter_names)
    fig, axes = plt.subplots(
        1,
        nparams,
        figsize=(figsize_per_map[0] * nparams, figsize_per_map[1]),
        squeeze=False,
        constrained_layout=True,
    )

    for index, name in enumerate(session.parameter_names):
        masked = np.ma.masked_where(
            ~session.sampling_masks[:, :, index],
            session.thermal_property_maps[:, :, index],
        )

        vmin, vmax = colorbar_ranges.get(name, (None, None))
        if vmin is not None:
            vmin = float(vmin)
        if vmax is not None:
            vmax = float(vmax)
        if vmin is not None and vmax is not None and vmin >= vmax:
            raise ValueError(
                f"Invalid colorbar range for {name}: vmin={vmin}, vmax={vmax}"
            )

        shown = axes[0, index].imshow(
            masked,
            origin="lower",
            aspect="equal",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
        )
        axes[0, index].set_title(f"Pointwise fit: {name}")
        axes[0, index].set_xlabel("x pixel")
        axes[0, index].set_ylabel("y pixel")
        fig.colorbar(shown, ax=axes[0, index])

    return fig


def plot_fit_diagnostics(session: PointwiseFittingSession) -> plt.Figure:
    """Plot fit RMSE and the cumulative successful-sample mask."""

    if session.fit_rmse_deg is None or session.fit_success_mask is None:
        raise RuntimeError("No fitting result is available")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), constrained_layout=True)
    shown0 = axes[0].imshow(
        np.ma.masked_invalid(session.fit_rmse_deg), origin="lower", aspect="equal"
    )
    axes[0].set_title("Pointwise phase-fit RMSE")
    axes[0].set_xlabel("x pixel")
    axes[0].set_ylabel("y pixel")
    fig.colorbar(shown0, ax=axes[0], label="degree")
    shown1 = axes[1].imshow(
        session.fit_success_mask.astype(float), origin="lower", aspect="equal"
    )
    axes[1].set_title("Cumulative successful samples")
    axes[1].set_xlabel("x pixel")
    axes[1].set_ylabel("y pixel")
    fig.colorbar(shown1, ax=axes[1], label="1 = fitted")
    return fig
