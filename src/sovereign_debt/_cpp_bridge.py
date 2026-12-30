"""ctypes bridge to the compiled C++17 sovereign_core shared library."""

from __future__ import annotations

import ctypes
from pathlib import Path
import platform
import numpy as np


_HERE = Path(__file__).resolve().parent


def _candidate_paths() -> list[Path]:
    system = platform.system().lower()
    if system == "windows":
        names = ["sovereign_core.dll"]
    elif system == "darwin":
        names = ["libsovereign_core.dylib", "sovereign_core.dylib"]
    else:
        names = ["libsovereign_core.so", "sovereign_core.so"]
    return [_HERE / n for n in names]


_LIB: ctypes.CDLL | None = None
LIB_PATH: Path | None = None

for _cand in _candidate_paths():
    if _cand.exists():
        try:
            _loaded = ctypes.CDLL(str(_cand))
            _loaded.sovereign_core_version.restype = ctypes.c_int32
            _loaded.sovereign_core_version.argtypes = []
            if _loaded.sovereign_core_version() == 10001:
                _LIB = _loaded
                LIB_PATH = _cand
                break
        except OSError:
            continue

CPP_AVAILABLE: bool = _LIB is not None

if _LIB is not None:
    _dp = ctypes.POINTER(ctypes.c_double)
    _LIB.solve_sovereign_equilibrium.restype = ctypes.c_int32
    _LIB.solve_sovereign_equilibrium.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        _dp, _dp, _dp, _dp, _dp, _dp, _dp,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double,
        _dp, _dp, _dp, _dp, _dp, _dp, _dp, _dp, _dp,
    ]
    _LIB.simulate_sovereign_panel.restype = ctypes.c_int32
    _LIB.simulate_sovereign_panel.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        _dp, _dp, _dp, _dp, _dp, _dp, _dp, _dp,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint64,
        _dp,
    ]


def _as_c_f64(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _ptr(arr: np.ndarray | None):
    if arr is None:
        return ctypes.POINTER(ctypes.c_double)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def cpp_solve_equilibrium(
    b_grid: np.ndarray,
    y_grid: np.ndarray,
    y_def: np.ndarray,
    debt_mult: np.ndarray,
    d_cap: np.ndarray,
    trans: np.ndarray,
    q_init: np.ndarray | None,
    beta: float,
    gamma: float,
    r: float,
    lambda_mat: float,
    coupon_z: float,
    theta_reentry: float,
    recovery_psi: float,
    rho_b: float,
    rho_d: float,
    c_min: float,
    damp_v: float,
    damp_q: float,
    max_iter: int,
    howard_steps: int,
    tol_v: float,
    tol_q: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if _LIB is None:
        raise RuntimeError("Native C++17 sovereign_core library is not loaded.")

    nb = int(b_grid.shape[0])
    ny = int(y_grid.shape[0])
    shape2 = (nb, ny)

    b_c = _as_c_f64(b_grid)
    y_c = _as_c_f64(y_grid)
    yd_c = _as_c_f64(y_def)
    dm_c = _as_c_f64(debt_mult)
    dc_c = _as_c_f64(d_cap)
    tr_c = _as_c_f64(trans)
    qi_c = _as_c_f64(q_init) if q_init is not None else None

    V = np.zeros(shape2, dtype=np.float64)
    VR = np.zeros(shape2, dtype=np.float64)
    VD = np.zeros(shape2, dtype=np.float64)
    q = np.zeros(shape2, dtype=np.float64)
    qd = np.zeros(shape2, dtype=np.float64)
    dprob = np.zeros(shape2, dtype=np.float64)
    qbar = np.zeros(shape2, dtype=np.float64)
    pchoice = np.zeros((nb, ny, nb), dtype=np.float64)
    metrics = np.zeros(4, dtype=np.float64)

    rc = _LIB.solve_sovereign_equilibrium(
        nb, ny,
        _ptr(b_c), _ptr(y_c), _ptr(yd_c), _ptr(dm_c), _ptr(dc_c), _ptr(tr_c), _ptr(qi_c),
        float(beta), float(gamma), float(r),
        float(lambda_mat), float(coupon_z), float(theta_reentry), float(recovery_psi),
        float(rho_b), float(rho_d), float(c_min),
        float(damp_v), float(damp_q),
        int(max_iter), int(howard_steps),
        float(tol_v), float(tol_q),
        _ptr(V), _ptr(VR), _ptr(VD), _ptr(q), _ptr(qd), _ptr(dprob), _ptr(qbar),
        _ptr(pchoice), _ptr(metrics),
    )
    if rc != 0:
        raise RuntimeError(f"C++17 solve_sovereign_equilibrium failed with rc={rc}")
    return V, VR, VD, q, qd, dprob, qbar, pchoice, metrics


def cpp_simulate_panel(
    b_grid: np.ndarray,
    y_grid: np.ndarray,
    y_def: np.ndarray,
    debt_mult: np.ndarray,
    trans: np.ndarray,
    q: np.ndarray,
    dprob: np.ndarray,
    pchoice: np.ndarray,
    r: float,
    lambda_mat: float,
    coupon_z: float,
    theta_reentry: float,
    recovery_psi: float,
    n_paths: int,
    n_burnin: int,
    n_periods: int,
    seed: int,
) -> np.ndarray:
    if _LIB is None:
        raise RuntimeError("Native C++17 sovereign_core library is not loaded.")

    nb = int(b_grid.shape[0])
    ny = int(y_grid.shape[0])
    out = np.zeros((n_paths, 10), dtype=np.float64)

    rc = _LIB.simulate_sovereign_panel(
        nb, ny,
        _ptr(_as_c_f64(b_grid)),
        _ptr(_as_c_f64(y_grid)),
        _ptr(_as_c_f64(y_def)),
        _ptr(_as_c_f64(debt_mult)),
        _ptr(_as_c_f64(trans)),
        _ptr(_as_c_f64(q)),
        _ptr(_as_c_f64(dprob)),
        _ptr(_as_c_f64(pchoice)),
        float(r), float(lambda_mat), float(coupon_z),
        float(theta_reentry), float(recovery_psi),
        int(n_paths), int(n_burnin), int(n_periods),
        int(seed),
        _ptr(out),
    )
    if rc != 0:
        raise RuntimeError(f"C++17 simulate_sovereign_panel failed with rc={rc}")
    return out
