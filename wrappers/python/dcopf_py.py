"""Zero-extra-crate Python wrapper for the pure-Rust ``dcopf-rs`` CLI binary.

Provides ergonomic Python and NumPy access to the compiled ``dcopf`` binary
(built from ``crates/dcopf-cli``) with automatic CSV/JSON marshaling and
``numpy.ndarray`` return types for PTDF/LODF matrices, nodal dispatch/LMP
vectors, and OLS/HC1/HAC/CR1 econometric inference.

Only the Python standard library and ``numpy`` are required. ``pandas.DataFrame``
objects are accepted automatically via duck typing when installed.

Quick Example & Doctests
------------------------
>>> import numpy as np
>>> import dcopf_py as dcopf
>>> ptdf_res = dcopf.ptdf("ieee14", lodf=True)
>>> ptdf_res["ptdf_matrix"].shape
(20, 14)
>>> ptdf_res["lodf_matrix"].shape
(20, 20)
>>> bool(ptdf_res["is_islanding"].dtype == np.bool_)
True
>>> int(ptdf_res["islanding_branches"])
1
>>> sol = dcopf.solve("ieee14", n1=True)
>>> round(float(sol["total_cost"]), 2)
6532.0
>>> round(float(sol["load_weighted_lmp"]), 2)
38.0
>>> nodal = dcopf.solve_nodal([1, 2, 3], [0.0, 25.0, 95.0], grid="ieee14")
>>> nodal["solution"]["nodal_lmps"].shape
(14,)
>>> nodal["solution"]["dispatch_mw"].shape
(5,)
>>> hourly = {
...     "hour": [0, 1, 2, 3],
...     "load_scale": [0.85, 0.95, 1.10, 1.00],
...     "solar_cf": [0.0, 0.4, 0.8, 0.2],
...     "wind_cf": [0.5, 0.6, 0.4, 0.7],
... }
>>> ann = dcopf.estimate(hourly, grid="ieee14", threads=2)
>>> ann["mode"]
'hourly_profile_dispatch'
>>> int(ann["hours"])
4
>>> ann["price_load_ols"]["coefficients"].shape
(2,)
>>> y = np.array([5.1, 7.2, 8.9, 11.1, 13.0, 15.2])
>>> X = np.array([[1.0, 0.5], [2.0, 1.0], [3.0, 0.5], [4.0, 1.5], [5.0, 1.0], [6.0, 2.0]])
>>> ols_res = dcopf.ols(y, X, feature_names=["x1", "x2"])
>>> ols_res["ols"]["coefficients"].shape
(3,)
>>> round(float(ols_res["ols"]["r_squared"]), 4)
0.9998
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "DcopfEngine",
    "DcopfError",
    "annual",
    "bench",
    "estimate",
    "find_dcopf_binary",
    "ols",
    "parity",
    "ptdf",
    "solve",
    "solve_nodal",
    "version",
]

_BINARY_NAMES: tuple[str, ...] = (
    ("dcopf.exe", "dcopf-cli.exe", "dcopf", "dcopf-cli")
    if os.name == "nt"
    else ("dcopf", "dcopf-cli")
)

_BOOL_ARRAY_KEYS: frozenset[str] = frozenset({"is_islanding"})
_NODAL_BUS_ALIASES: frozenset[str] = frozenset({"bus", "bus_id"})
_NODAL_PD_ALIASES: frozenset[str] = frozenset({"pd", "pd_mw", "demand_mw", "load_mw"})


class DcopfError(RuntimeError):
    """Raised when the ``dcopf`` CLI binary cannot be found or returns an error."""


def find_dcopf_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled Rust ``dcopf`` binary (from ``crates/dcopf-cli``).

    Resolution order:
      1. Explicit ``binary`` path argument.
      2. ``DCOPF_BIN`` environment variable.
      3. ``CARGO_TARGET_DIR/{release,debug}/{dcopf,dcopf-cli}`` if set.
      4. Repository-relative ``target/{release,debug}/{dcopf,dcopf-cli}``.
      5. ``dcopf`` or ``dcopf-cli`` on ``PATH``.
    """
    candidates: list[Path] = []

    if binary is not None:
        explicit = Path(binary).expanduser()
        if explicit.is_file():
            return explicit.resolve()
        raise FileNotFoundError(
            f"Explicit dcopf binary not found: {explicit}. "
            "Build it with `cargo build --release`."
        )

    env_bin = os.environ.get("DCOPF_BIN")
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(
            f"DCOPF_BIN points to a missing file: {p}. "
            "Check DCOPF_BIN or run `cargo build --release`."
        )

    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        target_root = Path(cargo_target).expanduser()
        for profile in ("release", "debug"):
            for name in _BINARY_NAMES:
                candidates.append(target_root / profile / name)

    repo_root = Path(__file__).resolve().parents[2]
    for base in (repo_root, Path.cwd()):
        for profile in ("release", "debug"):
            for name in _BINARY_NAMES:
                candidates.append(base / "target" / profile / name)

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    for name in _BINARY_NAMES:
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    raise FileNotFoundError(
        "Could not locate compiled `dcopf` binary. "
        "Run `cargo build --release` from the repository root, or set `DCOPF_BIN`."
    )


def _convert_json_arrays(obj: Any, key: str | None = None) -> Any:
    """Recursively convert numeric/boolean JSON lists into NumPy arrays."""
    if isinstance(obj, dict):
        return {k: _convert_json_arrays(v, key=k) for k, v in obj.items()}
    if isinstance(obj, list):
        if not obj:
            return np.empty(0, dtype=np.float64)
        if key in _BOOL_ARRAY_KEYS and all(isinstance(x, bool) for x in obj):
            return np.asarray(obj, dtype=np.bool_)
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
            return np.asarray(obj, dtype=np.float64)
        if all(
            isinstance(row, list)
            and row
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in row)
            for row in obj
        ):
            row_len = len(obj[0])
            if all(len(row) == row_len for row in obj):
                return np.asarray(obj, dtype=np.float64)
        return [_convert_json_arrays(v) for v in obj]
    return obj


def _normalize_nodal_headers(headers: list[str]) -> list[str]:
    """Normalize 2-column nodal demand headers to ``bus,pd``.

    ``dcopf estimate`` detects wide hourly profiles whenever headers start with
    ``bus_`` or ``pd_``. Renaming a 2-column nodal override table (e.g.
    ``bus_id,pd_mw``) to ``bus,pd`` guarantees routing to single-period
    ``nodal_demand_dcopf``.
    """
    if len(headers) != 2:
        return headers
    low = [h.strip().lower() for h in headers]
    if low[0] in _NODAL_BUS_ALIASES and low[1] in _NODAL_PD_ALIASES:
        return ["bus", "pd"]
    if low[1] in _NODAL_BUS_ALIASES and low[0] in _NODAL_PD_ALIASES:
        return ["pd", "bus"]
    return headers


def _write_rows_csv(path: Path, headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    norm_headers = _normalize_nodal_headers([str(h) for h in headers])
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(norm_headers)
        for row in rows:
            writer.writerow(row)


@contextmanager
def _marshal_input_csv(
    data: str | os.PathLike[str] | Mapping[str, Any] | Sequence[Any] | np.ndarray | None,
    columns: Sequence[str] | None = None,
) -> Iterator[Path | None]:
    """Yield a CSV path on disk for any supported Python input object."""
    if data is None:
        yield None
        return

    if isinstance(data, (str, os.PathLike)):
        csv_path = Path(data).expanduser()
        if not csv_path.is_file():
            raise FileNotFoundError(f"Input CSV file not found: {csv_path}")
        yield csv_path
        return

    with tempfile.TemporaryDirectory(prefix="dcopf_py_") as tmp_dir:
        tmp_csv = Path(tmp_dir) / "input.csv"

        # Duck-typed pandas DataFrame (zero hard dependency on pandas).
        if hasattr(data, "to_csv") and hasattr(data, "columns"):
            raw_cols = [str(c) for c in data.columns]
            norm_cols = _normalize_nodal_headers(raw_cols)
            if norm_cols != raw_cols:
                df_copy = data.copy()
                df_copy.columns = norm_cols
                df_copy.to_csv(tmp_csv, index=False)
            else:
                data.to_csv(tmp_csv, index=False)
            yield tmp_csv
            return

        # Columnar mapping: {"col_a": [...], "col_b": [...]}.
        if isinstance(data, Mapping):
            if not data:
                raise ValueError("Input mapping must contain at least one column.")
            headers = [str(k) for k in data]
            col_lists = [np.asarray(v).ravel().tolist() for v in data.values()]
            nrows = len(col_lists[0])
            if any(len(col) != nrows for col in col_lists):
                raise ValueError("All columns in input mapping must have equal length.")
            rows = [
                [col_lists[c][r] for c in range(len(headers))] for r in range(nrows)
            ]
            _write_rows_csv(tmp_csv, headers, rows)
            yield tmp_csv
            return

        # Sequence of row dicts: [{"hour": 0, "load_scale": 0.9}, ...].
        if (
            isinstance(data, Sequence)
            and not isinstance(data, (bytes, bytearray, str))
            and len(data) > 0
            and isinstance(data[0], Mapping)
        ):
            first_keys = list(data[0])
            headers = [str(k) for k in first_keys]
            rows = [[row.get(k, "") for k in first_keys] for row in data]
            _write_rows_csv(tmp_csv, headers, rows)
            yield tmp_csv
            return

        # 2D NumPy array or nested numeric sequence.
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(
                f"Array input must be 2-dimensional (got shape {arr.shape})."
            )
        if columns is not None:
            headers = [str(c) for c in columns]
            if len(headers) != arr.shape[1]:
                raise ValueError(
                    f"Length of columns ({len(headers)}) does not match array width ({arr.shape[1]})."
                )
        else:
            headers = ["y"] + [f"x{i}" for i in range(1, arr.shape[1])]
        _write_rows_csv(tmp_csv, headers, arr.tolist())
        yield tmp_csv


class DcopfEngine:
    """Thin, reusable Python handle to a compiled ``dcopf`` Rust CLI binary."""

    def __init__(self, binary: str | os.PathLike[str] | None = None) -> None:
        self.binary: Path = find_dcopf_binary(binary)

    def _run_json(
        self,
        args: list[str],
        *,
        use_output_file: bool = False,
    ) -> dict[str, Any]:
        """Execute ``dcopf`` and return parsed JSON with NumPy arrays."""
        if use_output_file:
            with tempfile.TemporaryDirectory(prefix="dcopf_py_out_") as tmp_dir:
                out_json = Path(tmp_dir) / "output.json"
                cmd = [str(self.binary), *args, "--output", str(out_json)]
                proc = subprocess.run(
                    cmd,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    err = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
                    raise DcopfError(f"dcopf failed ({' '.join(args)}): {err}")
                payload = json.loads(out_json.read_text(encoding="utf-8"))
        else:
            cmd = [str(self.binary), *args]
            proc = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                err = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
                raise DcopfError(f"dcopf failed ({' '.join(args)}): {err}")
            payload = json.loads(proc.stdout)

        return _convert_json_arrays(payload)

    def version(self) -> str:
        """Return the ``dcopf`` CLI version string."""
        proc = subprocess.run(
            [str(self.binary), "version"],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise DcopfError(proc.stderr.strip() or f"exit code {proc.returncode}")
        return proc.stdout.strip()

    def ptdf(
        self,
        grid: str = "ieee14",
        *,
        lodf: bool = True,
        matrices: bool = True,
    ) -> dict[str, Any]:
        """Compute exact sparse PTDF (and optional N-1 LODF) as NumPy arrays.

        Returns a dict containing ``ptdf_matrix`` (shape ``(L, N)``), and when
        ``lodf=True``, ``lodf_matrix`` (shape ``(L, L)``) and boolean
        ``is_islanding`` (shape ``(L,)``).
        """
        args = ["ptdf", "--grid", grid, "--json"]
        if lodf:
            args.append("--lodf")
        if matrices:
            args.append("--matrices")
        return self._run_json(args, use_output_file=False)

    def solve(
        self,
        grid: str = "ieee14",
        *,
        n1: bool = False,
        method: str = "auto",
        formulation: str = "ptdf",
    ) -> dict[str, Any]:
        """Solve single-period DC-OPF or N-1 Security-Constrained DC-OPF."""
        args = [
            "solve",
            "--grid",
            grid,
            "--method",
            method,
            "--formulation",
            formulation,
            "--json",
        ]
        if n1:
            args.append("--n1")
        return self._run_json(args, use_output_file=False)

    def solve_nodal(
        self,
        bus_ids: Sequence[int] | np.ndarray,
        pd_mw: Sequence[float] | np.ndarray,
        *,
        grid: str = "ieee14",
        n1: bool = False,
    ) -> dict[str, Any]:
        """Solve DC-OPF / N-1 SC-DCOPF with custom nodal demand overrides.

        Returns full NumPy vectors under ``result["solution"]``:
        ``dispatch_mw``, ``branch_flows_mw``, ``nodal_lmps``, and
        ``nodal_congestion``.
        """
        data = {
            "bus": np.asarray(bus_ids, dtype=np.int64).ravel(),
            "pd": np.asarray(pd_mw, dtype=np.float64).ravel(),
        }
        return self.estimate(data, grid=grid, n1=n1)

    def annual(
        self,
        grid: str = "ieee14",
        *,
        hours: int = 8_760,
        threads: int | None = None,
        n1: bool = False,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run parallel multi-hour annual grid dispatch on a standard network."""
        args = ["annual", "--grid", grid, "--hours", str(int(hours)), "--json"]
        if threads is not None:
            args.extend(["--threads", str(int(threads))])
        if n1:
            args.append("--n1")
        if seed is not None:
            args.extend(["--seed", str(int(seed))])
        return self._run_json(args, use_output_file=False)

    def estimate(
        self,
        data: str | os.PathLike[str] | Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
        *,
        grid: str | None = None,
        eia923: str | os.PathLike[str] | None = None,
        hours: int | None = None,
        threads: int | None = None,
        n1: bool = False,
        seed: int | None = None,
        columns: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Run ``dcopf estimate`` on CSV files, DataFrames, dicts, or NumPy arrays.

        Automatically marshals in-memory tables to a temporary RFC-4180 CSV and
        parses the returned JSON into NumPy arrays. Supports all five ``dcopf``
        estimation schemas: hourly load profiles, nodal demand overrides,
        EIA Form 860/923 fleets, tabular OLS, and built-in standard grids.
        """
        with _marshal_input_csv(data, columns=columns) as csv_path:
            args = ["estimate"]
            if csv_path is not None:
                args.extend(["--input", str(csv_path)])
            if eia923 is not None:
                args.extend(["--eia923", str(Path(eia923).expanduser())])
            if grid is not None:
                args.extend(["--grid", grid])
            if hours is not None:
                args.extend(["--hours", str(int(hours))])
            if threads is not None:
                args.extend(["--threads", str(int(threads))])
            if n1:
                args.append("--n1")
            if seed is not None:
                args.extend(["--seed", str(int(seed))])
            return self._run_json(args, use_output_file=True)

    def ols(
        self,
        y: Sequence[float] | np.ndarray,
        X: Sequence[Sequence[float]] | np.ndarray,
        *,
        feature_names: Sequence[str] | None = None,
        target_name: str = "y",
    ) -> dict[str, Any]:
        """Run Rust Householder-QR OLS with Analytic, HC1, and Newey-West HAC SEs.

        The Rust backend automatically prepends an intercept column; pass only
        the non-constant regressors in ``X``.
        """
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        x_arr = np.asarray(X, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(-1, 1)
        if x_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(
                f"Row mismatch: y has {y_arr.shape[0]} rows, X has {x_arr.shape[0]} rows."
            )
        n_feat = x_arr.shape[1]
        if feature_names is not None:
            names = [str(n) for n in feature_names]
            if len(names) != n_feat:
                raise ValueError(
                    f"Expected {n_feat} feature names, got {len(names)}."
                )
        else:
            names = [f"x{i}" for i in range(1, n_feat + 1)]
        table = np.column_stack([y_arr, x_arr])
        return self.estimate(table, columns=[target_name, *names])

    def parity(
        self,
        data: str | os.PathLike[str] | Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
        *,
        grid: str | None = None,
        eia923: str | os.PathLike[str] | None = None,
        columns: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Run the IEEE 14/30 (and optional input CSV) numerical parity suite."""
        with _marshal_input_csv(data, columns=columns) as csv_path:
            args = ["parity"]
            if csv_path is not None:
                args.extend(["--input", str(csv_path)])
            if eia923 is not None:
                args.extend(["--eia923", str(Path(eia923).expanduser())])
            if grid is not None:
                args.extend(["--grid", grid])
            return self._run_json(args, use_output_file=True)

    def bench(
        self,
        data: str | os.PathLike[str] | Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
        *,
        grid: str | None = None,
        eia923: str | os.PathLike[str] | None = None,
        hours: int | None = None,
        runs: int = 3,
        threads: int | None = None,
        n1: bool = False,
        seed: int | None = None,
        columns: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Run cold + warm end-to-end timing benchmarks via ``dcopf bench``."""
        with _marshal_input_csv(data, columns=columns) as csv_path:
            args = ["bench", "--runs", str(int(runs))]
            if csv_path is not None:
                args.extend(["--input", str(csv_path)])
            if eia923 is not None:
                args.extend(["--eia923", str(Path(eia923).expanduser())])
            if grid is not None:
                args.extend(["--grid", grid])
            if hours is not None:
                args.extend(["--hours", str(int(hours))])
            if threads is not None:
                args.extend(["--threads", str(int(threads))])
            if n1:
                args.append("--n1")
            if seed is not None:
                args.extend(["--seed", str(int(seed))])
            return self._run_json(args, use_output_file=True)


def version(binary: str | os.PathLike[str] | None = None) -> str:
    """Return the compiled ``dcopf`` CLI version string."""
    return DcopfEngine(binary=binary).version()


def ptdf(
    grid: str = "ieee14",
    *,
    lodf: bool = True,
    matrices: bool = True,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Compute exact sparse PTDF and optional N-1 LODF as NumPy arrays."""
    return DcopfEngine(binary=binary).ptdf(grid=grid, lodf=lodf, matrices=matrices)


def solve(
    grid: str = "ieee14",
    *,
    n1: bool = False,
    method: str = "auto",
    formulation: str = "ptdf",
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Solve single-period DC-OPF or N-1 Security-Constrained DC-OPF."""
    return DcopfEngine(binary=binary).solve(
        grid=grid, n1=n1, method=method, formulation=formulation
    )


def solve_nodal(
    bus_ids: Sequence[int] | np.ndarray,
    pd_mw: Sequence[float] | np.ndarray,
    *,
    grid: str = "ieee14",
    n1: bool = False,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Solve single-period DC-OPF / N-1 SC-DCOPF with nodal demand overrides."""
    return DcopfEngine(binary=binary).solve_nodal(
        bus_ids=bus_ids, pd_mw=pd_mw, grid=grid, n1=n1
    )


def annual(
    grid: str = "ieee14",
    *,
    hours: int = 8_760,
    threads: int | None = None,
    n1: bool = False,
    seed: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run parallel multi-hour annual grid dispatch on a standard network."""
    return DcopfEngine(binary=binary).annual(
        grid=grid, hours=hours, threads=threads, n1=n1, seed=seed
    )


def estimate(
    data: str | os.PathLike[str] | Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
    *,
    grid: str | None = None,
    eia923: str | os.PathLike[str] | None = None,
    hours: int | None = None,
    threads: int | None = None,
    n1: bool = False,
    seed: int | None = None,
    columns: Sequence[str] | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run ``dcopf estimate`` with automatic CSV/JSON marshaling and NumPy outputs."""
    return DcopfEngine(binary=binary).estimate(
        data=data,
        grid=grid,
        eia923=eia923,
        hours=hours,
        threads=threads,
        n1=n1,
        seed=seed,
        columns=columns,
    )


def ols(
    y: Sequence[float] | np.ndarray,
    X: Sequence[Sequence[float]] | np.ndarray,
    *,
    feature_names: Sequence[str] | None = None,
    target_name: str = "y",
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run Rust Householder-QR OLS with Analytic, HC1, and Newey-West HAC SEs."""
    return DcopfEngine(binary=binary).ols(
        y=y, X=X, feature_names=feature_names, target_name=target_name
    )


def parity(
    data: str | os.PathLike[str] | Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
    *,
    grid: str | None = None,
    eia923: str | os.PathLike[str] | None = None,
    columns: Sequence[str] | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run exact IEEE 14/30 + optional CSV numerical parity verification."""
    return DcopfEngine(binary=binary).parity(
        data=data, grid=grid, eia923=eia923, columns=columns
    )


def bench(
    data: str | os.PathLike[str] | Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
    *,
    grid: str | None = None,
    eia923: str | os.PathLike[str] | None = None,
    hours: int | None = None,
    runs: int = 3,
    threads: int | None = None,
    n1: bool = False,
    seed: int | None = None,
    columns: Sequence[str] | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run cold + warm end-to-end timing benchmarks."""
    return DcopfEngine(binary=binary).bench(
        data=data,
        grid=grid,
        eia923=eia923,
        hours=hours,
        runs=runs,
        threads=threads,
        n1=n1,
        seed=seed,
        columns=columns,
    )


def _run_example() -> None:
    """Runnable end-to-end demonstration for PhD researchers."""
    engine = DcopfEngine()
    print(f"Binary: {engine.binary} ({engine.version()})")

    # 1. Exact sparse IEEE 30-bus PTDF & N-1 LODF matrices
    ptdf_res = engine.ptdf("ieee30", lodf=True)
    h_mat = ptdf_res["ptdf_matrix"]
    l_mat = ptdf_res["lodf_matrix"]
    print(
        f"IEEE 30-bus PTDF {h_mat.shape} (max residual {ptdf_res['max_solve_residual']:.2e}), "
        f"LODF {l_mat.shape}, islanding branches = {int(ptdf_res['islanding_branches'])}"
    )

    # 2. Single-period N-1 SC-DCOPF with full nodal LMP vector
    nodal = engine.solve_nodal([1, 2, 3], [0.0, 21.7, 94.2], grid="ieee14", n1=True)
    sol = nodal["solution"]
    print(
        f"IEEE 14-bus N-1 SC-DCOPF: cost=${sol['total_cost']:.2f}/h, "
        f"LW LMP=${sol['load_weighted_lmp']:.4f}/MWh, "
        f"LMP range=[${sol['nodal_lmps'].min():.2f}, ${sol['nodal_lmps'].max():.2f}]"
    )

    # 3. Multi-hour dispatch + OLS/HAC/CR1 econometrics on CSV or in-memory dict
    parity_csv = Path(__file__).resolve().parents[2] / "benchmarks" / "data" / "parity.csv"
    if parity_csv.is_file():
        est = engine.estimate(parity_csv, threads=4)
    else:
        est = engine.estimate(
            {
                "hour": np.arange(24),
                "load_scale": 0.85 + 0.30 * np.sin(np.linspace(0.0, np.pi, 24)),
                "solar_cf": np.maximum(0.0, np.sin(np.linspace(0.0, np.pi, 24))),
                "wind_cf": np.full(24, 0.5),
            },
            grid="ieee30",
            threads=4,
        )
    ols_out = est["price_load_ols"]
    print(
        f"Dispatch ({int(est['hours'])}h, {est['grid']}): "
        f"cost=${est['total_production_cost']:,.2f}, "
        f"LW LMP=${est['load_weighted_lmp_mean']:.4f}/MWh, "
        f"slope={ols_out['coefficients'][1]:.6f} $/MWh per MW "
        f"(HAC SE={ols_out['se_newey_west_hac'][1]:.6f}, R^2={ols_out['r_squared']:.4f})"
    )


if __name__ == "__main__":
    import doctest
    import sys

    if "--doctest" in sys.argv:
        failures, attempted = doctest.testmod(verbose="-v" in sys.argv)
        if failures:
            sys.exit(1)
        print(f"Doctests passed ({attempted} checks).")
    else:
        _run_example()
