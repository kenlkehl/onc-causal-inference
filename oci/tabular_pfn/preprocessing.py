"""Context-only tabular preprocessor for real Stage-2 / all-evidence candidate tables.

Converts mixed pandas/PyArrow tables (numeric, binary, categorical, and 3-state EHR
missingness strings like ``not_documented`` / ``documented_unknown``) into dense
float32 matrices ``(X, M)`` strictly fitted on context rows with zero query leakage.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

_MISSING_STRINGS = frozenset(
    {
        "",
        "na",
        "n/a",
        "nan",
        "none",
        "null",
        "not_documented",
        "not documented",
        "missing",
    }
)
_UNKNOWN_STRINGS = frozenset(
    {
        "documented_unknown",
        "documented unknown",
        "unknown",
        "unk",
        "indeterminate",
        "equivocal",
    }
)
_TRUE_STRINGS = frozenset({"true", "yes", "present", "positive", "1", "y", "t"})
_FALSE_STRINGS = frozenset({"false", "no", "absent", "negative", "0", "n", "f"})


def read_tabular_file(path: str | Path):
    """Read a Parquet or CSV tabular cohort into a PyArrow table."""
    path = Path(path)
    if path.suffix.lower() in (".csv", ".tsv"):
        return pcsv.read_csv(path)
    return pq.read_table(path)


@dataclass
class _ColumnSpec:
    source_name: str
    kind: str  # "numeric" | "categorical" | "presence"
    categories: tuple[str, ...] = ()
    add_unknown_flag: bool = False
    center: float = 0.0


@dataclass
class TabularPreprocessor:
    """Fit on context rows only; expand mixed/3-state columns into numeric ``(X, M)``.

    Numeric columns with large offsets are centered using the context mean (NaN and ``M = 1`` where missing), with a
    ``<col>__documented_unknown`` indicator when some (not all) values are documented as
    unknown; categorical columns become one indicator per kept category (at most
    ``max_categories_per_col`` categories seen at least ``min_category_count`` times).
    Constant and all-missing columns are dropped, and so, by default, is a numeric column
    that is constant whenever observed.

    ``keep_presence_only_columns``: a numeric column that is constant when observed but
    missing in some (not all) rows becomes the always-observed indicator
    ``<col>__present`` (1 where observed, 0 where missing) instead of being dropped.
    ``drop_reference_level``: a categorical column with exactly two observed categories
    keeps one indicator (for the less frequent category) instead of two complementary ones.
    Both default to False; :meth:`for_model_config` turns them on for checkpoints trained
    with ``small_p_fixes``.
    """

    max_categories_per_col: int = 12
    min_category_count: int = 3
    keep_presence_only_columns: bool = False
    drop_reference_level: bool = False
    specs: list[_ColumnSpec] = field(default_factory=list)
    feature_names: list[str] = field(default_factory=list)
    source_columns: list[str] = field(default_factory=list)
    _fitted: bool = False
    # Resampled contexts retain the coding of two-level categorical variables.
    # Counts used to decide if a category has enough support are patient counts.
    reference_levels: dict[str, str] = field(default_factory=dict)
    bootstrap_rows: np.ndarray | None = field(default=None, repr=False)

    @staticmethod
    def _num_rows(table) -> int:
        return int(table.num_rows) if hasattr(table, "num_rows") else int(len(table))

    @staticmethod
    def _col_values(table, col: str) -> list:
        series = table[col]
        if hasattr(series, "to_pylist"):
            return series.to_pylist()
        return series.tolist()

    @classmethod
    def for_model_config(cls, cfg, **kwargs) -> "TabularPreprocessor":
        """A preprocessor matching a ``TabularModelConfig``: both small-P options are on when
        ``cfg.small_p_fixes`` is set."""
        fixes = bool(getattr(cfg, "small_p_fixes", False))
        kwargs.setdefault("keep_presence_only_columns", fixes)
        kwargs.setdefault("drop_reference_level", fixes)
        return cls(**kwargs)

    @staticmethod
    def _parse_numeric_value(v):
        if v is None:
            return np.nan, False
        if isinstance(v, bool):
            return (1.0 if v else 0.0), False
        if isinstance(v, (int, float, np.integer, np.floating)):
            f = float(v)
            return (f if np.isfinite(f) else np.nan), False
        s = str(v).strip().lower()
        if s in _MISSING_STRINGS:
            return np.nan, False
        if s in _UNKNOWN_STRINGS:
            return np.nan, True
        if s in _TRUE_STRINGS:
            return 1.0, False
        if s in _FALSE_STRINGS:
            return 0.0, False
        try:
            f = float(s)
            return (f if np.isfinite(f) else np.nan), False
        except ValueError:
            return None, False

    def fit(self, table, feature_cols: list[str], *, allow_empty: bool = False) -> "TabularPreprocessor":
        self.specs = []
        self.feature_names = []
        self.source_columns = []
        n_rows = self._num_rows(table)
        if self.bootstrap_rows is None:
            self.reference_levels.clear()
            distinct = None
        else:
            if np.shape(self.bootstrap_rows) != (n_rows,):
                raise ValueError("Patient indices must match the number of context rows")
            distinct = np.unique(self.bootstrap_rows, return_index=True)[1]
        for col in feature_cols:
            raw = self._col_values(table, col)
            parsed_num = []
            unknown_count = 0
            all_numeric = True
            for v in raw:
                val, is_unk = self._parse_numeric_value(v)
                if val is None:
                    all_numeric = False
                    break
                parsed_num.append(val)
                if is_unk:
                    unknown_count += 1
            if all_numeric:
                arr = np.asarray(parsed_num, dtype=np.float64)
                finite = arr[np.isfinite(arr)]
                if (
                    self.keep_presence_only_columns
                    and 0 < len(finite) < n_rows
                    and float(np.std(finite)) < 1e-8
                ):
                    # Constant when observed, sometimes missing: keep the presence pattern.
                    n_missing = n_rows - len(finite)
                    add_unk = 0 < unknown_count < n_missing
                    self.specs.append(
                        _ColumnSpec(source_name=col, kind="presence", add_unknown_flag=add_unk)
                    )
                    self.feature_names.append(f"{col}__present")
                    self.source_columns.append(col)
                    if add_unk:
                        self.feature_names.append(f"{col}__documented_unknown")
                        self.source_columns.append(col)
                    continue
                if len(finite) == 0 or float(np.std(finite)) < 1e-8:
                    # Drop strictly constant or 100%-missing columns
                    if unknown_count == 0 or unknown_count == n_rows:
                        continue
                add_unk = 0 < unknown_count < n_rows
                self.specs.append(
                    _ColumnSpec(
                        source_name=col, kind="numeric", add_unknown_flag=add_unk,
                        # Avoid destroying small differences on the first float32 cast.
                        # Preserve natural zeros for ordinary numeric and binary inputs.
                        center=float(np.mean(finite)) if abs(np.mean(finite)) > 1000 * np.std(finite) else 0.0,
                    )
                )
                self.feature_names.append(col)
                self.source_columns.append(col)
                if add_unk:
                    self.feature_names.append(f"{col}__documented_unknown")
                    self.source_columns.append(col)
            else:
                counts: dict[str, int] = {}
                unknown_count = 0
                values = raw if distinct is None else [raw[i] for i in distinct]
                for v in values:
                    if v is None:
                        continue
                    s = str(v).strip()
                    low = s.lower()
                    if low in _MISSING_STRINGS:
                        continue
                    if low in _UNKNOWN_STRINGS:
                        unknown_count += 1
                        continue
                    counts[s] = counts.get(s, 0) + 1
                kept = [
                    cat
                    for cat, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                    if cnt >= self.min_category_count
                ][: self.max_categories_per_col]
                if self.drop_reference_level:
                    if distinct is None and len(kept) == 2 and len(counts) == 2:
                        self.reference_levels[col] = kept[0]
                    if col in self.reference_levels:
                        kept = [v for v in kept if v != self.reference_levels[col]]
                add_unk = 0 < unknown_count < len(values)
                if not kept and not add_unk:
                    continue
                self.specs.append(
                    _ColumnSpec(
                        source_name=col,
                        kind="categorical",
                        categories=tuple(kept),
                        add_unknown_flag=add_unk,
                    )
                )
                for cat in kept:
                    self.feature_names.append(f"{col}=={cat}")
                    self.source_columns.append(col)
                if add_unk:
                    self.feature_names.append(f"{col}__documented_unknown")
                    self.source_columns.append(col)
        if not self.feature_names and not allow_empty:
            if self.bootstrap_rows is None:
                raise ValueError("No non-constant candidate features survived preprocessing")
            # Some valid small draws have no variation at all. Give the PFN a
            # constant, inactive column, without drawing again or using a query.
            self.feature_names.append("__constant_context__")
            self.source_columns.append("__constant_context__")
        self._fitted = True
        return self

    def transform(self, table) -> tuple[np.ndarray, np.ndarray]:
        if not self._fitted and not self.specs:
            raise RuntimeError("TabularPreprocessor must be fit() before transform()")
        n_rows = self._num_rows(table)
        if not self.specs:
            x = np.zeros((n_rows, len(self.feature_names)), dtype=np.float32)
            return x, np.zeros_like(x)
        n_out = len(self.feature_names)
        X = np.zeros((n_rows, n_out), dtype=np.float32)
        M = np.zeros((n_rows, n_out), dtype=np.float32)
        col_pos = 0
        for spec in self.specs:
            raw = self._col_values(table, spec.source_name)
            if spec.kind == "presence":
                unk = np.zeros(n_rows, dtype=np.float32)
                for i, v in enumerate(raw):
                    val, is_unk = self._parse_numeric_value(v)
                    X[i, col_pos] = 0.0 if val is None or not np.isfinite(val) else 1.0
                    if is_unk:
                        unk[i] = 1.0
                col_pos += 1
                if spec.add_unknown_flag:
                    X[:, col_pos] = unk
                    col_pos += 1
            elif spec.kind == "numeric":
                unk = np.zeros(n_rows, dtype=np.float32)
                for i, v in enumerate(raw):
                    val, is_unk = self._parse_numeric_value(v)
                    if val is None or not np.isfinite(val):
                        X[i, col_pos] = np.nan
                        M[i, col_pos] = 1.0
                    else:
                        X[i, col_pos] = float(val) - spec.center
                    if is_unk:
                        unk[i] = 1.0
                col_pos += 1
                if spec.add_unknown_flag:
                    X[:, col_pos] = unk
                    col_pos += 1
            else:
                cat_to_offset = {cat: idx for idx, cat in enumerate(spec.categories)}
                n_cats = len(spec.categories)
                unk = np.zeros(n_rows, dtype=np.float32)
                for i, v in enumerate(raw):
                    if v is None:
                        if n_cats:
                            X[i, col_pos : col_pos + n_cats] = np.nan
                            M[i, col_pos : col_pos + n_cats] = 1.0
                        continue
                    s = str(v).strip()
                    low = s.lower()
                    if low in _MISSING_STRINGS:
                        if n_cats:
                            X[i, col_pos : col_pos + n_cats] = np.nan
                            M[i, col_pos : col_pos + n_cats] = 1.0
                        continue
                    if low in _UNKNOWN_STRINGS:
                        unk[i] = 1.0
                        if n_cats:
                            X[i, col_pos : col_pos + n_cats] = np.nan
                            M[i, col_pos : col_pos + n_cats] = 1.0
                        continue
                    off = cat_to_offset.get(s)
                    if off is not None:
                        X[i, col_pos + off] = 1.0
                col_pos += n_cats
                if spec.add_unknown_flag:
                    X[:, col_pos] = unk
                    col_pos += 1
        return X, M

    def fit_transform(self, table, feature_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
        self.fit(table, feature_cols)
        return self.transform(table)
