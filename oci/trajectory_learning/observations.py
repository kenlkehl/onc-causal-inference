"""Aligned numeric observations with named channels and irregular dates."""

from dataclasses import dataclass
from numbers import Real

import numpy as np


@dataclass
class Records:
    n: int
    keys: tuple
    row: np.ndarray
    channel: np.ndarray
    day: np.ndarray
    value: np.ndarray

    def __post_init__(self):
        if (
            not self.n > 0
            or len(set(self.keys)) != len(self.keys)
            or not all(isinstance(k, str) and k for k in self.keys)
        ):
            raise ValueError("invalid cohort or repeated measurement key")
        if any(
            a.ndim != 1 or len(a) != len(self.row)
            for a in (self.row, self.channel, self.day, self.value)
        ):
            raise ValueError("measurement vector mismatch")
        if self.row.dtype.kind not in "iu" or self.channel.dtype.kind not in "iu":
            raise ValueError("indices must be integers")
        if len(self.row) and (
            self.row.min() < 0
            or self.row.max() >= self.n
            or self.channel.min() < 0
            or self.channel.max() >= len(self.keys)
        ):
            raise ValueError("index outside measurement table")
        if not (
            np.isfinite(self.value).all() and np.isfinite(self.day).all() and (self.day <= 0).all()
        ):
            raise ValueError("complete pre-index measurements required")

    @classmethod
    def from_series(cls, data):
        """A row can contain arbitrarily named channels or no measurements."""
        keys = {}
        row, channel, dates, values = [], [], [], []
        for i, record in enumerate(data):
            if record is None:
                continue
            if not isinstance(record, dict):
                raise TypeError("series must map a key to day, value pairs")
            for key, v in record.items():
                index = keys.setdefault(key, len(keys))
                for day, x in v:
                    if (
                        any(
                            not isinstance(t, Real) or isinstance(t, bool) or not np.isfinite(t)
                            for t in (day, x)
                        )
                        or day > 0
                    ):
                        raise ValueError("need finite numeric values on or before the index day")
                    row.append(i)
                    channel.append(index)
                    dates.append(day)
                    values.append(x)
        return cls(
            len(data),
            tuple(keys),
            np.array(row, np.int32),
            np.array(channel, np.int32),
            np.array(dates, np.float32),
            np.array(values, np.float32),
        )

    def save(self, path, patients, source):
        if len(patients) != self.n or len(np.unique(patients)) != self.n:
            raise ValueError("mismatched people")
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(
                f,
                patients=patients,
                source=source,
                keys=np.array(self.keys, dtype=str),
                row=self.row,
                channel=self.channel,
                day=self.day,
                value=self.value,
            )
        tmp.replace(path)

    @classmethod
    def load(cls, path, patients, source=None):
        with np.load(path, allow_pickle=False) as f:
            if source is not None and source != str(f["source"]):
                raise ValueError("different population or input")
            np.testing.assert_array_equal(patients, f["patients"])
            return cls(
                len(patients),
                tuple(f["keys"].tolist()),
                f["row"],
                f["channel"],
                f["day"],
                f["value"],
            )
