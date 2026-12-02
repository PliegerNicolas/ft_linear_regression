from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from pydantic import ConfigDict, TypeAdapter, ValidationError
import pandas


@dataclass(frozen=True, slots=True)
class DataSet:
    columns: dict[str, tuple[Any, ...]]

    @classmethod
    def load(
        cls,
        path: str,
        column_types: dict[str, type[Any]],
    ) -> DataSet:
        column_names = list(column_types)
        table = pandas.read_csv(
            path,
            comment="#",
            usecols=column_names,
            dtype=str,
            encoding="utf-8",
        )

        columns = {}
        for name, value_type in column_types.items():
            adapter = TypeAdapter(
                value_type,
                config=ConfigDict(allow_inf_nan=False),
            )

            checked_values = []
            raw_values = table[name].tolist()
            for row, raw_value in enumerate(raw_values, start=1):
                try:
                    value = adapter.validate_python(raw_value)
                except ValidationError as error:
                    reason = error.errors()[0]["msg"]
                    message = f"{path}: column {name!r}, row {row}: {reason}"
                    raise ValueError(message) from None
                checked_values.append(value)

            columns[name] = tuple(checked_values)

        dataset = cls(columns=columns)
        return dataset
