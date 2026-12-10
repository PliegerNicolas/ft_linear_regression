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
        columnTypes: dict[str, type[Any]],
    ) -> DataSet:
        columnNames = list(columnTypes)
        table = pandas.read_csv(
            path,
            comment="#",
            usecols=columnNames,
            dtype=str,
            encoding="utf-8",
        )

        columns = {}
        for name, valueType in columnTypes.items():
            adapter = TypeAdapter(
                valueType,
                config=ConfigDict(allow_inf_nan=False),
            )

            checkedValues = []
            rawValues = table[name].tolist()
            for row, rawValue in enumerate(rawValues, start=1):
                try:
                    value = adapter.validate_python(rawValue)
                except ValidationError as error:
                    reason = error.errors()[0]["msg"]
                    message = f"{path}: column {name!r}, row {row}: {reason}"
                    raise ValueError(message) from None
                checkedValues.append(value)

            columns[name] = tuple(checkedValues)

        dataset = cls(columns=columns)
        return dataset
