from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from linreg.common.linear_function import LinearFunction


class LinearRegressionModel(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        allow_inf_nan=False,
        revalidate_instances="always",
    )

    function: LinearFunction

    def save(self, path: str) -> None:
        text = self.model_dump_json(indent=4)
        with open(path, "w", encoding="utf-8") as file:
            file.write(text + "\n")

    @classmethod
    def load(cls, path: str) -> LinearRegressionModel:
        with open(path, encoding="utf-8") as file:
            text = file.read()
        model = cls.model_validate_json(text)
        return model
