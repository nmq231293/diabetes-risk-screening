"""XGBoost estimator whose pickle is portable across operating systems and builds."""
from __future__ import annotations

from xgboost import Booster, XGBClassifier


class PortableXGBClassifier(XGBClassifier):
    """XGBClassifier that pickles its booster in XGBoost's documented model format (UBJSON).

    The default pickle stores a memory snapshot, which XGBoost does not guarantee to load on another
    platform or build (a bundle built on Linux failed on Windows with "input stream corrupted").
    """

    def __getstate__(self) -> dict:
        state = dict(super().__getstate__())  # may be self.__dict__ itself: never mutate it
        booster = state.pop("_Booster", None)
        if booster is not None:
            state["_booster_ubj"] = bytes(booster.save_raw(raw_format="ubj"))
        return state

    def __setstate__(self, state: dict) -> None:
        raw = state.pop("_booster_ubj", None)
        super().__setstate__(state)
        if raw is not None:
            booster = Booster()
            booster.load_model(bytearray(raw))
            self._Booster = booster
