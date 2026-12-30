"""Structured per-interview metadata.

Shape: metadata -> case_id, profile -> age. Profile holds decedent
attributes.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional

# Days per age unit
DAYS_PER_UNIT = {
    "hours": 1 / 24,
    "days": 1.0,
    "weeks": 7.0,
    "months": 365.25 / 12,
    "years": 365.25,
}


@dataclass
class Age:
    value: Optional[float] = None
    unit: Optional[str] = None

    def in_unit(self, unit: str) -> Optional[float]:
        if self.value is None or self.unit not in DAYS_PER_UNIT:
            return None
        return self.value * DAYS_PER_UNIT[self.unit] / DAYS_PER_UNIT[unit]

    @property
    def hours(self) -> Optional[float]:
        return self.in_unit("hours")

    @property
    def days(self) -> Optional[float]:
        return self.in_unit("days")

    @property
    def weeks(self) -> Optional[float]:
        return self.in_unit("weeks")

    @property
    def months(self) -> Optional[float]:
        return self.in_unit("months")

    @property
    def years(self) -> Optional[float]:
        return self.in_unit("years")

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> Optional["Age"]:
        if not d or d.get("value") is None:
            return None
        return cls(value=d.get("value"), unit=d.get("unit"))

    def to_dict(self) -> dict:
        return {"value": self.value, "unit": self.unit}


def _measurement(value) -> Optional[float]:
    """Return a positive measurement as a float, or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if value > 0 else None


def _text(value) -> Optional[str]:
    """Return text without surrounding spaces, or None if blank or not text."""
    return (value.strip() or None) if isinstance(value, str) else None


def _date(value) -> Optional[str]:
    """Return an ISO date (YYYY-MM-DD), or None if it is not one."""
    try:
        return date.fromisoformat(value).isoformat()
    except (TypeError, ValueError):
        return None


def _choice(value, choices) -> Optional[str]:
    """Return the value if it is one of the choices, or None."""
    return value if value in choices else None


@dataclass
class Profile:
    # One of COHORTS
    cohort: Optional[str] = None
    age: Optional[Age] = None
    stillbirth: bool = False
    # ID in a linked study, e.g. HDSS or CHAMPS
    study_id: Optional[str] = None
    other_id: Optional[str] = None
    # e.g. national ID, household ID
    other_id_type: Optional[str] = None
    given_names: Optional[str] = None
    surname: Optional[str] = None
    # ISO dates, YYYY-MM-DD
    date_of_birth: Optional[str] = None
    date_of_death: Optional[str] = None
    date_of_admission: Optional[str] = None
    residence: Optional[str] = None
    # One of LOCATION_TYPES
    residence_type: Optional[str] = None
    # One of PLACES_OF_DEATH
    place_of_death: Optional[str] = None
    death_location: Optional[str] = None
    # One of LOCATION_TYPES
    death_location_type: Optional[str] = None
    # One of SEXES
    sex: Optional[str] = None
    # One of MANNERS_OF_DEATH
    manner_of_death: Optional[str] = None
    birth_weight_g: Optional[float] = None
    # One of HIV_STATUSES
    hiv_status: Optional[str] = None
    weight_kg_admission: Optional[float] = None
    weight_kg_death: Optional[float] = None
    muac_cm_admission: Optional[float] = None
    muac_cm_death: Optional[float] = None

    COHORTS = ("child", "adult")
    SEXES = ("female", "male", "ambiguous")
    MANNERS_OF_DEATH = ("disease", "accident", "self_harm", "assault",
                        "pending_investigation", "unknown")
    HIV_STATUSES = ("negative", "positive", "exposed", "unknown")
    PLACES_OF_DEATH = ("hospital", "other_health_facility", "home", "on_route",
                       "other", "unknown")
    LOCATION_TYPES = ("province", "district", "sub_district", "village",
                      "household")
    MEASUREMENTS = ("birth_weight_g", "weight_kg_admission", "weight_kg_death",
                    "muac_cm_admission", "muac_cm_death")
    TEXTS = ("study_id", "other_id", "other_id_type", "given_names", "surname",
             "residence", "death_location")
    DATES = ("date_of_birth", "date_of_death", "date_of_admission")
    CHOICES = {"cohort": COHORTS, "sex": SEXES,
               "manner_of_death": MANNERS_OF_DEATH, "hiv_status": HIV_STATUSES,
               "place_of_death": PLACES_OF_DEATH,
               "residence_type": LOCATION_TYPES,
               "death_location_type": LOCATION_TYPES}

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> Optional["Profile"]:
        if not d:
            return None
        profile = cls(
            age=Age.from_dict(d.get("age")),
            stillbirth=bool(d.get("stillbirth", False)),
            **{name: _choice(d.get(name), choices)
               for name, choices in cls.CHOICES.items()},
            **{name: _text(d.get(name)) for name in cls.TEXTS},
            **{name: _date(d.get(name)) for name in cls.DATES},
            **{name: _measurement(d.get(name)) for name in cls.MEASUREMENTS},
        )
        if profile == cls():
            return None
        return profile

    def to_dict(self) -> dict:
        return {
            "age": self.age.to_dict() if self.age else None,
            "stillbirth": self.stillbirth,
            **{name: getattr(self, name) for name in
               (*self.CHOICES, *self.TEXTS, *self.DATES, *self.MEASUREMENTS)},
        }


@dataclass
class Metadata:
    case_id: Optional[str] = None
    profile: Optional[Profile] = None

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "Metadata":
        if not d:
            return cls()
        return cls(case_id=_text(d.get("case_id")),
                   profile=Profile.from_dict(d.get("profile")))

    def to_dict(self) -> dict:
        return {"case_id": self.case_id,
                "profile": self.profile.to_dict() if self.profile else None}

    def is_empty(self) -> bool:
        return self.case_id is None and self.profile is None
