"""Person-disjoint outer folds with inner-only model/optimizer selection."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PersonFold:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    test_people: tuple[str, ...]


def person_folds(people, count=5, seed=2209):
    groups = np.asarray(people)
    unique = np.unique(groups)
    if count < 2 or len(unique) < count + 2:
        raise ValueError("Kişi bazlı dış test ve iç doğrulama için yeterli kişi yok.")
    rng = np.random.default_rng(seed)
    unique = rng.permutation(unique)
    folds = []
    for held in np.array_split(unique, count):
        remaining = np.array([g for g in unique if g not in set(held)])
        validation_people = remaining[: max(3, len(remaining) // 5)]
        training_people = remaining[len(validation_people) :]
        folds.append(
            PersonFold(
                np.flatnonzero(np.isin(groups, training_people)),
                np.flatnonzero(np.isin(groups, validation_people)),
                np.flatnonzero(np.isin(groups, held)),
                tuple(str(g) for g in held),
            )
        )
    return folds
