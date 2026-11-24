"""Guards that make a future freeze fail loudly."""
import numpy as np

FREEZE_THRESHOLD = 1e-10   # REGISTRATION.md G1.7


class FrozenDynamicsError(RuntimeError):
    pass


def max_population_change(pops: np.ndarray) -> float:
    pops = np.asarray(pops)
    return float(np.max(np.abs(pops - pops[:1])))


def assert_not_frozen(pops: np.ndarray, has_coupling: bool, label: str = "") -> float:
    """Raise if a trajectory with nonzero interstate coupling shows no population change."""
    dmax = max_population_change(pops)
    if has_coupling and dmax < FREEZE_THRESHOLD:
        raise FrozenDynamicsError(
            f"{label}: populations frozen (max |P(t)-P(0)| = {dmax:.2e}) despite nonzero coupling")
    return dmax
