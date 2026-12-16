"""Generate separate validation data or score unsealed CONTINUOUS studies."""
from functools import partial

from . import outcome_validation as _runner

generate_validation = partial(_runner.generate_validation, endpoint="continuous")
score_validation = partial(_runner.score_validation, endpoint="continuous")


if __name__ == "__main__":
    _runner.main("continuous")
