"""Generate separate validation data or score unsealed RMST studies."""
from functools import partial

from . import outcome_validation as _runner

generate_validation = partial(_runner.generate_validation, endpoint="rmst")
score_validation = partial(_runner.score_validation, endpoint="rmst")


if __name__ == "__main__":
    _runner.main("rmst")
