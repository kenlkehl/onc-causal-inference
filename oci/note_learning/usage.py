"""Apply a frozen prior to raw measurements in a previously unseen study."""

from dataclasses import dataclass

import torch

from .similarity import FittedLanguage, Statistics
from .study_space import StudySpace
from .utility import WIDTH, Utility, loadings, structural_profile


@dataclass
class Usage:
    network: Utility
    center: torch.Tensor
    scale: torch.Tensor
    target_scale: torch.Tensor

    @classmethod
    def load(cls, path, device="cpu"):
        state = torch.load(path, map_location="cpu", weights_only=True)
        meta = state["meta"]
        model = Utility(**meta["config"])
        model.load_state_dict(state["weights"], strict=True)
        model.eval().to(device)
        c, s, k = [state[key].to(device) for key in ("center", "scale", "target_scale")]
        if (
            c.shape != (WIDTH,)
            or s.shape != c.shape
            or k.shape != (2,)
            or s.min() <= 0
            or k.min() <= 0
            or not all(torch.isfinite(z).all() for z in (c, s, k))
        ):
            raise ValueError("invalid feature normalization")
        return cls(model, c, s, k), meta

    @torch.no_grad()
    def predict(self, profile):
        x = ((profile - self.center) / self.scale).clip(-6, 6)
        return self.network(x) * self.target_scale[None, :, None, None]


@dataclass
class LocalStudy:
    stats: Statistics
    profile: torch.Tensor

    @classmethod
    @torch.no_grad()
    def context(cls, x, units, reference):
        """Expect only histories from the context patients."""
        if (x[:, :, 0].sum(1) == 0).any():
            raise ValueError("empty record in context")
        stats = Statistics.fit(x, units, reference)
        profile = structural_profile(stats.apply(x), stats)
        return cls(stats, profile)

    @torch.no_grad()
    def project(self, prior, x, *, rank=64, power=1.0, effect=2.0):
        matrices = prior.predict(self.profile)
        w = loadings(matrices, self.stats.active, effect=effect, power=power)
        read = FittedLanguage(self.stats, w)
        return StudySpace.from_measurements(read, x, rank=rank)
