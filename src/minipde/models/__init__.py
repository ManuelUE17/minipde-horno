"""Modelos físicos de MiniPDE."""
from minipde.models.diffusion_stationary import (
    DiffusionSolution,
    EnergyBalance,
    StationaryDiffusionProblem,
    assemble,
    energy_balance,
    solve,
)

__all__ = [
    "DiffusionSolution",
    "EnergyBalance",
    "StationaryDiffusionProblem",
    "assemble",
    "energy_balance",
    "solve",
]
