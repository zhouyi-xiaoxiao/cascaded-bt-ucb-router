"""The synthetic configuration used when the caller supplies none."""
from __future__ import annotations

from .types import ArmConfig, RouterConfig


def default_config() -> RouterConfig:
    return RouterConfig(arms=[
        ArmConfig("local-fast", local=True, capability_prior=(.6, .1, .1, .0, .2, .5, .7, .2, .2, .5)),
        ArmConfig("local-reasoning", local=True, capability_prior=(.7, .7, .3, .2, .2, .2, .8, .4, .5, .2)),
        ArmConfig("cloud-general", capability_prior=(.8, .5, .4, .3, .4, -.2, -.5, .6, .5, .2), quota=100),
        ArmConfig("cloud-code", capability_prior=(.8, .6, .3, .4, .2, -.1, -.5, .9, .7, .1), quota=100),
        ArmConfig("cloud-longctx", capability_prior=(.7, .3, .5, .9, .3, -.1, -.4, .3, .3, .8), quota=100),
    ])
