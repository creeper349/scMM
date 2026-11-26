"""External Palantir plugin entry point for SCMM."""

from .panel import render


PLUGIN_ID = "palantir"


def register(plugin):
    plugin.section("discovery", "Palantir", render)
