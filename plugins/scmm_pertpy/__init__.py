PLUGIN_ID = "scmm_pertpy"


def register(plugin):
    from .panel import render

    plugin.section("analysis", "Pertpy", render)
