"""Registration API for trusted local Python plugins."""

from dataclasses import dataclass, field
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile


PAGE_IDS = ("data", "preview", "preprocess", "discovery", "analysis", "annotation", "results", "terminal")
SECTION_IDS = dict.fromkeys(PAGE_IDS)
SECTION_IDS.update(discovery=("reduction", "clustering", "trajectory", "embedding", "evaluation"),
                   analysis=("differential", "wgcna", "network", "supervised", "trends"),
                   data=("extraction",),
                   preview=("chromatogram", "spectrum", "cells", "processed"),
                   preprocess=("normalize", "impute", "batch", "cell_filters", "feature_filters", "quality"),
                   annotation=("isotopes", "ms1", "msms", "summary", "manual"),
                   results=("table", "export"))
BUILTIN_ALGORITHMS = {
    "reduction": {"pca", "umap", "tsne", "t-sne", "isomap", "lle", "locally_linear"},
    "clustering": {"leiden", "louvain", "kmeans", "agglomerative", "hierarchical", "dbscan"},
    "supervised": {"logistic", "lr", "random_forest", "rf", "lda", "plsda", "pls-da", "extra_trees", "gradient_boosting", "knn", "gaussian_nb"},
    "batch": {"location_scale", "linear", "combat"},
}


@dataclass
class Plugin:
    id: str
    pages: dict = field(default_factory=dict)
    sections: dict = field(default_factory=dict)
    algorithms: dict = field(default_factory=dict)
    module_name: str | None = None
    directory: TemporaryDirectory | None = None

    def page(self, title, render):
        """Append a sidebar page. render(context) draws its contents."""
        self.pages[title] = render

    def section(self, page, title, render, *, under=None):
        """Add a module to a page, or a panel inside an existing section."""
        if page not in SECTION_IDS or (under is not None and under not in (SECTION_IDS[page] or ())):
            raise ValueError(f"Unknown plugin location: {page}/{under}")
        self.sections[(page, under, title)] = render

    def algorithm(self, kind, name, run, *, parameters=None, scale=False):
        """Add a selectable algorithm and an optional parameter rendering callback."""
        reserved = BUILTIN_ALGORITHMS[kind]
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in reserved:
            raise ValueError(f"Unavailable algorithm name: {name}")
        self.algorithms[(kind, name)] = Algorithm(run, parameters, scale)


@dataclass(frozen=True)
class Algorithm:
    run: object
    parameters: object = None
    scale: bool = False


class PluginRegistry:
    def __init__(self):
        self.plugins = {}

    def add(self, plugin):
        if not re.fullmatch(r"[a-z][a-z0-9_]*", plugin.id) or plugin.id in self.plugins:
            raise ValueError(f"Invalid or already loaded plugin ID: {plugin.id}")
        used = {key for installed in self.plugins.values() for key in installed.algorithms}
        if used.intersection(plugin.algorithms):
            raise ValueError("A plugin algorithm with this name is already loaded.")
        self.plugins[plugin.id] = plugin
        return plugin

    def load(self, content):
        """Import one explicitly trusted Python package from a ZIP archive."""
        module_name = f"_scmm_plugin_{uuid4().hex}"
        directory = TemporaryDirectory(prefix="scmm-plugin-")
        try:
            with ZipFile(BytesIO(content)) as archive:
                members = archive.infolist()
                paths = [member.filename.rstrip("/").split("/") for member in members]
                if any(re.search(r'[\\:*?"<>|\x00-\x1f]', member.filename)
                       or any(part in {"", ".", ".."} or part.endswith((" ", ".")) for part in parts)
                       for member, parts in zip(members, paths)):
                    raise ValueError("Invalid path in the plugin archive.")
                roots = {parts[0] for parts in paths}
                if len(roots) != 1:
                    raise ValueError("The ZIP must contain one top-level Python package directory.")
                root, = roots
                if not root.isidentifier() or f"{root}/__init__.py" not in archive.namelist():
                    raise ValueError("The plugin needs a valid Python package name and an __init__.py file.")
                if sum(member.file_size for member in members) > 256 * 1024**2:
                    raise ValueError("The extracted plugin exceeds 256 MiB.")
                archive.extractall(directory.name)
            package = Path(directory.name) / root
            spec = spec_from_file_location(module_name, package / "__init__.py",
                                           submodule_search_locations=[str(package)])
            module = module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            plugin = Plugin(module.PLUGIN_ID, module_name=module_name, directory=directory)
            module.register(plugin)
            return self.add(plugin)
        except BaseException:
            self._unload_modules(module_name)
            directory.cleanup()
            raise

    def remove(self, plugin_id):
        plugin = self.plugins.pop(plugin_id)
        if plugin.module_name:
            self._unload_modules(plugin.module_name)
        if plugin.directory:
            plugin.directory.cleanup()

    @staticmethod
    def _unload_modules(module_name):
        for name in tuple(sys.modules):
            if name == module_name or name.startswith(module_name + "."):
                sys.modules.pop(name, None)

    def algorithms(self, kind):
        return {name: algorithm for plugin in self.plugins.values()
                for (category, name), algorithm in plugin.algorithms.items() if category == kind}
