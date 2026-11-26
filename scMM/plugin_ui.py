"""Streamlit integration for the SCMM plugin registry."""

from dataclasses import dataclass
from functools import partial

from .plugins import PluginRegistry


def registry(st):
    if "plugin_registry" not in st.session_state:
        st.session_state.plugin_registry = PluginRegistry()
    return st.session_state.plugin_registry


@dataclass
class PluginContext:
    st: object
    data: object
    key: str
    execute: object
    plot: object


def render(st, callback, key):
    from .webapp import _execute, _plotly_with_export, _terminal

    def execute(title, function, *, on_success=None):
        return _execute(st, _terminal(st), title, function, on_success=on_success)

    def plot(figure, name):
        return _plotly_with_export(st, figure, f"{key}_{name}")

    try:
        callback(PluginContext(st, st.session_state.data, key, execute, plot))
    except Exception as exc:
        st.error(f"插件运行失败：{exc}")


def controls(st):
    plugins = registry(st)
    with st.sidebar.expander("导入插件"):
        st.caption("Python 插件可访问本机和当前数据。请仅导入你信任的插件。")
        upload = st.file_uploader("插件包（ZIP）", type=["zip"], key="scmm_plugin_upload")
        if st.button("信任并导入插件", disabled=upload is None):
            try:
                plugins.load(upload.getvalue())
                st.success("插件已加载。")
            except (Exception, SystemExit) as exc:
                st.error(f"插件导入失败：{exc}")
        if plugins.plugins:
            plugin_id = st.selectbox("已加载插件", list(plugins.plugins), key="scmm_loaded_plugin")
            if st.button("卸载插件"):
                plugins.remove(plugin_id)
                st.rerun()


def _entries(st, page, under=None):
    return [(title, callback, f"plugin_{plugin.id}_{page}_{under}_{index}")
            for plugin in registry(st).plugins.values()
            for index, ((parent, section, title), callback) in enumerate(plugin.sections.items())
            if (parent, section) == (page, under)]


def sections(st, page, under=None):
    for title, callback, key in _entries(st, page, under):
        with st.expander(title):
            render(st, callback, key)


def tabs(st, page, titles, **options):
    entries = _entries(st, page)
    containers = st.tabs([*titles, *(title for title, _, _ in entries)], **options)
    for container, (_, callback, key) in zip(containers[len(titles):], entries):
        with container:
            render(st, callback, key)
    return containers[:len(titles)]


def pages(st):
    return [st.Page(partial(render, st, callback, f"plugin_{plugin.id}_page_{index}"),
                    title=title, url_path=f"plugin-{plugin.id}-{index}")
            for plugin in registry(st).plugins.values()
            for index, (title, callback) in enumerate(plugin.pages.items())]
