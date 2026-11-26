# SCMM 插件

展开网页左侧“导入插件”，选择可信的 ZIP 插件包并点击“信任并导入插件”。插件由运行 SCMM 的 Python 执行，可访问该进程能访问的数据和文件。导入的插件在当前网页会话内生效，可在同一面板卸载。

ZIP 中放一个顶层 Python 包目录，在其 `__init__.py` 中定义唯一的 `PLUGIN_ID` 和 `register(plugin)`。模块通过相对导入引用包内代码，资源文件可按 `__file__` 定位。

```text
sample_overview.zip
└── sample_overview/
    ├── __init__.py
    ├── panel.py
    └── resources/
        └── help.txt
```

下面是 `__init__.py` 的示例。它在侧栏新增页面，在“降维、聚类与轨迹”新增标签页，并在已有的“聚类”标签页中插入面板。

```python
from .panel import overview

PLUGIN_ID = "sample_overview"

def register(plugin):
    plugin.page("样本速览", overview)
    plugin.section("discovery", "样本速览", overview)
    plugin.section("discovery", "聚类输入速览", overview, under="clustering")
```

`panel.py` 中的 `overview(ctx)` 可用 `ctx.st.dataframe(ctx.data.obs.head(20))` 显示样本元数据。绘制前可检查用户是否已加载数据。

每个绘制函数获得 `ctx.st`、当前数据 `ctx.data` 和专属的控件键前缀 `ctx.key`。可用 `ctx.execute(title, run, on_success=save)` 运行耗时任务，`run(progress)` 计算结果，`save(result)` 在成功后提交数据修改。使用 `ctx.plot(figure, name)` 可接入交互绘图与导出。

| 页面 ID | 内置面板 ID，供 `under` 使用 |
| --- | --- |
| `data` | `extraction` |
| `preview` | `chromatogram`, `spectrum`, `cells`, `processed` |
| `preprocess` | `normalize`, `impute`, `batch`, `cell_filters`, `feature_filters`, `quality` |
| `discovery` | `reduction`, `clustering`, `trajectory`, `embedding`, `evaluation` |
| `analysis` | `differential`, `network`, `supervised`, `trends` |
| `annotation` | `isotopes`, `ms1`, `msms`, `summary`, `manual` |
| `results` | `table`, `export` |
| `terminal` | 通过页面级 `section` 扩展 |

通过 `plugin.algorithm(kind, name, run, parameters=None, scale=False)` 将算法加入现有选择框。算法名使用小写字母、数字和下划线，以字母开头。可选的 `parameters(st, data, key)` 绘制参数控件并返回参数字典。

| `kind` | `run` 的输入和输出 |
| --- | --- |
| `reduction` | `run(X, n_components=..., random_state=..., **params)` 返回细胞 × 分量矩阵 |
| `clustering` | `run(X, random_state=..., **params)` 返回每个细胞的标签 |
| `supervised` | `run(random_state=..., **params)` 返回兼容 scikit-learn 的分类器。指定 `scale=True` 时训练流水线先标准化输入 |

例如，在 `register` 中加入 `plugin.algorithm("clustering", "my_cluster", fit)`，即可让 `fit` 出现在聚类算法选择框。聚类稳健性评估会在不同细胞子集上按相同参数多次调用该函数。

从项目根目录的 `plugins` 文件夹选择 [SCMM-Palantir.zip](../plugins/SCMM-Palantir.zip) 导入，再打开“降维、聚类与轨迹 → Palantir”。首次使用可在该页安装依赖。选择输入表示、根细胞以及可选的终末细胞即可运行。伪时间和熵写入 `obs`，扩散分量和命运概率写入 `obsm`。

## 批次校正扩展

通过 `plugin.algorithm("batch", "my_method", correct, parameters=controls)` 注册新方法。网页将其列入“预处理与质量控制 → 批次效应校正”。`controls(st, data, key)` 返回方法参数字典。`correct(X, *, obs, batch_key, covariates, **params)` 接收当前层中有效细胞 × 有效特征的浮点矩阵，以及行序对应的细胞元数据，返回尺寸相同的有限数值矩阵。SCMM 负责将校正结果写入新层，并记录输入层、批次字段和参数。
