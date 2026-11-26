# SCMM · Pertpy

在 SCMM 左侧“导入插件”中选择 **SCMM-Pertpy.zip**，点击“信任并导入插件”。打开“统计与监督学习 → Pertpy”。升级时先卸载当前会话里已加载的旧版插件，再导入新版 ZIP。uv 可在页面内安装。首次计算时，uv 会下载 Python 3.13 和 Pertpy 1.5.1，后续复用本机缓存。scCODA 首次运行会下载 JAX 后端。

在页首选择 `obs` 中的实验条件、参与比较的条件和对照。数值分析可使用当前数据层或已有降维结果。细胞筛选和文件筛选均生效，使用强度矩阵时同时应用特征筛选。

| 分析 | 操作和输出 |
| --- | --- |
| 扰动空间（Perturbation space） | 每个点代表一个实验条件。PseudobulkSpace 汇总条件的特征，CentroidSpace 选取最接近条件中心的观测，DistanceSpace 使用条件间距离。可查看相邻条件并下载坐标与条件表示。 |
| 距离与相似性 | 距离热图、参照条件排名、可选 Bootstrap 标准差与对照置换检验。相似性可选距离的高斯转换，也可对相对对照的特征差值计算余弦、Pearson 或 Spearman 相似性。差值全零的条件在后一模式中没有方向。 |
| 细胞扰动潜空间 | 每个点代表一个细胞。从每个细胞的强度或嵌入值中减去对照均值，可在文件批次或具有对照的供体内匹配。用 PCA、UMAP 或使用条件标签的 LDA 投影。通过“将潜空间写入 obsm”保存坐标，再保存 H5AD 即可复用。单维结果附加一列零用于二维绘图。 |
| 细胞亚群变化 | 选择细胞类型或聚类标签，查看亚群计数、百分比和重复间的分布。指定独立样本或供体后，可用重复级置换检验、配对置换检验或 Pertpy scCODA。置换检验报告平均比例差和 BH 校正。scCODA 报告亚群的后验纳入概率与可信变化。 |

距离分析可限制每条件使用的细胞数，或先按条件与重复取细胞均值。距离置换检验采用独立观测，每条件至少需要两个观测。共享供体的亚群组成可用配对置换检验，只使用对照和该扰动条件都出现的供体。

## English

Import **SCMM-Pertpy.zip** from the sidebar, then open **Statistics and supervised learning → Pertpy**. The app uses uv to run Pertpy 1.5.1 in a local Python 3.13 environment, with a separate optional JAX environment for scCODA.

- **Perturbation space** uses one point per experimental condition. Choose PseudobulkSpace, CentroidSpace or DistanceSpace, inspect nearest conditions, and download the coordinates and profiles. [Pertpy perturbation space](https://pertpy.scverse.org/en/1.5.0/tutorials/notebooks/perturbation_space.html)
- **Distance and similarity** provides distance ranking, bootstrap standard deviations, comparisons against a control and similarity matrices. [Distance](https://pertpy.scverse.org/en/1.5.0/api/tools/pertpy.tools.Distance.html), [DistanceTest](https://pertpy.scverse.org/en/1.5.0/api/tools/pertpy.tools.DistanceTest.html)
- **Cell perturbation latent space** projects cell-level signatures after subtracting the mean of global or matched controls. Select PCA, UMAP or LDA and save the coordinates to `obsm`. [Pertpy control-relative signatures](https://pertpy.scverse.org/en/1.5.0/api/tools/pertpy.tools.Mixscape.html)
- **Cell subgroup changes** shows subgroup counts and proportions. Select biological replicates to run independent or paired permutation tests, or run scCODA on independent samples. [scCODA](https://pertpy.scverse.org/en/1.5.0/api/tools/pertpy.tools.Sccoda.html)
