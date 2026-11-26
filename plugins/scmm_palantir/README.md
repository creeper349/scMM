# SCMM Palantir 插件

将包含本目录的 ZIP 上传至 SCMM 左侧“导入插件”，然后打开“降维、聚类与轨迹 → Palantir”。首次使用可在该页安装 Palantir 依赖。

选择输入表示和根细胞。终末细胞可手动选择，也可由 Palantir 推断。伪时间和熵写入 `obs`，扩散分量和命运概率写入 `obsm`。
完成轨迹计算后，可查看伪时间与熵的关系、在扩散图或其他嵌入上显示各终末命运的概率，并下载逐细胞结果。分支分析调用 Palantir 的分支筛选与连续趋势拟合，支持手选分支和质谱特征。可将分支成员写入 `obs` 与 `obsm`，并下载各分支的趋势数值。[Palantir 分支分析接口](https://palantir.readthedocs.io/en/latest/presults.html)
