# SCMM-GUI 0.4.0

## 更新内容

- 处理流程画布与参数区并排显示。各节点参数可随流程保存，目标 m/z 支持带括号的 `AND`、`OR` 和 `EXCEPT` 组合运算。细胞识别增加自适应或手动的参考峰高下限。
- 逐帧叠谱、EIC 提取和特征降噪可选并行。预置流程优先复用文件的质心峰表，需重算时仅对目标窗口附近的峰计算质心。第二页重算 TIC/EIC 时默认沿用第一节的特征 EIC 设置，也可选用其他方法。
- 注释页支持点击谱峰跳转特征，叠加谱与同位素解卷积结果可一并查看。可从注释表筛选前体离子、逐行设置电荷和采集时段，并按 Thermo 机型导出 PRM 靶离子清单及参数。Exploris 480 支持通过官方工具修改 tMS² 模板生成 `.meth`。
- 相关性图支持横纵轴边缘分布和密度参数。单特征趋势线覆盖所选参数的首尾。

Windows 可从完整包安装，也可使用适用于 0.2.0、0.3.0 或 0.3.0-fix 的补丁。 [升级说明](UPGRADE_TO_0.4.0.md)

## Changes

- Edit workflow node settings alongside the canvas. Save them with the workflow, combine m/z lists with nested `AND`, `OR`, and `EXCEPT`, and set a manual or adaptive minimum reference peak height.
- Optionally parallelize spectrum summing, EIC extraction, and feature denoising. Presets reuse stored centroid peaks where available. Fresh chromatogram previews inherit the feature EIC settings and allow overrides.
- Jump from a spectrum peak to its annotation feature and inspect isotope deconvolution. Select precursor ions and export instrument-specific Thermo PRM target lists and acquisition settings. Exploris 480 can generate a `.meth` from a tMS² template through the Thermo tool.
- Adjust marginal distributions and density settings in correlation plots. Single-feature trend plots cover the full selected parameter range.

The Windows source distribution includes setup and launch scripts. Upgrade packages are available for 0.2.0, 0.3.0, and 0.3.0-fix. [Upgrade instructions](UPGRADE_TO_0.4.0.md)
