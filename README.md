# SCMM-GUI 0.4.0

A local web workbench for CyESI single-cell mass spectrometry, from scan-level signals to annotated cell-by-feature matrices and statistical analysis. The Python package is named `scMM`.

## Background

Cellular electrospray ionization mass spectrometry (CyESI-MS) measures metabolic signals from individual cells and provides a route to studying cellular metabolic heterogeneity. The method was introduced by Yao and colleagues in *Analytical Chemistry*. [CyESI method paper](https://doi.org/10.1021/acs.analchem.9b01419)

SCMM connects mass-spectral processing with cell-level analysis. It constructs an m/z feature axis from summed MS1 spectra, locates cell events using reference-ion extracted ion chromatograms, and extracts feature intensities for the detected cell frames. The original software workflow was reported in a study of continuous single-cell monitoring of microalgal oxidative-stress responses. Version 0.3.0 extends that workflow with an interactive browser interface, reversible filtering, compound annotation, and configurable visualization. [Original SCMM workflow paper](https://doi.org/10.1021/acs.analchem.6c04519)

![SCMM processing workflow](docs/images/workflow.png)

## Download and start

Download and extract the complete `SCMM-GUI-0.4.0.zip` folder. The distribution contains Python source, configuration files, documentation, and Windows setup and launch scripts. [Download SCMM-GUI 0.4.0](https://github.com/creeper349/scMM/releases/download/v0.4.0/SCMM-GUI-0.4.0.zip) · [SCMM website](https://scmm.org.cn/) · [Previous releases](https://github.com/creeper349/scMM/releases)

This update adds composable m/z operations, parallel peak processing, workflow-aligned TIC/EIC previews, and Thermo PRM export with instrument-specific AGC settings. See the [release notes](RELEASE_NOTES_0.4.0.md), [upgrade guide](UPGRADE_TO_0.4.0.md), and [language pack guide](docs/languages.md).

Existing installations can use a matching patch directly in the original software folder.

- [Patch from 0.3.0-fix](https://github.com/creeper349/scMM/releases/download/v0.4.0/SCMM-GUI-0.4.0-patch-from-0.3.0-fix.zip)
- [Patch from 0.3.0](https://github.com/creeper349/scMM/releases/download/v0.4.0/SCMM-GUI-0.4.0-patch-from-0.3.0.zip)
- [Patch from 0.2.0](https://github.com/creeper349/scMM/releases/download/v0.4.0/SCMM-GUI-0.4.0-patch-from-0.2.0.zip)

### Windows quick start

1. Extract the complete release. If Conda is missing, setup downloads official Miniconda and asks you to accept its license before installation.
2. Open the extracted `SCMM-GUI-0.4.0` folder and run `setup_scmm.cmd`.
3. Choose whether to install the optional Thermo RAW reader when prompted. The installer presents the official reader license.
4. Run `start_scmm.cmd`. Open **http://127.0.0.1:8501** in the browser and keep the launch terminal running during analysis.

From PowerShell in the software folder, the same steps are available as commands.

```powershell
.\setup_scmm.cmd
.\start_scmm.cmd
```

The setup script creates or reuses `.scmm-env` and installs missing or incompatible dependencies. To use an existing Python 3.11 instead, run `setup_scmm.cmd --python "C:\Python311\python.exe"`. Error messages remain visible in the terminal. The read-only environment check is available with `setup_scmm.cmd --check`.

Thermo RAW access uses `pythonnet` and the official Thermo Fisher Scientific RawFileReader assemblies. On Windows, the supplied Net471 assemblies require .NET Framework 4.7.1 or later. mzML and mzXML inputs are read through pyOpenMS.

See the [Windows installation guide](INSTALL_SCMM_GUI.md) and the [bilingual setup and usage guide](WINDOWS_SETUP_AND_USAGE_BILINGUAL.md) for installation, upgrades, optional components, and troubleshooting.

### 中文快速开始

首次使用时，完整解压发行包，依次运行 `setup_scmm.cmd` 和 `start_scmm.cmd`。配置脚本复用已有环境并补齐缺失依赖，缺少 Conda 时自动下载官方 Miniconda，经用户确认许可条款后安装。Thermo RAW 读取组件在用户选择安装后配置。浏览器访问 `http://127.0.0.1:8501`。

已经安装过 SCMM 的电脑，可先备份分析结果和自定义参数，将新版本源码更新到原软件目录，保留 `.scmm-env`，再运行一次 `setup_scmm.cmd` 和 `start_scmm.cmd`。自定义默认参数位于 `scMM/config/defaults.json`，更新后可按需合并到新配置中。详细步骤见[安装与更新说明](INSTALL_SCMM_GUI.md)。

## Analysis workflow

在“按质谱文件赋予实验标签”中，可勾选参与后续分析的源文件。选择保存在 H5AD 中，重新应用全部文件即可恢复。
在“降维、聚类与轨迹 → 聚类评估”中，先用“当前聚类诊断”查看各簇的细胞数、轮廓系数分布和重抽样恢复度。选择已知细胞类型等参考标签后，还可查看每个簇的类别组成，判断哪些类别容易混合或被拆开。

“参数比较与建议”可在相同细胞上逐个试验聚类数、图分辨率或邻居数，以及 DBSCAN 的 `eps` 或 `min_samples`。例如，可固定邻居数，比较多个 Leiden 分辨率，再按最低细胞覆盖率与优先指标选值。页面显示与当前参数的差值和各指标的变化曲线。可将比较表下载为 CSV，也可把任一候选的细胞标签写入新的 `obs` 列。

数据导入默认使用「先找细胞，再提特征」。该流程先用参考离子 EIC 定位细胞，再叠加通过判定的细胞帧、提取候选 m/z 并定量。可从「模板与方法文件」切换内置流程，也可在流程图中添加节点和连线。所有内置流程的 EIC 节点默认使用「每个目标取最近质心」，并启用「复用文件中的质心峰表」。两种质心匹配规则都可以复用峰表。需要从 Profile 重算质心时，EIC 统一对可能命中目标 m/z 窗口的峰做定向计算。

「逐文件寻峰，取候选 m/z 并集」先独立寻峰，再按 ppm 合并质量轴并用这条轴对各文件定量。需要让每个文件沿用各自的候选质量轴时，使用「逐文件寻峰与定量，再合并结果」。

在画布上添加「导入叠加谱」并连接「提取候选 m/z」，或添加「导入 m/z 清单」并直接连接「提取 EIC」的目标 m/z 输入。选中导入节点可上传 CSV、TSV 或 TXT；叠加谱应有 m/z 和强度两列，清单每行一个 m/z。完成提峰后，可以下载各叠加谱、候选或最终特征清单，以及流程生成的候选 m/z 并集。

「并行提峰」默认关闭。开启后可以指定并发数或使用全部逻辑处理器。逐帧叠谱、EIC 提取和逐特征块降噪可使用多个线程，处理文件和流程节点仍按顺序进行。

点击流程图上的节点，在下方修改该节点的参数。参考离子 EIC 和特征 EIC 可以分别选择窗口提取、质心匹配或 Profile 线性插值。「保存流程」将节点、连线、布局和各节点的参数保存为 `.scmm-workflow.json`，「保存参数」将各节点参数单独保存为 `.scmm-params.json`。通过「加载配置」可直接打开两种文件。换批次时在数据导入页选择质谱文件，并为导入节点选择相应的谱图或清单。H5AD 的 `uns["processing_workflow"]` 保留本次流程和生效参数。

可在左侧“导入插件”加载可信 ZIP 插件包。Palantir 作为独立插件提供，导入后出现在“降维、聚类与轨迹”中。插件扩展入口和示例见 [SCMM 插件指南](docs/plugins.md)。

### 趋势、批次校正与预测

**趋势分析。** 在“统计与监督学习 → 趋势分析”中选择伪时序、采集时间或浓度列。散点、六边形密度图和等高线图都叠加分箱趋势。每个趋势簇左侧显示成员曲线和中位趋势，右侧显示手选特征的热图。簇号可写入 `var`，两类交互图均可通过“图片导出”使用 Matplotlib 重绘。层次聚类、Leiden 和 Louvain 支持相关、余弦、欧氏和曼哈顿距离，K-means 使用欧氏距离。

**批次校正。** “预处理与质量控制”支持按批次对齐位置及尺度、线性模型去批次和 ComBat。后两种方法可指定需保留的协变量。校正作用于当前有效细胞和特征，输出写入新 layer，其他位置沿用输入层。已有同名层时自动追加编号。插件可注册新的校正方法。

**分类与预测。** 可按细胞分层抽样，或按文件、供体等 obs 字段整组划分。整组模式在交叉验证中也保持组间隔离。启用网格搜索后，验证折内再调参，并在全部训练数据上选择最终参数。可选留出独立测试集，或使用折外预测评估分类表现。提供每折评分、划分清单、模型系数或重要性，以及带 Matplotlib 重绘入口的 SHAP 交互图。SHAP 依赖图可用另一特征的值着色。

在“模型解释与保存”中下载拟合后的 `.skops` 文件。在“加载模型与预测”中可将它应用于当前数据或外部 H5AD，使用与训练等价的预处理和输入层。支持按特征 ID 对齐，或用明确的 ppm 容差对齐 m/z。预测表包含类别及各类概率。已有校正、插补或特征选择若依赖样本总体，在独立预测实验中应基于训练样本确定这些步骤。

**Pertpy。** 从左侧导入插件可使用扰动空间、距离与相似性、细胞扰动潜空间和亚群组成变化分析。细胞潜空间可以写入 `obsm`。亚群占比可按样本或供体检验，并可使用 scCODA。首次运行会在本机配置独立的 Python 环境。[SCMM-Pertpy.zip](plugins/SCMM-Pertpy.zip) · [插件使用说明](plugins/scmm_pertpy/README.md)

### Import MS data and detect cells

- Read **mzML**, **mzXML**, or **Thermo RAW**, or reopen a processed **H5AD** dataset.
- Process a single file or a batch using the workflow canvas. Sum spectra across files before peak picking, merge candidate lists into one axis before quantification, or quantify each file on its own axis and merge the results. The cell-first template derives candidate peaks from confirmed cell frames and uses the full eligible frame range to estimate background noise.
- Use **Save workflow** to save the graph and settings as JSON, or **Save parameters** to save settings for application to an existing graph. Open either file with **Load configuration**. Select the current batch and any external spectrum or m/z list after loading.
- Set the m/z range, instrument resolution, resampling density, reference ions, baseline windows, and signal thresholds.
- Peak extraction runs serially by default. **Parallel peak extraction** runs spectrum summing, EIC extraction, and feature denoising with a selected number of workers or all logical CPUs. In the CLI, use `--workers N` or `--workers 0` for all logical CPUs.
- Combine several reference ions by union or intersection. Reference-ion matching uses the specified ppm tolerance. A confirming reference peak must pass both the baseline ratio and the reference SNR threshold. The reference threshold follows the feature SNR threshold unless set separately. The reference noise floor is used for zero baselines and unavailable reference noise estimates. Review low-confidence candidates in the EIC and manage their inclusion using the `cell_keep_reference_snr` label.
- For per-frame internal calibration, enable **lock mass correction** on the **Eligible MS frames** node and enter the theoretical m/z of stable background ions. The default search half-width is 20 ppm. Common locks apply to every scan polarity, and positive/negative lists apply to their corresponding MS1 scans. The median of agreeing lock shifts corrects both spectrum summing and frame alignment. Frames with insufficient or conflicting locks retain their acquired mass axis. The preview page shows per-file coverage, hit rates and drift, saved in `uns["lockmass"]`.
- Preserve `source_file` and the original zero-based `frame_id` for each cell. MS1 supplies the cell-by-feature matrix by default. Clear **Exclude MS2 scans** to include MS2 in spectrum summing and cell extraction. The resulting `obs["ms_level"]` records the original scan level.

### Inspect signals and perform quality control

Inspect TIC, EIC, MS1 spectra, cell-extraction previews, summed spectra, and retained features. EIC views can overlay the detected cell frames for the selected source file.

The **TIC / EIC** and **Cell extraction preview** tabs automatically show up to 20 minutes of the first processed file. The TIC sums the original MS1 intensities. The cell extraction preview shows the aligned EIC, with shading for detected cell windows and crosses for cell frames. Select a feature or use an annotation field in `var` to label the traces. New results store the excerpt in `uns["eic_preview"]` for offline use when the H5AD is reopened.

Open **Lock Mass QC** on the preview page after extraction with lock mass enabled. The tab shows calibration coverage for each file, the selected file's drift and applied shift, and the distribution of errors before and after correction for matched lock ions in the same calibrated frames. Expand **Calibration details** for lock-ion hit counts and rates. All plots use the saved H5AD records and can be exported as SVG or PNG.

Quality control includes detected-feature counts, original total intensities, per-file distributions, and pseudobulk comparisons. Cell and feature filters use reversible keep flags, with `1` for retained and `0` for ignored. Two-dimensional gating supports embedding coordinates, numeric cell metadata, feature intensities, and density colouring.

Newly processed datasets report `cell_peak_fwhm_s`, the median of the measurable per-reference baseline-corrected EIC widths at half maximum. The `reference_peak_fwhm_s_<label>` columns hold the individual widths. `cell_window_frames` counts scans inside the detection window and `cell_window_duration_s` uses the acquisition times at its scan bin edges. A peak width without two observed half-height crossings is recorded as missing.

Set the X and Y gate axes independently to linear or logarithmic scale. Apply an inclusive value range to a numeric `obs` field or an intensity feature to create an enabled, reversible cell filter. Under **Feature engineering**, choose inputs, enter a formula such as `v1/v2 * sqrt(v3)`, and save the result to `obs`. Undefined values are stored as missing. For supervised learning, select a subset of spectral features and optionally add numeric or categorical `obs` fields. Prediction data must contain the selected `obs` fields.

![Quality-control distributions](docs/images/quality-control.png)

*Quality-control interface example from the SCMM usage guide.*

### Preprocess, embed, cluster, and order cells

Normalization, standardization, and imputation are available from the GUI. Matrix layers preserve alternative processing results, and the sidebar selects the layer used for subsequent calculations.

| Analysis | Available methods and outputs |
| --- | --- |
| Normalization and transformation | Total intensity, maximum, quantile, PQN, z-score, log, and min–max |
| Imputation | Configurable methods including KNN and constant filling |
| Dimensionality reduction | PCA, UMAP, t-SNE, Isomap, and LLE |
| Clustering | KMeans, hierarchical, DBSCAN, Leiden, and Louvain, with labels written to `obs` |
| Trajectory analysis | Diffusion pseudotime, kNN graph geodesic, PCA pseudotime, and PAGA-like cluster-graph pseudotime |
| Embedding visualization | Colour by `obs` metadata or feature intensity, with configurable cmap and continuous colour scales |

Pseudotime values are stored in `obs`; diffusion components are stored in `obsm["X_diffmap"]`. Other embeddings are stored under their corresponding `obsm` keys.

![Embedding visualization](docs/images/embedding.png)

*Embedding interface example from the SCMM usage guide. The GUI exposes the embedding, colour source, metadata key, and colour palette.*

### Identify and annotate compounds

- Run the built-in deisotope procedure with configurable isotope spacing, abundance, ppm tolerance, and regression criteria.
- In **Isotope identification**, deconvolve unresolved carbon-isotope overlap in double-bond series and merge the measured isotopic signal into its source feature. The correction uses the original intensity data and the selected resolving power. It writes a separate layer and reports the candidate pairs and cells limited by the observed intensity.
- Match multiple MS1 databases and MS/MS libraries, with acquisition polarity and adduct selection.
- Collect precursor-matched MS2 scans from multiple DDA or PRM acquisitions in RAW, mzML, or mzXML format.
- Review candidate names, formulas, theoretical and observed m/z, ppm errors, isotope similarity, MS/MS similarity, and matched fragments in a dynamically loaded table.
- Compare measured and library MS/MS in a mirror-spectrum dialog.
- Select source MS files and sample cell frames to construct an annotation-supporting summed spectrum. Click a feature ID to locate its peak and associated isotope peaks.
- Accept individual candidates, all candidates, or the first candidate per feature. Use a field-mapping table to write selected annotation metrics to named `var` columns.
- Import CSV/Excel annotations by feature order, feature ID, var metadata, or ppm-based m/z matching. Select records and map several fields in one operation.

Regular lipids can be reported at sum-composition level. Candidate and representative-spectrum information remains available for review. See the [compound annotation guide](ANNOTATION_GUIDE.md) and [lipid nomenclature guide](LIPID_NOMENCLATURE.md) for formats, naming rules, scoring, and acceptance behaviour.

### Compare groups and build models

Untargeted differential analysis provides statistical tests, BH-FDR correction, FC, and up/down summaries. Targeted comparisons provide violin/box plots, optional individual points, configurable zero-value handling, and group-comparison tests.

The volcano plot uses continuous log2-FC colour and **−log10(FDR)** for both vertical position and point size. Choose a `var` field for labels, set label font size and count, or click points to toggle labels. Matplotlib export uses the current annotations and connects each label to its feature point.

Additional analyses include hierarchical heatmaps, WGCNA, regression with confidence intervals and permutation p-values, and supervised classification with LDA, PLS-DA, logistic regression, and random forests. Model evaluation includes cross-validation, R²/Q², ROC and precision–recall curves, calibration, and SHAP visualization. Optional SMOTE is fitted inside the training/CV pipeline.

Open **Statistics and supervised learning → WGCNA** to build a weighted network from the active layer and selected cells and features. Use cells or mean intensities grouped by an `obs` sample identifier, such as a file or donor. Inspect the soft-threshold diagnostics, dynamic tree cut and module tracks, topological overlap (TOM), eigengene and trait heatmaps, and hub feature networks. The feature table records module membership (`var["wgcna_module"]`), eigengene correlation (`var["wgcna_kME"]`), and within-module connectivity (`var["wgcna_kWithin"]`). Diagnostics, TOM and sample-level eigengenes are saved in `uns["wgcna"]`, with cell-level eigengenes also available in `obsm["X_wgcna"]` for cell-based networks.

Filter features by the values of a `var` field before previewing β or building the network. The dendrogram can focus on one module and show extra categorical or numeric color strips. The all-feature network keeps every feature in the fitted network, including nodes with no displayed edges. Both network views support node coloring by `var`. Select edges by TOM or absolute correlation, and map edge width and color independently. Signed correlation uses blue for negative values and red for positive values. The fitted Pearson or Spearman coefficients are stored in `uns["wgcna"]["correlation"]`. The **Correlation analysis** tab has separate sections for the correlation heatmap, pairwise association, and feature correlation distribution.

In **Clustering and embeddings → Trajectory**, infer an oriented minimum spanning tree of cluster medians in the selected representation. Set an optional maximum edge length to leave disconnected clusters unassigned. The branch key and its `_pseudotime` column are saved in `obs`. Click cells in sequence and add control points to draw an editable manual path. Both single-feature trends and trend clustering can use selected branch labels as a cell filter.

In **Differential features across groups**, choose an expression heatmap, a bubble plot, or a forest plot matrix. Bubble colors represent group means in the current layer and bubble area represents the positive raw-intensity detection fraction. Forest plot columns compare a selected group with the reference group, showing the difference of means and a Welch confidence interval. Use the independent sample identifier to aggregate replicate cells when applicable. [Welch interval reference](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/diffmean.htm)

Module–trait correlations are descriptive for cell-level networks. For pseudobulk networks, p-values and Benjamini–Hochberg FDR assume independent analysis units. Categorical traits use one-vs-rest comparisons with at least two analysis units on each side, and samples with mixed levels for that trait are omitted. See the [WGCNA reference](https://cran.r-project.org/web/packages/WGCNA/refman/WGCNA.html) and the [Python dynamic tree cut implementation](https://github.com/kylessmith/dynamicTreeCut).

Venn and UpSet plots compare feature or compound sets grouped by any selected `obs` key. For annotated-compound sets, select the `var` annotation column or accepted library candidates. Empty annotations and isotope features are filtered before counting. Grouped compound-class composition can be displayed as counts or percentages.

### Inspect and export results

The results page provides dynamically loaded cell-by-feature tables with optional frozen metadata headers. Save the dataset as H5AD and export tables or reports. Plot dialogs provide Matplotlib previews and PNG/SVG saving through a local file chooser. SVG exports preserve text objects.

![Results table](docs/images/results.png)

*Results interface example from the SCMM usage guide. Version 0.3.0 also provides dynamically loaded tables and selectable frozen metadata headers.*

## Data model

| AnnData field | Contents |
| --- | --- |
| `X` | Matrix selected for current analysis |
| `layers` | Raw intensities and alternative preprocessing results |
| `obs` | Cell metadata, source file, original frame ID, QC metrics, keep flags, clusters, and pseudotime |
| `var` | Feature m/z, keep flags, isotope assignments, and annotation fields |
| `obsm` | Cell embeddings and diffusion components |
| `uns` | Processing settings, source metadata, summed spectra, and annotation evidence |

## Python and command-line use

The source distribution also exposes the processing API and CLI.

```python
from scMM import CyESIData

data = CyESIData.load_from_file(
    r"D:\SCMM_DATA\example.mzML",
    reference_mz=[734.5929],
    mz_range=(100.0, 1000.0),
    ppm_tol=5.0,
)
data.save("results/example.h5ad")
data.export_csv("results/csv")
```

Replace the example path and reference ion with values appropriate for the acquisition.

```powershell
scmm process sample.mzML results/sample.h5ad --reference-mz 734.5929
scmm inspect results/sample.h5ad
scmm export results/sample.h5ad results/csv
```

For development, install the editable package and run the tests.

```powershell
python -m pip install -e ".[web,ml,dev]"
python -m pytest -q
```

## Citation

When using SCMM for research, cite the original software workflow and the CyESI method.

1. Qiao, Y.; Zhao, B.; Cheng, R.; Peng, Y.; Ma, X.; Zhang, S. Twelve-Hour Dynamic Monitoring of Microalgae Response to Oxidative Stress by Single-Cell Metabolomics Analysis. *Analytical Chemistry* **2026**, *98* (44), 31041–31051. [DOI 10.1021/acs.analchem.6c04519](https://doi.org/10.1021/acs.analchem.6c04519)
2. Yao, H.; Zhao, H.; Zhao, X.; Pan, X.; Feng, J.; Xu, F.; Zhang, S.; Zhang, X. Label-free Mass Cytometry for Unveiling Cellular Metabolic Heterogeneity. *Analytical Chemistry* **2019**, *91* (15), 9777–9783. [DOI 10.1021/acs.analchem.9b01419](https://doi.org/10.1021/acs.analchem.9b01419)

## Support

Report reproducible issues through the [GitHub issue tracker](https://github.com/creeper349/scMM/issues). Include the software version, input format, relevant settings, and the terminal traceback.
