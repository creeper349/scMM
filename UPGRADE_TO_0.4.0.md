# 升级到 SCMM-GUI 0.4.0 · Upgrade to SCMM-GUI 0.4.0

| 已安装版本 · Installed release | 补丁 · Patch |
| --- | --- |
| 0.3.0-fix (`0.3.0.post1`) | `SCMM-GUI-0.4.0-patch-from-0.3.0-fix.zip` |
| 0.3.0 | `SCMM-GUI-0.4.0-patch-from-0.3.0.zip` |
| 0.2.0 | `SCMM-GUI-0.4.0-patch-from-0.2.0.zip` |

如果已安装初次发布的 0.4.0，可使用最新的 `patch-from-0.3.0-fix` 补丁更新程序。重新处理原始质谱文件后生成的 H5AD 会包含峰宽质控字段。

1. 关闭 SCMM 和启动终端。
2. 将对应的补丁 ZIP 完整解压到旧版的程序目录，使 `apply_patch_旧版本.cmd` 与 `start_scmm.cmd` 同级。
3. 双击 `apply_patch_旧版本.cmd`。补丁会备份旧程序和配置，并检查环境和依赖。安装缺少的依赖时需要联网。
4. 运行 `start_scmm.cmd`。若依赖检查中断，按终端所示修复后重新运行 `setup_scmm.cmd`。

旧版程序和自定义配置可在 `.scmm-update-backups` 找到。补丁复用现有环境并保留程序包目录之外的数据和结果。自定义默认值可从备份合并进新版 `scMM/config/defaults.json`。

1. Close SCMM and its launch terminal.
2. Extract the matching patch into the existing SCMM folder. Keep `apply_patch_<old-version>.cmd` beside `start_scmm.cmd`.
3. Run the patch CMD. It backs up the old program and configuration and checks the environment and dependencies. Downloads require internet access.
4. Run `start_scmm.cmd`. If dependency setup stops, address the reported error and run `setup_scmm.cmd` again.

Previous code and configuration are in `.scmm-update-backups`. The patch reuses the installed environment and retains datasets and results stored outside the Python package directory. Merge any custom defaults from the backup into the new `scMM/config/defaults.json` as needed.

Existing 0.4.0 installations can use the refreshed `patch-from-0.3.0-fix` package. Reprocess the source MS files to write the peak-width QC fields into an H5AD file.

[GitHub Releases](https://github.com/creeper349/scMM/releases/tag/v0.4.0) · [Windows installation guide](INSTALL_SCMM_GUI.md)
