"""Target lists and method settings for Thermo PRM / targeted MS2."""
from dataclasses import asdict, dataclass
from io import BytesIO, StringIO
import csv
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PRMInstrument:
    label: str
    resolutions: tuple[int, ...]
    precursor_range: tuple[float, float]
    isolation_max: float | None
    fragment_range: tuple[float, float]
    manual: str
    agc_targets: tuple[int, ...] = ()
    normalized_agc_range: tuple[float, float] | None = None

    @property
    def exploris(self):
        return self.isolation_max is not None

    @property
    def time_max(self):
        return 999. if self.exploris else 10000.

    @property
    def max_it(self):
        return 1000 if self.exploris else 3000

    @property
    def hcd_range(self):
        return (1., 200., 5) if self.exploris else (10., 200., 3)

    @property
    def offset_max(self):
        return 200. if self.exploris else 50.

    def isolation_limit(self, first_mass):
        # With an automatic first mass, use the lower end of the Q Exactive first-mass range.
        return self.isolation_max if self.exploris else 15 * (first_mass or self.fragment_range[0])


_HF_RESOLUTION = (15000, 30000, 45000, 60000, 120000, 240000)
_EXPLORIS_120_RESOLUTION = (15000, 22500, 30000, 45000, 60000, 90000, 120000)
_EXPLORIS_240_RESOLUTION = (11250, *_EXPLORIS_120_RESOLUTION, 180000, 240000)
_EXPLORIS_480_RESOLUTION = (7500, 11250, 15000, 22500, 30000, 45000, 60000, 75000, 90000,
                            120000, 180000, 240000, 480000)
_Q_EXACTIVE_PRM_AGC = (20000, 50000, 100000, 200000, 500000, 1000000, 3000000, 5000000)
_EXPLORIS_TMS2_AGC_RANGE = (.001, 3000.)
INSTRUMENTS = {
    "q_exactive": PRMInstrument("Q Exactive", (17500, 35000, 70000, 140000), (50., 6000.), None, (50., 2000.),
                                "https://docs.thermofisher.com/api/khub/documents/QtmEmu~HQyoXXB5ydG83pQ/content#page=70",
                                agc_targets=_Q_EXACTIVE_PRM_AGC),
    "q_exactive_hf": PRMInstrument("Q Exactive HF", _HF_RESOLUTION, (50., 6000.), None, (50., 2000.),
                                   "https://docs.thermofisher.com/api/khub/documents/LLccC1BK0nYcUelYycMFYw/content#page=71",
                                   agc_targets=_Q_EXACTIVE_PRM_AGC),
    "q_exactive_hfx": PRMInstrument("Q Exactive HF-X", _HF_RESOLUTION, (50., 6000.), None, (50., 2000.),
                                    "https://documents.thermofisher.com/TFS-Assets/CMD/manuals/man-bre0012262-q-exactive-hf-x-soft-manbre0012262-en.pdf#page=71",
                                    agc_targets=_Q_EXACTIVE_PRM_AGC),
    "exploris_120": PRMInstrument("Orbitrap Exploris 120", _EXPLORIS_120_RESOLUTION, (40., 2000.), 20., (40., 3000.),
                                  "https://docs.thermofisher.com/r/Orbitrap-Exploris-120-Software-Manual/2075558155v3en-US?contentId=w6wbSkTrMQkx0wSOG5aA~Q",
                                  normalized_agc_range=_EXPLORIS_TMS2_AGC_RANGE),
    "exploris_240": PRMInstrument("Orbitrap Exploris 240", _EXPLORIS_240_RESOLUTION, (40., 6000.), 2000., (40., 6000.),
                                  "https://docs.thermofisher.com/r/Orbitrap-Exploris-240-Software-Manual/2075558155v3en-US?contentId=X11Gj4fFG2qqDJUF3Tk1JQ",
                                  normalized_agc_range=_EXPLORIS_TMS2_AGC_RANGE),
    "exploris_480": PRMInstrument("Orbitrap Exploris 480", _EXPLORIS_480_RESOLUTION, (40., 6000.), 2000., (40., 6000.),
                                  "https://docs.thermofisher.com/r/Orbitrap-Exploris-480-Software-Manual/2075558155v3en-US",
                                  normalized_agc_range=_EXPLORIS_TMS2_AGC_RANGE),
}


@dataclass(frozen=True)
class PRMSettings:
    model: str
    polarity: str
    resolution: int
    agc: float | None
    max_it: int
    isolation: float
    isolation_offset: float
    hcd_mode: str
    hcd: tuple[float, ...]
    microscans: int
    spectrum_type: str
    runtime: float
    scheduled: bool
    first_mass: float | None = None
    last_mass: float | None = None

    @property
    def agc_mode(self):
        if INSTRUMENTS[self.model].normalized_agc_range is None:
            return "Absolute"
        return "Standard" if self.agc is None else "Custom"


def annotation_targets(table, isotope_flags=None, *, missing_msms=True, exclude_isotopes=True):
    """Use measured precursor m/z, with one selectable row per feature."""
    columns = ["feature_id", "observed_mz", "name", "has_msms", "accepted", "is_isotope"]
    rows = table.loc[table["match_level"].ne("filtered"), columns].copy()
    if isotope_flags is not None:
        current = rows["feature_id"].map(isotope_flags.astype(bool))
        rows["is_isotope"] = current.where(current.notna(), rows["is_isotope"]).astype(bool)
    rows["observed_mz"] = pd.to_numeric(rows["observed_mz"], errors="coerce")
    rows = rows[np.isfinite(rows["observed_mz"]) & rows["observed_mz"].gt(0)]
    rows["label"] = rows["name"].astype("string").fillna("").str.strip()
    targets = rows.groupby("feature_id", sort=False).agg(
        mz=("observed_mz", "first"), has_msms=("has_msms", "any"), isotope=("is_isotope", "any"))
    # Prefer the accepted names, with ranked candidates as the fallback.
    named = rows.loc[rows["label"].ne("")].sort_values("accepted", ascending=False, kind="stable")
    targets["name"] = named.drop_duplicates("feature_id").set_index("feature_id")["label"]
    targets["name"] = targets["name"].fillna("")
    if missing_msms:
        targets = targets.loc[~targets["has_msms"]]
    if exclude_isotopes:
        targets = targets.loc[~targets["isotope"]]
    return targets.reset_index().sort_values("mz", kind="stable", ignore_index=True)


def parse_collision_energy(text, instrument):
    low, high, count = instrument.hcd_range
    try:
        values = tuple(float(part.strip()) for part in text.replace("，", ",").split(","))
    except ValueError:
        values = ()
    if not 1 <= len(values) <= count or not all(low <= value <= high for value in values):
        raise ValueError(f"HCD 能量需在 {low:g}–{high:g} 之间，最多 {count} 级。")
    return values


def validate_method(settings, targets):
    instrument = INSTRUMENTS[settings.model]
    agc_range = instrument.normalized_agc_range
    if agc_range is None:
        agc_valid = settings.agc in instrument.agc_targets
    else:
        agc_valid = settings.agc is None or agc_range[0] <= settings.agc <= agc_range[1]
    rules = [
        (settings.resolution in instrument.resolutions, "分辨率超出此机型的可选范围。"),
        (1 <= settings.max_it <= instrument.max_it, "最大注入时间超出此机型的可选范围。"),
        (0.4 <= settings.isolation <= instrument.isolation_limit(settings.first_mass), "隔离窗口超出此机型的可选范围。"),
        (abs(settings.isolation_offset) <= instrument.offset_max, "隔离偏移超出此机型的可选范围。"),
        (1 <= settings.microscans <= 10, "微扫描次数须在 1–10 之间。"),
        (0.01 <= settings.runtime <= instrument.time_max, "方法总时长超出此机型的可选范围。"),
        (agc_valid, "AGC 靶值超出此机型的可选范围。"),
    ]
    low, high = instrument.fragment_range
    if settings.first_mass is not None:
        first_max = (2500. if instrument.exploris and settings.last_mass is None else high)
        rules.append((low <= settings.first_mass <= first_max, "碎片起始 m/z 超出此机型的可选范围。"))
    if settings.last_mass is not None:
        rules.append((instrument.exploris and settings.first_mass is not None and settings.first_mass < settings.last_mass <= high,
                      "碎片 m/z 范围超出此机型的可选范围。"))
    for valid, message in rules:
        if not valid:
            raise ValueError(message)
    parse_collision_energy(",".join(map(str, settings.hcd)), instrument)
    if targets.empty:
        raise ValueError("请选择至少一个采集离子。")
    low, high = instrument.precursor_range
    valid_mz = targets["mz"].between(low, high)
    if not valid_mz.all():
        ids = ", ".join(targets.loc[~valid_mz, "feature_id"].astype(str).head(5))
        raise ValueError(f"前体 m/z 超出此机型的可选范围：{ids}")
    charge = targets["charge"]
    if not (charge.between(0 if instrument.exploris else 1, 100) & charge.eq(charge.round())).all():
        raise ValueError("请检查所选离子的电荷数。")
    if settings.scheduled:
        start, stop = targets["start"], targets["stop"]
        # Values are written with four decimals; validate at that precision.
        if not (start.round(4).ge(0) & stop.round(4).le(round(settings.runtime, 4)) & stop.round(4).gt(start.round(4))).all():
            raise ValueError("每个离子的采集时间须满足 0 ≤ 开始 < 结束 ≤ 方法总时长。")


def _csv(columns, rows):
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(columns)
    writer.writerows(rows)
    return buffer.getvalue()


def _compound_label(ion):
    feature = " ".join(str(ion.feature_id).split())
    name = " ".join(ion.name.split())
    label = f"{feature} - {name}" if name else feature
    return "SCMM " + label if label.startswith(("=", "+", "-", "@")) else label


def _target_csv(settings, targets):
    instrument = INSTRUMENTS[settings.model]
    if instrument.exploris:
        columns = ["Compound", "Formula", "Adduct", "m/z", "z"]
        if settings.scheduled:
            columns.extend(["t start (min)", "t stop (min)"])
    else:
        # The Q Exactive isolation-list format used by Skyline and Thermo's import workflow.
        columns = ["Compound", "Mass [m/z]", "Formula [M]", "Species", "CS [z]", "Polarity",
                   "Start [min]", "End [min]", "NCE"]
    rows = []
    nce = f"{settings.hcd[0]:g}" if settings.hcd_mode == "Normalized" and len(settings.hcd) == 1 else ""
    for ion in targets.itertuples(index=False):
        name = _compound_label(ion)
        times = [f"{ion.start:.4f}", f"{ion.stop:.4f}"] if settings.scheduled else ["", ""]
        if instrument.exploris:
            row = [name, "", "", f"{ion.mz:.6f}", int(ion.charge)]
            rows.append(row + times if settings.scheduled else row)
        else:
            rows.append([name, f"{ion.mz:.5f}", "", "", int(ion.charge), settings.polarity, *times, nce])
    return _csv(columns, rows)


def export_prm(settings, targets):
    """Package the instrument import list and the parameters used to build the scan."""
    validate_method(settings, targets)
    instrument = INSTRUMENTS[settings.model]
    scan = "tMS2" if instrument.exploris else "PRM"
    parameters = asdict(settings)
    agc_unit = {"Absolute": "ions", "Standard": None, "Custom": "%"}[settings.agc_mode]
    parameters.update(instrument=instrument.label, scan=scan, agc_mode=settings.agc_mode, agc_unit=agc_unit,
                      isolation_unit="m/z", max_it_unit="ms", hcd_unit="NCE" if settings.hcd_mode == "Normalized"
                      else ("V" if instrument.exploris else "eV"), runtime_unit="min", manual=instrument.manual)
    timing = (f" Set Time Mode to {'Start/End Time' if settings.scheduled else 'Unscheduled'}." if instrument.exploris else "")
    agc_text = {"Absolute": "", "Standard": " Set AGC Target to Standard.",
                "Custom": " Set AGC Target to Custom and enter the normalized percentage."}[settings.agc_mode]
    steps = (f"1. Open a {scan} experiment for the selected instrument in Thermo Method Editor.\n"
             f"2. Apply the polarity, runtime and scan settings in acquisition_parameters.csv.{timing}{agc_text}\n"
             f"3. Import targets.csv into the {'tMS2 Mass List' if instrument.exploris else 'PRM Inclusion List'} and check the target count and settings.\n"
             "4. Save the instrument method (.meth) in Thermo Method Editor.\n")
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("targets.csv", _target_csv(settings, targets))
        archive.writestr("acquisition_parameters.csv", _csv(["Parameter", "Value"], (
            (key, ", ".join(map(str, value)) if isinstance(value, tuple) else value) for key, value in parameters.items())))
        archive.writestr("acquisition_parameters.json", json.dumps(parameters, indent=2))
        archive.writestr("README.txt", f"{instrument.label} | {scan}\n\n{steps}")
    return buffer.getvalue()


# The published Exploris 4.4 schema supplies enum names for these settings.
DIRECT_RESOLUTIONS = {7500: "R7d5K", 11250: "R11d25K", 15000: "R15K", 30000: "R30K",
                      45000: "R45K", 60000: "R60K", 90000: "R90K", 120000: "R120K",
                      180000: "R180K", 240000: "R240K", 480000: "R480K"}


def exploris_method_xml(settings, targets, experiment):
    validate_method(settings, targets)
    if settings.model != "exploris_480" or settings.resolution not in DIRECT_RESOLUTIONS:
        raise ValueError("此机型或分辨率使用 PRM 文件包导出。")
    root = ET.Element("MethodModifications", Version="1", Family="Merkur", Type="SL")
    modification = ET.SubElement(root, "Modification", Order="1")
    node = ET.SubElement(modification, "Experiment", ExperimentIndex=str(experiment))
    scan = ET.SubElement(node, "TMSnScan")
    for name, value in {
        "EnableMultiplexIons": "false", "OrbitrapResolution": DIRECT_RESOLUTIONS[settings.resolution],
        "MaxITTimeInMS": settings.max_it, "Microscans": settings.microscans,
        "CollisionEnergyType": settings.hcd_mode, "IsolationWindow": settings.isolation,
        "CollisionEnergies": ",".join(f"{value:g}" for value in settings.hcd),
    }.items():
        ET.SubElement(scan, name).text = str(value)
    masses = ET.SubElement(scan, "MassList", Append="false",
                           TimeMode="StartEndTime" if settings.scheduled else "Unscheduled")
    for ion in targets.itertuples(index=False):
        record = ET.SubElement(masses, "MassListRecord")
        ET.SubElement(record, "MOverZ").text = f"{ion.mz:.6f}"
        ET.SubElement(record, "Z").text = str(int(ion.charge))
        ET.SubElement(record, "CompoundName").text = _compound_label(ion)
        if settings.scheduled:
            ET.SubElement(record, "StartTime").text = f"{ion.start:.4f}"
            ET.SubElement(record, "EndTime").text = f"{ion.stop:.4f}"
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def build_exploris_method(template, settings, targets, experiment, software_version):
    """Apply a tMS2 edit using the installed Thermo command-line tool."""
    executable = shutil.which("XmlMethodChanger.exe")
    if executable is None:
        raise RuntimeError("请在分析电脑上安装 Thermo XmlMethodChanger，并将其目录加入 PATH。")
    xml = exploris_method_xml(settings, targets, experiment)
    with TemporaryDirectory(prefix="scmm_prm_") as directory:
        folder = Path(directory)
        source, changes, destination = (folder / name for name in ("template.meth", "changes.xml", "PRM.meth"))
        source.write_bytes(template)
        changes.write_bytes(xml)
        options = ["--model=OrbitrapExploris480"]
        if software_version:
            options.append(f"--version={software_version}")
        def run(*arguments):
            return subprocess.run([executable, *arguments, *options], capture_output=True, timeout=60, check=False)

        result = run("-i", str(source), "-m", str(changes), "-o", str(destination))
        if result.returncode or result.stderr or not destination.is_file() or not destination.stat().st_size:
            raise RuntimeError((result.stderr or result.stdout).decode(errors="replace").strip()
                               or "Thermo XmlMethodChanger 未生成方法文件。")
        validation = run("--validate", str(destination))
        if validation.returncode or b"No Validation Errors Detected" not in validation.stdout:
            raise RuntimeError((validation.stderr or validation.stdout).decode(errors="replace").strip()
                               or "Thermo 方法验证失败。")
        return destination.read_bytes()
