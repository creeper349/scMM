import argparse
import json
from pathlib import Path

import pandas as pd

from .analysis import render_quality_report
from .file.data import CyESIData
from .util.peak import DEFAULT_REFERENCE_NOISE_FLOOR


def _metadata_table(path):
    if path is None:
        return None
    table = pd.read_csv(path)
    if "source_file" not in table:
        raise ValueError("metadata CSV must contain a source_file column")
    return {
        str(row["source_file"]): {
            key: value
            for key, value in row.items()
            if key != "source_file" and pd.notna(value)
        }
        for _, row in table.iterrows()
    }


def _process(args):
    source = Path(args.input)
    kwargs = {
        "reference_mz": args.reference_mz,
        "reference_mode": args.reference_mode,
        "frame_metadata": args.frame_metadata,
        "metadata_by_file": _metadata_table(args.metadata),
        "ppm_tol": args.ppm,
        "cell_signal_threshold": args.cell_threshold,
        "feature_snr_threshold": args.feature_snr,
        "reference_snr_threshold": args.reference_snr,
        "reference_noise_floor": args.reference_noise_floor,
        "exclude_ms2": not args.include_ms2,
        "parallel_workers": args.workers,
        "show_progress": not args.quiet,
        "msconvert_path": args.msconvert,
    }
    if args.lockmass_mz or args.lockmass_positive or args.lockmass_negative:
        kwargs["lockmass"] = dict(mz=args.lockmass_mz, positive_mz=args.lockmass_positive,
                                  negative_mz=args.lockmass_negative, search_ppm=args.lockmass_ppm,
                                  min_hits=args.lockmass_min_hits, min_intensity=args.lockmass_min_intensity,
                                  agreement_ppm=args.lockmass_agreement_ppm)
    if source.is_dir():
        data = CyESIData.load_from_directory(
            source,
            feature_strategy=args.feature_strategy,
            feature_merge_ppm=args.feature_merge_ppm,
            **kwargs,
        )
    else:
        data = CyESIData.load_from_file(source, **kwargs)
    output = data.save(args.output)
    print(output)
    return 0


def _qc(args):
    data = CyESIData.read(args.input)
    output = render_quality_report(data, args.output)
    print(output)
    return 0


def _export(args):
    data = CyESIData.read(args.input)
    output = data.export_csv(args.output)
    print(output)
    return 0


def _inspect(args):
    data = CyESIData.read(args.input)
    summary = {
        "cells": data.n_obs,
        "features": data.n_vars,
        "sources": sorted(data.obs.get("source_file", pd.Series(dtype=str)).astype(str).unique()),
        "obs_columns": data.obs.columns.tolist(),
        "var_columns": data.var.columns.tolist(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="scmm",
        description="CyESI single-cell mass-spectrometry processing",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    process = subparsers.add_parser("process", help="process mzML/mzXML/vendor RAW data")
    process.add_argument("input", help="input file or directory")
    process.add_argument("output", help="output H5AD file")
    process.add_argument(
        "--reference-mz",
        nargs="+",
        type=float,
        required=True,
        help="one or more reference m/z values",
    )
    process.add_argument(
        "--reference-mode",
        choices=["union", "intersection"],
        default="union",
    )
    process.add_argument("--ppm", type=float, default=10.0)
    process.add_argument("--lockmass-mz", type=float, nargs="+", default=[], help="background lock m/z for all MS1 scans")
    process.add_argument("--lockmass-positive", type=float, nargs="+", default=[], help="positive-mode lock m/z")
    process.add_argument("--lockmass-negative", type=float, nargs="+", default=[], help="negative-mode lock m/z")
    process.add_argument("--lockmass-ppm", type=float, default=20.0, help="search half-width in ppm")
    process.add_argument("--lockmass-agreement-ppm", type=float, default=3.0, help="maximum spread among agreeing locks")
    process.add_argument("--lockmass-min-hits", type=int, default=1)
    process.add_argument("--lockmass-min-intensity", type=float, default=0.0)
    process.add_argument("--cell-threshold", type=float, default=5.0)
    process.add_argument("--feature-snr", type=float, default=3.0)
    process.add_argument("--workers", type=int, default=1,
                         help="parallel extraction workers (1: serial, 0: all available logical CPUs)")
    process.add_argument("--include-ms2", action="store_true", help="include MS2 frames alongside MS1 in processing")
    process.add_argument("--reference-snr", type=float, help="reference peak SNR; defaults to --feature-snr")
    process.add_argument("--reference-noise-floor", type=float, default=DEFAULT_REFERENCE_NOISE_FLOOR,
                         help="reference intensity denominator for zero baselines or unavailable noise")
    process.add_argument(
        "--feature-strategy",
        choices=["shared", "independent"],
        default="shared",
        help="shared summed axis or independent per-file peak picking",
    )
    process.add_argument("--feature-merge-ppm", type=float, default=10.0)
    process.add_argument(
        "--msconvert",
        help="legacy compatibility option; Thermo RAW files use direct RawFileReader access",
    )
    process.add_argument(
        "--frame-metadata",
        nargs="*",
        default=[],
        choices=["frame_id", "rt", "acquisition_timestamp", "acquisition_time"],
    )
    process.add_argument(
        "--metadata",
        help="CSV with source_file plus experiment metadata columns",
    )
    process.add_argument("--quiet", action="store_true")
    process.set_defaults(func=_process)

    qc = subparsers.add_parser("qc", help="create a PDF quality report")
    qc.add_argument("input", help="input H5AD file")
    qc.add_argument("output", help="output PDF file")
    qc.set_defaults(func=_qc)

    export = subparsers.add_parser("export", help="export X/obs/var CSV files")
    export.add_argument("input", help="input H5AD file")
    export.add_argument("output", help="output directory")
    export.set_defaults(func=_export)

    inspect = subparsers.add_parser("inspect", help="show dataset summary")
    inspect.add_argument("input", help="input H5AD file")
    inspect.set_defaults(func=_inspect)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
