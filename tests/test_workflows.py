import pytest
from pathlib import Path

from scMM.file.data import CyESIData
from scMM.workflows import ProcessingConfig, parse_reference_mz, run_processing


def test_parse_reference_mz_and_config():
    assert parse_reference_mz("100.1, 200.2;300.3") == [100.1, 200.2, 300.3]
    assert parse_reference_mz("893.5417，\n874.7863；760.5 734.6") == [893.5417, 874.7863, 760.5, 734.6]
    config = ProcessingConfig("input", "output.h5ad", [100.1])
    assert config.feature_strategy == "shared"
    assert (config.mz_min, config.mz_max) == (100.0, 1000.0)


def test_parse_reference_mz_rejects_empty_input():
    with pytest.raises(ValueError):
        parse_reference_mz(" , ")


def test_processing_range_validation_happens_before_extraction(tmp_path):
    source = tmp_path / "input.mzML"
    source.touch()
    config = ProcessingConfig(
        str(source),
        str(tmp_path / "output.h5ad"),
        [50.0],
        mz_min=100.0,
        mz_max=500.0,
        create_qc=False,
    )
    with pytest.raises(ValueError, match="strictly inside"):
        run_processing(config)


def test_processing_range_rejects_reversed_limits(tmp_path):
    source = tmp_path / "input.mzML"
    source.touch()
    config = ProcessingConfig(
        str(source),
        str(tmp_path / "output.h5ad"),
        [200.0],
        mz_min=500.0,
        mz_max=100.0,
        create_qc=False,
    )
    with pytest.raises(ValueError, match="mz_min < mz_max"):
        run_processing(config)


def test_processing_range_is_forwarded_to_file_loader(tmp_path, monkeypatch):
    source = tmp_path / "input.mzML"
    source.touch()
    captured = {}

    class Result:
        n_obs = 2
        n_vars = 3

        def save(self, path):
            return Path(path)

    def fake_load(*args, **kwargs):
        captured.update(kwargs)
        return Result()

    monkeypatch.setattr(CyESIData, "load_from_file", fake_load)
    config = ProcessingConfig(
        str(source),
        str(tmp_path / "output.h5ad"),
        [200.0],
        mz_min=50.0,
        mz_max=1500.0,
        create_qc=False,
    )
    run_processing(config)
    assert captured["mz_range"] == (50.0, 1500.0)


def test_processing_passes_explicit_file_list_to_batch_loader(tmp_path, monkeypatch):
    captured = {}
    class Result:
        n_obs, n_vars = 2, 3
        def save(self, path):
            return Path(path)
    def load(paths, **kwargs):
        captured.update(paths=paths, **kwargs)
        return Result()
    monkeypatch.setattr(CyESIData, "load_from_directory", load)
    paths = [str(tmp_path / "a.mzML"), str(tmp_path / "b.raw")]
    run_processing(ProcessingConfig(paths, str(tmp_path / "out.h5ad"), [200.], create_qc=False))
    assert captured["paths"] == paths


def test_per_file_ranges_are_forwarded_and_saved_in_h5ad(tmp_path, monkeypatch):
    import numpy as np
    data = CyESIData(X=np.ones((2, 2)))
    captured = {}
    def load(paths, **kwargs):
        captured.update(kwargs)
        return data
    monkeypatch.setattr(CyESIData, "load_from_directory", load)
    source = str(tmp_path / "source.mzML")
    ranges = {source: {"frame_range": [2, 4]}}
    _, output, _ = run_processing(ProcessingConfig([source], str(tmp_path / "result.h5ad"), [200.],
                                                  file_ranges=ranges, create_qc=False))
    assert captured["file_ranges"] == ranges
    restored = CyESIData.read(output)
    table = restored.uns["processing"]["file_frame_ranges"]
    assert table.source_file.iloc[0] == source
    assert table.frame_start.iloc[0] == 2
