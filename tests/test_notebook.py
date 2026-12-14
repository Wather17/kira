import json
from pathlib import Path


NOTEBOOK_PATH = Path(__file__).parents[1] / "Kira_Manga_Pipeline.ipynb"
CONFIG_TITLE = "#@title ⚙️ Configurações do Pipeline do Kira"
BOOTSTRAP_MARKERS = ("apt-get", "KIRA_ROOT", "pip", "git")


def _config_cells():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    return [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code" and CONFIG_TITLE in "".join(cell.get("source", []))
    ]


def _bootstrap_cells():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cells = []
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if cell.get("cell_type") == "code" and all(marker in source for marker in BOOTSTRAP_MARKERS):
            cells.append(source)
    return cells


def test_notebook_has_one_canonical_pipeline_configuration():
    config_cells = _config_cells()

    assert len(config_cells) == 1
    source = config_cells[0]
    assert source.count("process_directory(") == 1
    for parameter in (
        "Manga_Input_Folder",
        "Kindle_Output_Folder",
        "RealESRGAN_Model",
        "GPU_Tile_Size",
        "Concurrent_Workers",
        "Grayscale_EInk",
        "Max_Dimension_Px",
        "Kindle_Device",
        "Output_Format",
        "Cropping_Mode",
        "Preserve_Margin",
        "Canvas_Mode",
        "Canvas_Top_Margin",
        "Canvas_Bottom_Margin",
        "Canvas_Left_Margin",
        "Canvas_Right_Margin",
        "Gamma_Correction",
        "Keep_Upscaled_CBZ",
        "Resume_Progress",
        "Create_Batch_Zip",
        "Auto_Merge_Mode",
        "Chapters_Per_Volume",
        "Allow_Estimated_Fallback",
        "Volume_Mapping_File",
        "Parallel_Volumes",
        "GPU_Concurrency",
        "Adaptive_VRAM_Governor",
        "VRAM_High_Watermark_Pct",
        "VRAM_Low_Watermark_Pct",
    ):
        assert parameter in source


def test_notebook_configuration_matches_cli_choices():
    source = _config_cells()[0]

    assert 'Kindle_Device = "K11"' in source
    assert '"KPW34"' in source
    assert '"KPW3"' in source
    assert 'Output_Format = "EPUB" #@param ["EPUB", "CBZ", "KFX"]' in source
    assert 'Cropping_Mode = 0 #@param [0, 1, 2]' in source
    assert "cropping=Cropping_Mode" in source
    assert "preserve_margin=Preserve_Margin" in source
    assert 'Canvas_Mode = "auto" #@param ["auto", "on", "off"]' in source
    assert 'enabled={"auto": None, "on": True, "off": False}[Canvas_Mode]' in source
    assert "Canvas_Top_Margin = 2.0" in source
    assert "Canvas_Bottom_Margin = 2.0" in source
    assert "AZW3" in source and "MOBI" in source
    assert "Confirm_Drive_Persistence = False" in source
    assert "GoogleDriveVerifier(credentials_path=" in source
    assert "Drive_Credentials_File" in source
    assert "Drive_Folder_ID" in source
    assert "remote_verifier.prepare()" in source
    assert "credenciais ADC explicitamente no runtime" in source
    assert "resume=Resume_Progress or Confirm_Drive_Persistence" in source
    assert "zip_batch=Create_Batch_Zip" in source
    assert 'Auto_Merge_Mode = "official" #@param ["official", "chunks", "off_chapters", "off_single"]' in source
    assert "auto_merge_mode=Auto_Merge_Mode" in source
    assert "chapters_per_volume=Chapters_Per_Volume" in source
    assert "allow_estimated_fallback=Allow_Estimated_Fallback" in source
    assert 'Parallel_Volumes = "auto" #@param ["auto", "1", "2", "3", "4"]' in source
    assert 'GPU_Concurrency = "auto" #@param ["auto", "1", "2", "3"]' in source
    assert 'Adaptive_VRAM_Governor = True #@param {type:"boolean"}' in source
    assert 'VRAM_High_Watermark_Pct = 80 #@param {type:"integer"}' in source
    assert 'VRAM_Low_Watermark_Pct = 60 #@param {type:"integer"}' in source
    assert "parallel_volumes=Parallel_Volumes" in source
    assert "gpu_concurrency=GPU_Concurrency" in source
    assert "adaptive_vram=Adaptive_VRAM_Governor" in source
    assert "vram_high_watermark=float(VRAM_High_Watermark_Pct)" in source
    assert "vram_low_watermark=float(VRAM_Low_Watermark_Pct)" in source
    assert "pipeline.last_failures" in source
    assert "raise RuntimeError" in source


def test_notebook_has_one_fail_fast_bootstrap_with_validation():
    bootstrap_cells = _bootstrap_cells()

    assert len(bootstrap_cells) == 1
    source = bootstrap_cells[0]
    assert "subprocess.run" in source
    assert "check=True" in source
    assert "pip\", \"check" in source
    assert "kira.pipeline" in source
    assert "kcc-c2e" in source
    assert "|| true" not in source


def test_runtime_dependencies_pin_python313_compatible_basicsr():
    expected = "basicsr @ git+https://github.com/Disty0/BasicSR.git@23c1fb6f5c559ef5ce7ad657f2fa56e41b121754"
    pyproject = (NOTEBOOK_PATH.parent / "pyproject.toml").read_text(encoding="utf-8")
    requirements = (NOTEBOOK_PATH.parent / "requirements.txt").read_text(encoding="utf-8")

    assert expected in pyproject
    assert expected in requirements


def test_bootstrap_repairs_colab_ipython_before_strict_dependency_check():
    source = _bootstrap_cells()[0]
    kcc_install = '"git+https://github.com/ciromattia/kcc.git"'
    jedi_install = '"jedi>=0.16"'
    pip_check = 'run_checked([sys.executable, "-m", "pip", "check"]'

    assert source.index(kcc_install) < source.index(jedi_install) < source.index(pip_check)
    assert '"Validar dependências Python"' in source


def test_notebook_exposes_smart_upscale_threshold():
    source = _config_cells()[0]
    assert 'Smart_Upscale_Min_Dim = 2000 #@param {type:"integer"}' in source
    assert "smart_upscale_min_dim=Smart_Upscale_Min_Dim" in source


def test_notebook_exposes_auto_levels_option():
    source = _config_cells()[0]
    assert 'Auto_Levels_EInk = False #@param {type:"boolean"}' in source
    assert "auto_levels=Auto_Levels_EInk" in source


def test_notebook_dry_run_branches_before_processing():
    source = _config_cells()[0]
    assert 'Dry_Run = False #@param {type:"boolean"}' in source
    assert 'Strict_Chapters = False #@param {type:"boolean"}' in source
    assert "strict_chapters=Strict_Chapters" in source
    assert "if Dry_Run:\n    plan = pipeline.plan_batch(" in source
    assert "else:\n    results = pipeline.process_directory(" in source


def test_notebook_exposes_epub_size_guard():
    source = _config_cells()[0]
    assert 'Size_Guard_Mode = "auto" #@param ["auto", "compress", "warn", "off"]' in source
    assert 'Max_EPUB_MB = 195 #@param {type:"number"}' in source
    assert "size_guard_mode=Size_Guard_Mode" in source
    assert "max_epub_mb=Max_EPUB_MB" in source


def test_notebook_writes_batch_report_and_displays_path():
    source = _config_cells()[0]
    assert 'Write_Batch_Report = True #@param {type:"boolean"}' in source
    assert "write_report=Write_Batch_Report" in source
    assert "if pipeline.last_report_path:" in source
