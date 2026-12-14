import ast
import json
import re
from pathlib import Path

from kira.converter import KINDLE_PROFILES, PROFILE_ALIASES


NOTEBOOK_PATH = Path(__file__).parents[1] / "Kira_Manga_Pipeline.ipynb"
CONFIG_TITLE = "#@title ⚙️ Configurações do Pipeline do Kira"
BOOTSTRAP_MARKERS = ("apt-get", "KIRA_ROOT", "pip", "git")


ALL_NOTEBOOK_PARAMETERS = (
    "Manga_Input_Folder",
    "Manga_Selection",
    "Kindle_Output_Folder",
    "Kindle_Device",
    "Output_Format",
    "Cropping_Mode",
    "Preserve_Margin",
    "Gamma_Correction",
    "Canvas_Mode",
    "Canvas_Top_Margin",
    "Canvas_Bottom_Margin",
    "Canvas_Left_Margin",
    "Canvas_Right_Margin",
    "RealESRGAN_Model",
    "Smart_Upscale_Min_Dim",
    "Max_Dimension_Px",
    "Auto_Levels_EInk",
    "Grayscale_EInk",
    "GPU_Tile_Size",
    "Concurrent_Workers",
    "Auto_Merge_Mode",
    "Chapters_Per_Volume",
    "Allow_Estimated_Fallback",
    "Volume_Mapping_File",
    "Dry_Run",
    "Strict_Chapters",
    "Resume_Progress",
    "Size_Guard_Mode",
    "Max_EPUB_MB",
    "Keep_Upscaled_CBZ",
    "Write_Batch_Report",
    "Create_Batch_Zip",
    "Parallel_Volumes",
    "GPU_Concurrency",
    "Adaptive_VRAM_Governor",
    "VRAM_High_Watermark_Pct",
    "VRAM_Low_Watermark_Pct",
)

EXPECTED_FORM_SECTIONS = (
    "#@markdown ### 1. Pastas no Google Drive (Essencial)",
    "#@markdown ### 2. Kindle e Formato de Saída (KCC)",
    "#@markdown ### 3. Canvas Fixo de Margens (K11 + EPUB)",
    "#@markdown ### 4. Upscale com IA (Real-ESRGAN) e Imagem",
    "#@markdown ### 5. Agrupamento em Volumes (Auto-Merge)",
    "#@markdown ### 6. Execução do Lote, Limite do Kindle e Retomada",
    "#@markdown ### 7. Performance: Paralelismo e Governador de VRAM (Avançado)",
)


def _load_notebook():
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _markdown_cells():
    notebook = _load_notebook()
    return [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "markdown"
    ]


def _config_cells():
    notebook = _load_notebook()
    return [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code" and CONFIG_TITLE in "".join(cell.get("source", []))
    ]


def _bootstrap_cells():
    notebook = _load_notebook()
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
    assert len(ALL_NOTEBOOK_PARAMETERS) == 37
    for parameter in ALL_NOTEBOOK_PARAMETERS:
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
    assert "resume=Resume_Progress" in source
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
    assert "if Dry_Run:\n    plan = pipeline.plan_batch(\n" in source
    assert 'selected_items=Manga_Selection' in source
    assert "Entradas exatas do lote" in source
    assert "else:\n    if Manga_Selection.strip():" in source
    assert "selected_items=Manga_Selection" in source


def test_notebook_exposes_exact_optional_manga_selection():
    source = _config_cells()[0]
    assert 'Manga_Selection = "" #@param' in source
    assert "lista JSON" in source
    assert "Vazio processa como antes" in source
    assert "pasta exclusiva e estável por runtime" in source


def test_notebook_dry_run_selects_exact_synthetic_title_on_cpu(tmp_path, capsys):
    from PIL import Image

    inputs = tmp_path / "inputs"
    for title in ("Alpha", "Alpha Plus"):
        folder = inputs / title
        folder.mkdir(parents=True)
        Image.new("RGB", (8, 8), "white").save(folder / "001.png")

    source = _config_cells()[0]
    source = source.replace(
        'Manga_Input_Folder = "MyDrive/Manga_Inputs"',
        f'Manga_Input_Folder = "{inputs}"',
    )
    source = source.replace('Manga_Selection = ""', 'Manga_Selection = \'["Alpha"]\'')
    source = source.replace(
        'Kindle_Output_Folder = "MyDrive/Kindle_Outputs"',
        f'Kindle_Output_Folder = "{tmp_path / "output"}"',
    )
    source = source.replace('Auto_Merge_Mode = "official"', 'Auto_Merge_Mode = "off_chapters"')
    source = source.replace('Dry_Run = False', 'Dry_Run = True')
    source = source.replace('pipeline = MangaPipeline(\n', 'pipeline = MangaPipeline(\n    device="cpu",\n')

    exec(compile(source, "Kira_Manga_Pipeline.ipynb#Passo3", "exec"), {})
    output = capsys.readouterr().out

    assert "Entradas exatas do lote: Alpha" in output
    assert "Alpha Plus" not in output
    assert not (tmp_path / "output").exists()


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


def test_notebook_code_cells_are_valid_nbformat4_and_python_ast():
    notebook = _load_notebook()
    assert notebook["nbformat"] == 4
    code_cells = [cell for cell in notebook["cells"] if cell.get("cell_type") == "code"]
    assert len(code_cells) == 3
    for cell in code_cells:
        ast.parse("".join(cell.get("source", [])))


def test_notebook_has_navigable_step_headings_and_collapsible_quick_guide():
    markdown_text = "\n\n".join(_markdown_cells())
    headings = ("Passo 1:", "Passo 2:", "Guia Rápido:", "Passo 3:")
    positions = [markdown_text.index(heading) for heading in headings]
    assert positions == sorted(positions)

    guide_cells = [cell for cell in _markdown_cells() if "Guia Rápido:" in cell]
    assert len(guide_cells) == 1
    guide = guide_cells[0]
    assert guide.count("<details>") >= 2
    assert guide.count("<details>") == guide.count("</details>")
    assert guide.count("<summary>") == guide.count("</summary>") == guide.count("<details>")
    # Colab Markdown parser requires blank lines around content inside <details>.
    assert "</summary>\n\n" in guide
    assert "\n\n</details>" in guide

    # Profile table must stay synchronized with kira.converter.
    for code, description in KINDLE_PROFILES.items():
        assert f"`{code}`" in guide
        assert description in guide
    for alias, target in PROFILE_ALIASES.items():
        assert f"`{alias}`" in guide
        assert f"`{target}`" in guide

    # Ready-to-use recipes covering default K11, dry-run, old scans, large batches, and Smart Upscale.
    for marker in (
        "Kindle_Device=\"K11\"",
        "Dry_Run=True",
        "Strict_Chapters=True",
        "Auto_Levels_EInk=True",
        "Grayscale_EInk=True",
        "Resume_Progress=True",
        "Size_Guard_Mode=\"auto\"",
        "Max_EPUB_MB=195",
        "200 MB",
        "Smart_Upscale_Min_Dim",
    ):
        assert marker in guide


def test_notebook_form_has_seven_sections_placeholders_and_inline_help():
    source = _config_cells()[0]
    lines = source.splitlines()

    assert lines[0] == f"{CONFIG_TITLE} {{ display-mode: \"form\" }}"

    section_positions = [source.index(section) for section in EXPECTED_FORM_SECTIONS]
    assert section_positions == sorted(section_positions)
    assert section_positions[-1] < source.index("from kira.canvas import CanvasConfig")

    # Batch/resume/size-guard options were moved out of Kindle/KCC (section 2) into section 6.
    section2_to_3 = source[section_positions[1]:section_positions[2]]
    section6_to_7 = source[section_positions[5]:section_positions[6]]
    for batch_param in (
        "Dry_Run",
        "Strict_Chapters",
        "Resume_Progress",
        "Size_Guard_Mode",
        "Max_EPUB_MB",
        "Keep_Upscaled_CBZ",
        "Write_Batch_Report",
        "Create_Batch_Zip",
    ):
        assert batch_param not in section2_to_3
        assert batch_param in section6_to_7

    assert 'Manga_Input_Folder = "MyDrive/Manga_Inputs" #@param {"type":"string", "placeholder":"ex: MyDrive/Manga_Inputs"}' in source
    assert 'Kindle_Output_Folder = "MyDrive/Kindle_Outputs" #@param {"type":"string", "placeholder":"ex: MyDrive/Kindle_Outputs"}' in source
    assert 'Volume_Mapping_File = "" #@param {"type":"string", "placeholder":"ex: MyDrive/mapeamento.json (opcional)"}' in source

    for line in lines:
        if "#@param {" in line:
            spec = line.split("#@param ", 1)[1].strip()
            if "placeholder" in spec or "," in spec:
                parsed = json.loads(spec)
                assert parsed["type"] == "string"
                assert parsed["placeholder"]

    coupled_second_params = {
        "Canvas_Bottom_Margin",
        "Canvas_Right_Margin",
        "VRAM_Low_Watermark_Pct",
    }
    param_pattern = re.compile(r"^([A-Za-z0-9_]+)\s*=.*#@param\b")
    found_params = []
    for idx, line in enumerate(lines):
        match = param_pattern.match(line)
        if not match:
            continue
        name = match.group(1)
        found_params.append(name)
        if name in coupled_second_params:
            assert idx >= 2
            assert lines[idx - 2].startswith("#@markdown ")
            assert not lines[idx - 2].startswith("#@markdown ### ")
        else:
            assert idx >= 1
            assert lines[idx - 1].startswith("#@markdown ")
            assert not lines[idx - 1].startswith("#@markdown ### ")

    assert tuple(found_params) == ALL_NOTEBOOK_PARAMETERS
