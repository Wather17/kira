# 📖 Manual da Linha de Comando (CLI Reference)

O **Kira** oferece uma interface de terminal rica, colorida e totalmente interativa através do comando `kira`.

```
Usage: kira [OPTIONS] COMMAND [ARGS]...

  Kira - AI Manga Upscaling & Kindle Converter Pipeline.

Commands:
  process        Run end-to-end upscale & Kindle conversion pipeline.
  colab-run      Provision a remote Google Colab GPU instance and run...
  merge-volumes  Merge individual chapter CBZ files or folders into...
  colab-setup    Display environment verification & Google Drive mount...
  info           Display system info, CUDA status, and available models.
```

---

## 1. `kira process`
Executa o pipeline completo: extração, upscale com IA, divisão/metadados e conversão para Kindle.

### Sintaxe
```bash
kira process [OPÇÕES]
```

### Opções e Flags

| Flag / Parâmetro | Tipo | Padrão | Descrição |
| :--- | :--- | :--- | :--- |
| `-i, --input` **(Obrigatório)** | `TEXT` | — | Arquivo de entrada (`.cbz`, `.zip`, `.rar`) ou pasta contendo volumes/capítulos. |
| `-o, --output` **(Obrigatório)** | `TEXT` | — | Pasta de destino para os e-books gerados. |
| `-m, --model` | `CHOICE` | `RealESRGAN_x4plus_anime_6B` | Modelo de IA (`RealESRGAN_x4plus_anime_6B`, `realesr-animevideov3`, `RealESRGAN_x4plus`). |
| `-s, --scale` | `INT` | `4` | Fator de ampliação de escala do upscaler (2, 3 ou 4). |
| `-t, --tile` | `INT` | `400` | Tamanho do bloco para processamento por mosaicos (evita estouro de VRAM). `0` usa o preset recomendado da GPU detectada (`detect_gpu_profile()`). |
| `-p, --profile` | `CHOICE` | `K11` | Perfil do leitor Kindle (`K11` padrão, `KPW5`, `KO`, `KS`, `KV`, `KPW34`, `KPW`, `K34`, `K57`, `OTHER`). |
| `-f, --format` | `CHOICE` | `EPUB` | Formato do arquivo final (`EPUB`, `CBZ`, `KFX`). `AZW3`/`MOBI` são mapeados para EPUB com aviso (requisito do Send to Kindle). |
| `--half / --no-half` | `FLAG` | Auto | Forçar ou desativar inferência em FP16 (Half-Precision). |
| `--grayscale / --no-grayscale` | `FLAG` | `False` | Converter páginas para escala de cinza pura antes do upscale. |
| `--manga-style / --webtoon` | `FLAG` | `--manga-style` | Leitura da direita para a esquerda (Mangá) ou rolagem contínua (Webtoon). |
| `--gamma` | `FLOAT` | `1.0` | Correção gama de contraste para telas e-Ink (ex: 1.1 para tons mais escuros). |
| `--cropping` | `INT` | `0` | Modo de corte automático do KCC (`0` desabilitado — preserva a página original, `1` margens, `2` margens + número de página). |
| `--preserve-margin` | `INT` | `0` | Percentual de margem que o KCC preserva depois do crop. |
| `--canvas / --no-canvas` | `FLAG` | Automático | Ativo para EPUB/K11. Use `--no-canvas` para desligar. |
| `--canvas-top` / `--canvas-bottom` | `FLOAT` | `2.0` / `2.0` | Margens de segurança superior e inferior do canvas, em percentual. |
| `--canvas-left` / `--canvas-right` | `FLOAT` | `3.0` / `3.0` | Margens de segurança laterais do canvas, em percentual. |
| `--keep-extracted` | `FLAG` | `False` | Manter a pasta de imagens descompactadas após o término. |
| `--keep-cbz / --no-keep-cbz`| `FLAG` | `--keep-cbz` | Salvar uma cópia das imagens ampliadas em `.cbz` na pasta de saída. |
| `--auto-merge-mode` | `official \| chunks \| off_chapters \| off_single` | `official` | Política de agrupamento de capítulos/bundles (`official` falha explicitamente se gerar 0 volumes sem fallback). |
| `--volume-mapping` | `TEXT` | `None` | Caminho para arquivo JSON/YAML customizado de divisão de volumes. |
| `--chapters-per-volume` | `INT` | `0` | Capítulos por volume no modo `chunks` (ou como fallback no modo `official`). |
| `--allow-estimated-fallback / --no-estimated-fallback` | `FLAG` | `False` | Permite agrupamento estimado via metadados quando `official` não encontrar divisão. |
| `--resume / --no-resume` | `FLAG` | `--no-resume` | Persistir retomada por item/volume em `OUTPUT/.kira`; refaz integralmente a unidade interrompida. |
| `--zip-batch / --no-zip-batch` | `FLAG` | `--no-zip-batch` | Ao validar todos os volumes, criar um ZIP com um arquivo independente por volume. Implica retomada; uma falha no ZIP pode ser repetida sem reprocessar os volumes. Fallback CBZ em lote EPUB bloqueia o ZIP. |
| `--parallel-volumes` | `auto \| INT >= 1` | `1` | Número de volumes processados em paralelo (`auto` resolve conforme o perfil da GPU detectada). |
| `--gpu-concurrency` | `auto \| INT >= 1` | `auto` | Máximo de volumes rodando upscale na GPU simultaneamente (`auto` usa o perfil da GPU; `1` habilita overlap GPU×CPU puro). |
| `--adaptive-vram / --no-adaptive-vram` | `FLAG` | `--adaptive-vram` | Ativa o governador adaptativo de VRAM/RAM/disco para reduzir a concorrência sob pressão e retomar após cooldown. |
| `--vram-high-watermark` | `FLOAT` | `80.0` | Percentual de VRAM usada que dispara redução de slots concorrentes (`0 < low < high < 100`). |
| `--vram-low-watermark` | `FLOAT` | `60.0` | Percentual de VRAM usada abaixo do qual o governador retoma slots após cooldown. |

### Exemplos de Uso
```bash
# Processar volume único para Kindle Paperwhite 5
kira process -i "./mangas/Monster_Vol_01.cbz" -o "./kindle" -p KPW5 -f EPUB

# Processar pasta com vários volumes para Kindle Scribe em alta definição
kira process -i "./Manga_Inputs" -o "./Kindle_Outputs" -p KS -m RealESRGAN_x4plus_anime_6B --gamma 1.05

# Persistir progresso para retomar um lote na próxima sessão/runtime
kira process -i "./Manga_Inputs" -o "./Kindle_Outputs" --resume

# Criar ZIP final apenas depois que todos os livros do lote estiverem válidos
kira process -i "./Manga_Inputs" -o "./Kindle_Outputs" --zip-batch

# Usar o canvas automático do K11
kira process -i "./manga.cbz" -o "./kindle" -p K11 -f EPUB

# Agrupar pacote de capítulos em blocos fixos de 10 capítulos por volume
kira process -i "./pacote_capitulos.zip" -o "./kindle" --auto-merge-mode chunks --chapters-per-volume 10

# Processar capítulos individualmente ou concatenados em um livro único sem auto-merge
kira process -i "./pacote_capitulos.zip" -o "./kindle" --auto-merge-mode off_chapters
kira process -i "./pacote_capitulos.zip" -o "./kindle" --auto-merge-mode off_single

# Paralelismo híbrido automático conforme a GPU detectada (com governador adaptativo de VRAM)
kira process -i "./Manga_Inputs" -o "./Kindle_Outputs" --parallel-volumes auto --gpu-concurrency auto

# Overlap GPU×CPU puro (2 volumes em andamento, 1 na GPU e 1 em KCC/Canvas) com retomada segura
kira process -i "./Manga_Inputs" -o "./Kindle_Outputs" --parallel-volumes 2 --gpu-concurrency 1 --resume --zip-batch
```

Em HQ, o EPUB guarda imagens de `1608×2172` pixels e declara `1072×1448`
para exibição em retrato. O conteúdo é encaixado sem distorção, com
fundo detectado por página e margens independentes. O canvas exige o KCC.

---

## 2. `kira colab-run`
Aloca uma máquina virtual com GPU NVIDIA no Google Colab remotamente, monta o Google Drive, executa o pipeline e desliga a VM automaticamente ao terminar.

### Sintaxe
```bash
kira colab-run [OPÇÕES]
```

### Opções e Flags

| Flag / Parâmetro | Tipo | Padrão | Descrição |
| :--- | :--- | :--- | :--- |
| `-i, --input` **(Obrigatório)** | `TEXT` | — | Pasta/Arquivo de entrada no Google Drive (ex: `Manga_Inputs`). |
| `-o, --output` **(Obrigatório)** | `TEXT` | — | Pasta de saída no Google Drive (ex: `Kindle_Outputs`). |
| `--gpu` | `CHOICE` | `L4` | Tipo de acelerador GPU no Colab (`T4`, `L4`, `A100`). Padrão `L4` (24 GB VRAM, Colab Pro / Compute Units); use `--gpu T4` no tier gratuito. |
| `-m, --model` | `CHOICE` | `RealESRGAN_x4plus_anime_6B` | Modelo Real-ESRGAN a ser utilizado. |
| `-p, --profile` | `CHOICE` | `K11` | Perfil do Kindle. |
| `-f, --format` | `CHOICE` | `EPUB` | Formato de saída. |
| `--cropping` | `INT` | `0` | Modo de corte automático do KCC. |
| `--preserve-margin` | `INT` | `0` | Percentual de margem preservado pelo KCC. |
| `--canvas / --no-canvas` | `FLAG` | Automático | Ativo para EPUB/K11. Use `--no-canvas` para desligar. |
| `--canvas-top/bottom` | `FLOAT` | `2.0` / `2.0` | Margens verticais do canvas, em percentual. |
| `--canvas-left/right` | `FLOAT` | `3.0` / `3.0` | Margens laterais do canvas, em percentual. |
| `--session-name` | `TEXT` | `kira-gpu-worker` | Nome da sessão no Colab CLI. |
| `--auto-stop / --no-stop` | `FLAG` | `--auto-stop` | Liberar a VM e parar a GPU imediatamente ao finalizar o lote. |
| `--auto-merge-mode` | `official \| chunks \| off_chapters \| off_single` | `official` | Política de agrupamento de capítulos/bundles na execução remota. |
| `--volume-mapping` | `TEXT` | `None` | Caminho no Google Drive para JSON/YAML customizado de volumes. |
| `--chapters-per-volume` | `INT` | `0` | Capítulos por volume em `chunks` (ou fallback em `official`). |
| `--allow-estimated-fallback / --no-estimated-fallback` | `FLAG` | `False` | Permite estimativa via metadados quando a divisão oficial falhar. |
| `--resume / --no-resume` | `FLAG` | `--no-resume` | Guardar manifesto no destino do Drive e pular volumes concluídos ao repetir o comando. |
| `--zip-batch / --no-zip-batch` | `FLAG` | `--no-zip-batch` | Criar ZIP dos artefatos válidos após o lote completo; implica `--resume`. |
| `--parallel-volumes` | `auto \| INT >= 1` | `auto` | Volumes em paralelo na VM Colab (`auto` resolve conforme T4/L4/A100). |
| `--gpu-concurrency` | `auto \| INT >= 1` | `auto` | Slots simultâneos de upscale GPU (`auto` usa 1 na T4 e 2 na L4/A100). |
| `--adaptive-vram / --no-adaptive-vram` | `FLAG` | `--adaptive-vram` | Ativa o governador adaptativo de VRAM/RAM/disco na execução remota. |
| `--vram-high-watermark` / `--vram-low-watermark` | `FLOAT` | `80.0` / `60.0` | Limiares de histerese de VRAM (%) para throttling e retomada. |

### Exemplos de Uso
```bash
# Rodar na nuvem do Google Colab usando o padrão L4 (24 GB VRAM, Colab Pro / Compute Units)
kira colab-run -i "Manga_Inputs" -o "Kindle_Outputs"

# Rodar na nuvem do Google Colab usando GPU T4 gratuita
kira colab-run -i "Manga_Inputs" -o "Kindle_Outputs" --gpu T4

# Rodar em GPU A100 de alta performance
kira colab-run -i "Manga_Inputs/Vinland_Saga" -o "Kindle_Outputs" --gpu A100 -p KS

# Retomar volumes pelo manifesto no Drive e empacotar os livros separados
kira colab-run -i "Manga_Inputs" -o "Kindle_Outputs" --zip-batch
```

---

## 3. `kira merge-volumes`
Identifica capítulos avulsos, busca a divisão oficial nas editoras japonesas, baixa as capas oficiais em alta definição e gera os arquivos `.cbz` com metadados comerciais `ComicInfo.xml`.

### Sintaxe
```bash
kira merge-volumes [OPÇÕES]
```

### Opções e Flags

| Flag / Parâmetro | Tipo | Padrão | Descrição |
| :--- | :--- | :--- | :--- |
| `-i, --input` **(Obrigatório)** | `TEXT` | — | Pasta contendo os capítulos soltos (`.cbz`, `.zip` ou pastas). |
| `-o, --output` **(Obrigatório)** | `TEXT` | — | Pasta para salvar os volumes oficiais gerados. |
| `-t, --title` | `TEXT` | `None` | *(Opcional)* Título da obra. Se omitido, o Kira detecta automaticamente! |
| `-m, --mapping` | `TEXT` | `None` | *(Opcional)* Caminho para arquivo YAML/JSON com divisão customizada. |
| `--mode` | `official \| chunks` | `official` | Modo de agrupamento: divisão oficial (custom -> catálogo local -> online) ou blocos fixos (`chunks`). |
| `--chapters-per-volume` | `INT` | `0` | Capítulos por volume no modo `chunks` (ou como fallback no modo `official`). |
| `--allow-estimated-fallback / --no-estimated-fallback` | `FLAG` | `False` | Permite agrupamento estimado por `chapters / volumes` dos metadados quando a divisão oficial falhar. |

### Exemplos de Uso
```bash
# Detecção 100% automática do título e divisão oficial (catálogo local ou provedores online)
kira merge-volumes -i "./meus_capitulos_soltos" -o "./volumes_comerciais"

# Agrupar capítulos em blocos fixos de 10 capítulos por volume
kira merge-volumes -i "./capitulos" -o "./volumes" --mode chunks --chapters-per-volume 10

# Forçando um título específico com fallback estimado opt-in
kira merge-volumes -i "./capitulos" -o "./volumes" -t "Death Note" --allow-estimated-fallback
```

---

## 4. `kira info`
Exibe o status do hardware local, disponibilidade de CUDA, versões instaladas e tabela de modelos.

```bash
kira info
```

---

## 5. `kira colab-setup`
Instala as dependências em um notebook Google Colab: pacotes Python, o KCC oficial via `pip install git+https://github.com/ciromattia/kcc.git` e utilitários de sistema. Valida o exit code de cada passo e a versão do KCC ao final — falha com mensagem clara em vez de concluir silenciosamente.

```bash
kira colab-setup
```
