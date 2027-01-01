# 📖 Manual da Linha de Comando (CLI Reference)

O **Kira** oferece uma interface de terminal rica, colorida e totalmente interativa através do comando `kira`.

```
Usage: kira [OPTIONS] COMMAND [ARGS]...

  Kira - Manga Upscaling & Kindle Adaptation Pipeline.

Commands:
  process        Run end-to-end upscale & Kindle conversion pipeline.
  colab-run      Provision a remote Google Colab GPU instance and run...
  merge-volumes  Merge individual chapter CBZ files or folders into...
  audit          Audit an EPUB offline and write reproducible per-page evidence.
  colab-setup    Install required dependencies inside a Google Colab notebook...
  info           Display system info, CUDA status, and available models.
```

As opções globais são `kira --help` e `kira --version`. Use `kira <comando> --help` para ver a ajuda de cada comando.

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
| `-i, --input` **(Obrigatório)** | `TEXT` | — | Arquivo de entrada (`.cbz`, `.zip`, `.cbr`, `.rar`, `.pdf`) ou pasta contendo volumes/capítulos. |
| `-o, --output` **(Obrigatório)** | `TEXT` | — | Pasta de destino para os e-books gerados. |
| `-m, --model` | `CHOICE` | `RealESRGAN_x4plus_anime_6B` | Modelo de IA. `RealESRGAN_x4plus_anime_6B` é recomendado para uso misto e páginas coloridas; para scans antigos, combine-o com `--auto-levels`. Os pesos Real-ESRGAN são BSD-3-Clause. `MangaJaNai_2x_1600p` é especializado em mangá P&B digital (2x), CC BY-NC 4.0 — somente uso não comercial. |
| `--tile` | `INT` | `400` | Tamanho do bloco para processamento por mosaicos (evita estouro de VRAM). `0` usa o preset recomendado da GPU detectada (`detect_gpu_profile()`). |
| `-p, --profile` | `CHOICE` | `K11` | Perfil do leitor Kindle (`K11` padrão, `KPW5`, `KO`, `KS`, `KV`, `KPW34`, `KPW`, `K34`, `K57`, `OTHER`). Os aliases `KPW3` e `K345` são aceitos por compatibilidade. |
| `-f, --format` | `CHOICE` | `EPUB` | Formato do arquivo final (`EPUB`, `CBZ`, `KFX`). `AZW3`/`MOBI` são mapeados para EPUB com aviso (requisito do Send to Kindle). |
| `--grayscale / --color` | `FLAG` | `False` | Converte as páginas para tons de cinza depois do upscale. O padrão preserva a cor. |
| `--gamma` | `FLOAT` | `1.0` | Fator de correção de gama passado ao KCC. |
| `--cropping` | `INT` | `0` | Modo de corte automático do KCC (`0` desabilitado — preserva a página original, `1` margens, `2` margens + número de página). |
| `--preserve-margin` | `INT` | `0` | Percentual de margem que o KCC preserva depois do crop. |
| `--canvas / --no-canvas` | `FLAG` | Automático | Ativo para EPUB/K11. Use `--no-canvas` para desligar. |
| `--canvas-top` | `FLOAT` | `2.0` | Margem superior do canvas, em percentual. |
| `--canvas-bottom` | `FLOAT` | `2.0` | Margem inferior do canvas, em percentual. |
| `--canvas-left` | `FLOAT` | `3.0` | Margem esquerda do canvas, em percentual. |
| `--canvas-right` | `FLOAT` | `3.0` | Margem direita do canvas, em percentual. |
| `--device` | `TEXT` | `None` | Dispositivo do upscale (`cuda`, `cpu` ou `mps`). Sem a opção, a seleção é automática. |
| `--max-dim` | `INT` | `2400` | Tamanho máximo do lado mais longo de uma página ampliada, em pixels. |
| `--keep-cbz / --no-cbz` | `FLAG` | `True` | Guarda um CBZ intermediário com as imagens ampliadas quando o formato principal é outro. |
| `--auto-merge-mode` | `official \| chunks \| off_chapters \| off_single` | `official` | Política de agrupamento de capítulos/bundles (`official` falha explicitamente se gerar 0 volumes sem fallback). |
| `--volume-mapping` | `TEXT` | `None` | Caminho para arquivo JSON/YAML customizado de divisão de volumes. Em modo `official` com `--resume`, o arquivo informado na execução atual prevalece sobre o mapa salvo; o mapa salvo só é reutilizado no caminho automático (quando o lote anterior não usou `--volume-mapping`). Alterações que mudam os capítulos planejados de uma saída já existente geram conflito preservando o arquivo original. |
| `--chapters-per-volume` | `INT` | `0` | Capítulos por volume no modo `chunks` (ou como fallback no modo `official`). |
| `--allow-estimated-fallback / --no-estimated-fallback` | `FLAG` | `False` | Permite agrupamento estimado via metadados quando `official` não encontrar divisão. |
| `--size-guard-mode` | `CHOICE` | `auto` | Política de tamanho de EPUB: `auto`, `compress`, `warn` ou `off`. |
| `--max-epub-mb` | `FLOAT` | `195.0` | Orçamento de tamanho em MB decimais. Valores até zero desativam a guarda. |
| `--report / --no-report` | `FLAG` | `True` | Salva `batch_report.md` ao processar uma pasta em lote. |
| `--dry-run` | `FLAG` | `False` | Exibe o plano do lote, incluindo a origem do mapeamento e itens que a retomada pularia. |
| `--strict-chapters` | `FLAG` | `False` | Interrompe o merge ao detectar capítulos faltantes ou órfãos. |
| `--resume / --no-resume` | `FLAG` | `False` | Persistir retomada por item/volume em `OUTPUT/.kira`; refaz integralmente a unidade interrompida. |
| `--confirm-drive / --no-confirm-drive` | `FLAG` | `False` | Exigir confirmação independente pela API do Google Drive antes de concluir cada item. Implica `--resume`; instale `kira-manga[drive]` e use destino dentro de `MyDrive`. Forneça ADC explícita também no Colab. |
| `--drive-credentials` | `PATH` | `None` | Arquivo de credenciais ADC explícito; aceita OAuth de usuário, e service account somente com `--drive-folder-id`. Evita descoberta implícita. O arquivo nunca é transferido por `colab-run`. |
| `--drive-folder-id` | `TEXT` | `None` | ID da pasta que corresponde à primeira pasta sob o `MyDrive` montado; ancora a navegação na pasta explicitamente compartilhada. Com service account, é obrigatório. |
| `--zip-batch / --no-zip-batch` | `FLAG` | `False` | Ao validar todos os volumes, criar um ZIP com um arquivo independente por volume. Implica retomada; uma falha no ZIP pode ser repetida sem reprocessar os volumes. Fallback CBZ em lote EPUB bloqueia o ZIP. |
| `--parallel-volumes` | `auto \| INT >= 1` | `1` | Número de volumes processados em paralelo (`auto` resolve conforme o perfil da GPU detectada). |
| `--gpu-concurrency` | `auto \| INT >= 1` | `auto` | Máximo de volumes rodando upscale na GPU simultaneamente (`auto` usa o perfil da GPU; `1` habilita overlap GPU×CPU puro). |
| `--adaptive-vram / --no-adaptive-vram` | `FLAG` | `True` | Ativa o governador adaptativo de VRAM/RAM/disco para reduzir a concorrência sob pressão e retomar após cooldown. |
| `--vram-high-watermark` | `FLOAT` | `80.0` | Percentual de VRAM usada que dispara redução de slots concorrentes (`0 < low < high < 100`). |
| `--vram-low-watermark` | `FLOAT` | `60.0` | Percentual de VRAM usada abaixo do qual o governador retoma slots após cooldown. |
| `--auto-levels / --no-auto-levels` | `FLAG` | `False` | Clareia o papel e reforça o contraste de scans lavados. |
| `--smart-upscale-min-dim` | `INT` | `2000` | Pula o upscale em páginas com resolução suficiente. `0` força o upscale em todas as páginas. |
| `-w, --workers` | `INT` | `2` | Quantidade de workers para o upscale das páginas. |
| `-v, --verbose` | `FLAG` | `False` | Exibe logs adicionais, incluindo mensagens dos blocos do Real-ESRGAN. |

### Exemplos de Uso
```bash
# Processar volume único para Kindle Paperwhite 5
kira process -i "./mangas/Monster_Vol_01.cbz" -o "./kindle" -p KPW5 -f EPUB

# Processar pasta com vários volumes para Kindle Scribe em alta definição
kira process -i "./Manga_Inputs" -o "./Kindle_Outputs" -p KS -m RealESRGAN_x4plus_anime_6B --gamma 1.05

# Persistir progresso para retomar um lote na próxima sessão/runtime
kira process -i "./Manga_Inputs" -o "./Kindle_Outputs" --resume

# Só concluir cada volume depois de a API do Drive confirmar seus arquivos e o manifesto
kira process -i "MyDrive/Manga_Inputs" -o "MyDrive/Kindle_Outputs" --confirm-drive --parallel-volumes 2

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

O Smart Upscale usa o maior lado da página. Em páginas duplas em paisagem (largura maior que 1,2 vez a altura), usa a altura. Páginas puladas ainda passam pelo limite de dimensões e pela conversão para cinza, se ativa. Para retomar uma execução criada antes do Smart Upscale, use `--smart-upscale-min-dim 0` para manter a configuração daquele lote.

Para consultar o plano e verificar quais volumes concluídos seriam pulados, execute:

```bash
kira process -i "./capitulos" -o "./saida_kindle" --resume --dry-run
```

A tabela mostra os itens, a origem do mapeamento e a ação planejada. A saída do lote vem da execução normal. Na detecção automática, marcadores como `Story_Chapter_01` e `C01` indicam capítulos. Títulos como `Classic 01` continuam sendo processados como volumes independentes. No modo oficial, a auditoria sinaliza lacunas dentro da faixa local em volumes com capítulos presentes, além de arquivos sem associação. Ative `--strict-chapters` para tratar esses avisos como erro.

Para ajustar o limite de um EPUB, use `--size-guard-mode auto --max-epub-mb 195`. O modo `auto` recomprime JPEGs e divide o livro em partes quando necessário. Use `compress` para apenas recomprimir, `warn` para receber um aviso ou `off` para desativar. Ao retomar uma execução anterior à guarda de tamanho, use `--size-guard-mode off` para manter a configuração do lote antigo.

Se uma pasta de imagens e um arquivo tiverem o mesmo título de saída, como `Album` e `Album.cbz`, renomeie uma das entradas para processar os dois livros separadamente. O plano indica os nomes em conflito.

Ao concluir um lote, consulte `OUTPUT/batch_report.md` para ver os livros, partes, páginas puladas, avisos e falhas. O `--dry-run` exibe o plano no terminal. Use `--no-report` para desativar a escrita do relatório no processamento de uma pasta.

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
| `-m, --model` | `CHOICE` | `RealESRGAN_x4plus_anime_6B` | Modelo de upscale. O padrão Real-ESRGAN preserva cor (BSD-3-Clause); para scans antigos, use também `--auto-levels`. `MangaJaNai_2x_1600p` é P&B digital, escala 2x, CC BY-NC 4.0 (somente uso não comercial). |
| `-p, --profile` | `CHOICE` | `K11` | Perfil do Kindle. |
| `-f, --format` | `CHOICE` | `EPUB` | Formato de saída. |
| `--cropping` | `INT` | `0` | Modo de corte automático do KCC. |
| `--preserve-margin` | `INT` | `0` | Percentual de margem preservado pelo KCC. |
| `--canvas / --no-canvas` | `FLAG` | Automático | Ativo para EPUB/K11. Use `--no-canvas` para desligar. |
| `--canvas-top` | `FLOAT` | `2.0` | Margem superior do canvas, em percentual. |
| `--canvas-bottom` | `FLOAT` | `2.0` | Margem inferior do canvas, em percentual. |
| `--canvas-left` | `FLOAT` | `3.0` | Margem esquerda do canvas, em percentual. |
| `--canvas-right` | `FLOAT` | `3.0` | Margem direita do canvas, em percentual. |
| `--tile` | `INT` | `600` | Tamanho inicial do bloco do Real-ESRGAN na GPU remota. |
| `--auto-levels / --no-auto-levels` | `FLAG` | `False` | Clareia o papel e reforça o contraste de scans lavados. |
| `--smart-upscale-min-dim` | `INT` | `2000` | Pula o upscale em páginas com resolução suficiente. `0` força o upscale em todas as páginas. |
| `-w, --workers` | `INT` | `2` | Quantidade de workers para o upscale remoto. |
| `--session-name` | `TEXT` | `kira-remote` | Nome da sessão no Colab CLI. |
| `--auto-stop / --no-stop` | `FLAG` | `True` | Encerra a sessão ao final da execução. Use `--no-stop` para mantê-la aberta. |
| `--auto-merge-mode` | `official \| chunks \| off_chapters \| off_single` | `official` | Política de agrupamento de capítulos/bundles na execução remota. |
| `--volume-mapping` | `TEXT` | `None` | Caminho no Google Drive para JSON/YAML customizado de volumes. |
| `--chapters-per-volume` | `INT` | `0` | Capítulos por volume em `chunks` (ou fallback em `official`). |
| `--allow-estimated-fallback / --no-estimated-fallback` | `FLAG` | `False` | Permite estimativa via metadados quando a divisão oficial falhar. |
| `--size-guard-mode` | `CHOICE` | `auto` | Política de tamanho de EPUB: `auto`, `compress`, `warn` ou `off`. |
| `--max-epub-mb` | `FLOAT` | `195.0` | Orçamento de tamanho em MB decimais. Valores até zero desativam a guarda. |
| `--report / --no-report` | `FLAG` | `True` | Salva `batch_report.md` ao processar uma pasta em lote. |
| `--dry-run` | `FLAG` | `False` | Exibe o plano do lote, incluindo a origem do mapeamento e itens que a retomada pularia. |
| `--strict-chapters` | `FLAG` | `False` | Interrompe o merge ao detectar capítulos faltantes ou órfãos. |
| `--resume / --no-resume` | `FLAG` | `False` | Guardar manifesto no destino do Drive e pular volumes concluídos ao repetir o comando. |
| `--confirm-drive / --no-confirm-drive` | `FLAG` | `False` | Exigir confirmação pela API do Drive por volume antes de concluí-lo; implica retomada e instala as dependências de API na VM. Requer ADC explícita no runtime remoto. |
| `--drive-credentials` | `PATH` | `None` | Caminho para um ADC de usuário já presente no runtime Colab remoto; o runner encaminha o caminho e nunca transfere o arquivo. |
| `--drive-folder-id` | `TEXT` | `None` | ID da pasta de teste compartilhada com a identidade remota; deve corresponder à primeira pasta sob o `MyDrive` montado. |
| `--zip-batch / --no-zip-batch` | `FLAG` | `False` | Criar ZIP dos artefatos válidos após o lote completo; implica `--resume`. |
| `--parallel-volumes` | `auto \| INT >= 1` | `auto` | Volumes em paralelo na VM Colab (`auto` resolve conforme T4/L4/A100). |
| `--gpu-concurrency` | `auto \| INT >= 1` | `auto` | Slots simultâneos de upscale GPU (`auto` usa 1 na T4 e 2 na L4/A100). |
| `--adaptive-vram / --no-adaptive-vram` | `FLAG` | `True` | Ativa o governador adaptativo de VRAM/RAM/disco na execução remota. |
| `--vram-high-watermark` | `FLOAT` | `80.0` | Percentual de VRAM usada para throttling de concorrência. |
| `--vram-low-watermark` | `FLOAT` | `60.0` | Percentual de VRAM usada abaixo do qual o governador retoma slots após cooldown. |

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

# Confirmar arquivos e manifesto remotamente a cada volume; configure ADC no runtime Colab
kira colab-run -i "Manga_Inputs" -o "Kindle_Outputs" --confirm-drive --parallel-volumes 2
```

O modo estrito exige um arquivo ADC de usuário configurado explicitamente também no Colab; `drive.mount()` e a autenticação efêmera do Colab não são credenciais explícitas que o Kira possa distinguir com segurança. `kira colab-run` não transfere arquivos de credenciais: configure `GOOGLE_APPLICATION_CREDENTIALS` no runtime remoto por um canal de segredo aprovado e mantenha o arquivo somente no disco efêmero. Para `kira process`, use `--drive-credentials PATH` ou a mesma variável. Não coloque credenciais no notebook, repositório ou Drive montado. Para criar ADC local com escopos fora do Google Cloud, o Google exige configurar um OAuth Client ID e especificar `drive.readonly` em `gcloud auth application-default login`; veja a [documentação do Google Cloud](https://docs.cloud.google.com/docs/authentication/set-up-adc-local-dev-environment).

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
| `-i, --input` **(Obrigatório)** | `TEXT` | — | Pasta contendo os capítulos soltos (`.cbz`, `.zip`, `.cbr`, `.rar`, `.pdf` ou pastas). |
| `-o, --output` **(Obrigatório)** | `TEXT` | — | Pasta para salvar os volumes oficiais gerados. |
| `-t, --title` | `TEXT` | `None` | *(Opcional)* Título da obra. Se omitido, o Kira detecta automaticamente! |
| `-m, --mapping` | `TEXT` | `None` | *(Opcional)* Caminho para arquivo YAML/JSON com divisão customizada. |
| `--strict-chapters` | `FLAG` | `False` | Interrompe o merge ao detectar capítulos faltantes ou órfãos. |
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

## 4. `kira audit`

Inspeciona um EPUB local e grava evidências por página em `report.json`. Aceita uma origem opcional para comparação visual e pode salvar prévias em um navegador compatível.

| Flag / Parâmetro | Tipo | Padrão | Descrição |
| :--- | :--- | :--- | :--- |
| `--epub` **(Obrigatório)** | `PATH` | — | Arquivo EPUB a inspecionar. |
| `-o, --report` **(Obrigatório)** | `PATH` | — | Pasta para o relatório e as prévias. |
| `-i, --input` | `PATH` | `None` | CBZ, pasta de páginas ou imagem original. |
| `--upscaled` | `PATH` | `None` | CBZ ou pasta após o upscale. Se fornecido, é a origem usada na comparação visual. |
| `-p, --profile` | `CHOICE` | `K11` | Perfil da prévia. A opção aceita `K11`. |
| `--preview / --no-preview` | `FLAG` | `True` | Gera prévias aproximadas se houver navegador compatível. |
| `--baseline` | `PATH` | `None` | Relatório anterior para detectar mudanças. |

```bash
kira audit --epub "./kindle/Monster_Vol_01.epub" --upscaled "./upscaled-pages" --report "./audit" --no-preview
```

---

## 5. `kira info`
Exibe o status do hardware local, disponibilidade de CUDA, versões instaladas e tabela de modelos. O comando aceita apenas a opção de ajuda.

```bash
kira info
```

---

## 6. `kira colab-setup`
Instala as dependências no Python da sessão do Google Colab. Isso inclui a revisão do BasicSR compatível com Python 3.13, `requests`, `jedi`, o KCC oficial e os descompactadores do sistema. O comando interrompe o setup se uma instalação falhar ou se o KCC instalado for anterior à versão 10. Aceita apenas a opção de ajuda.

```bash
kira colab-setup
```

---

## 7. `kira inspect-pages`
Inspeciona páginas localmente (100% CPU, estritamente somente-leitura) para agrupar possíveis créditos repetidos (`dHash` de página inteira, metades esquerda/direita de spreads largos e faixa inferior de 20%), QR codes, páginas quase em branco/sólidas e tags informativas de nome de arquivo. Protege `0000_cover.*` e grava `report.json` (com `approved_for_removal: false`) e `review.html` offline com miniaturas embutidas.

| Opção | Tipo | Padrão | Descrição |
| :--- | :--- | :--- | :--- |
| `-i, --input` **(Obrigatório)** | `PATH` | — | Pasta de imagens/capítulos, `.cbz`/`.zip`/`.cbr`/`.rar`/`.pdf` ou `.epub`. |
| `-o, --output` **(Obrigatório)** | `PATH` | — | Pasta de destino para `report.json` e `review.html`. |
| `--min-repeats` | `INT` | `2` | Mínimo de ocorrências para cluster de página inteira ou metade de spread. |
| `--min-footer-repeats` | `INT` | `3` | Mínimo de ocorrências para cluster de rodapé (20% inferiores). |
| `--hamming-threshold` | `INT` | `6` | Distância máxima de Hamming para clustering `dHash` de página/metade. |

```bash
kira inspect-pages -i "./meu_manga.cbz" -o "./revisao_paginas"
```

---

## 8. `kira apply-page-filter`
Gera uma cópia `.cbz` limpa omitindo **somente** as páginas marcadas explicitamente com `"approved_for_removal": true` no `report.json` produzido por `kira inspect-pages`. Nunca altera ou apaga a entrada original, recusa sobrescrita in-place, valida contagem/nome/SHA-256 de cada página, falha em remoções parciais de metades de spread (`left`/`right`) e preserva `ComicInfo.xml` e a ordem natural das páginas restantes.

| Opção | Tipo | Padrão | Descrição |
| :--- | :--- | :--- | :--- |
| `-i, --input` **(Obrigatório)** | `PATH` | — | Pasta, arquivo ou `.epub` original (somente leitura). |
| `--report` **(Obrigatório)** | `PATH` | — | Caminho do `report.json` revisado pelo usuário. |
| `-o, --output` **(Obrigatório)** | `PATH` | — | Caminho do `.cbz` limpo ou pasta de destino (diferente da origem). |

```bash
kira apply-page-filter -i "./meu_manga.cbz" --report "./revisao_paginas/report.json" -o "./limpos/meu_manga_clean.cbz"
```
