# 🏛️ Arquitetura e Decisões de Engenharia do Kira

Este documento detalha as decisões de engenharia, arquitetura modular e estratégias de desempenho adotadas no desenvolvimento do **Kira Manga Pipeline**.

---

## 1. Visão Geral do Sistema

O Kira foi projetado segundo o princípio de **Responsabilidade Única (SRP)** e **Baixo Acoplamento**, permitindo que cada etapa do processamento de mangás funcione de forma independente ou orquestrada em lote:

```mermaid
flowchart TD
    subgraph Entrada["1. Entrada Universal"]
        A1[".cbz / .zip"]
        A2[".rar / .cbr"]
        A3["Pastas de Imagens"]
        A4["Pacote de Capítulos"]
    end

    subgraph Extracao["2. Extração & Normalização"]
        B["MangaExtractor"]
    end

    subgraph Inteligencia["3. Inteligência Online"]
        C1["auto_detect_manga_title"]
        C2["OnlineMangaProvider"]
        C3["AniList API (Metadados)"]
        C4["MangaDex API (Volumes & Capas HD)"]
        C5["Jikan / MAL API (Fallback)"]
    end

    subgraph Organizacao["4. Organização Comercial"]
        D1["VolumeMerger"]
        D2["ComicInfo.xml Generator"]
        D3["Cover Optimizer (0000_cover.jpg)"]
    end

    subgraph Upscaling["5. Upscaling por IA"]
        E1["MangaUpscaler (Real-ESRGAN)"]
        E2["Tile Processing (VRAM Safe)"]
        E3["FP16 Half Precision"]
    end

    subgraph Conversao["6. Otimização Kindle"]
        F1["KindleConverter (KCC Engine)"]
        F2["E-Ink Dithering & Gamma"]
        F3["Right-to-Left (Manga Style)"]
    end

    subgraph Saida["7. Formatos de Saída"]
        G1[".epub (Send to Kindle)"]
        G2[".mobi / .azw3 / .cbz / .kfx"]
    end

    Entrada --> Extracao
    Extracao --> Inteligencia
    Inteligencia --> Organizacao
    Organizacao --> Upscaling
    Upscaling --> Conversao
    Conversao --> Saida
```

---

## 2. Decisões de Engenharia

### 2.1. Inteligência de Metadados & Resiliência de Rede ([`kira/providers.py`](file:///home/henrique/projetos/kira/kira/providers.py))
- **Mapeamento de Volumes**: O Kira consulta primeiro a Wikipédia em inglês via MediaWiki API (`{{Graphic novel list}}` da tabela principal, sem sobrescrever por tabelas secundárias) e, em fallback, a API do MangaDex (`/manga/{id}/aggregate`) com ranking de candidatos por IDs AniList/MAL e título exato, iterando candidatos quando o `/aggregate` vier vazio.
- **Capas Oficiais em Alta Definição**: O MangaDex disponibiliza as capas oficiais de cada volume com IDs únicos. O Kira baixa e posiciona como `0000_cover.jpg` no topo da ordem alfabética.
- **Resiliência com Fallback em Cascata**:
  1. `AniList GraphQL API` (Metadados primários).
  2. `Jikan / MyAnimeList API` (Fallback secundário caso o AniList oscile).
  3. `Fallback Local` (Caso a máquina esteja offline, o pipeline prossegue sem quebrar).
- **Tratamento de Rate Limits e Conexão**: Implementado mecanismo com **3 tentativas (retries)**, **Exponential Backoff** e cabeçalho `User-Agent: KiraMangaPipeline/1.0` em conformidade com as diretrizes do Cloudflare e MangaDex, evitando bloqueios de IP ao executar em data centers (Google Colab).

### 2.2. Otimização de Memória, Motor Plugável e VRAM no Upscale ([`kira/upscaler.py`](file:///home/henrique/projetos/kira/kira/upscaler.py))
- **Motor Plugável (`spandrel` + Fallback)**: O `MangaUpscaler` usa `spandrel` (`_TiledSpandrelRunner`) como motor primário para carregar pesos `.pth` e `.safetensors` com autodeteção de arquitetura (`RRDBNet`, `SRVGGNetCompact`, `SPAN`, `SwinIR`, `DAT`, `HAT`, etc.) e escala nativa dinâmica (`2x`/`4x`, derivada do catálogo `MODEL_URLS` ou do descriptor quando `scale=None`). Caso o `spandrel` não esteja disponível ou falhe ao carregar um modelo registrado em `MODEL_URLS`, o loader recorre automaticamente ao caminho legado `basicsr` + `RealESRGANer` e, em última instância, ao redimensionamento Lanczos (`"FALLBACK"`).
- **Verificação Opcional de Integridade**: `download_weights_if_needed()` mantém publicação atômica thread-safe e valida `sha256` quando declarado no catálogo do modelo, descartando arquivos temporários divergentes.
- **Processamento por Tiles (Mosaicos)**: Páginas de mangá podem atingir resoluções de 3000x4500 pixels. Rodar o modelo de IA na imagem inteira causaria `CUDA Out of Memory (OOM)`. O Kira utiliza divisão em blocos (`tile=400` pixels) com margem de sobreposição (`tile_pad`) e recorte exato da região útil após a escala.
- **Inferência em FP16 (Half-Precision)**: Em GPUs modernas (NVIDIA T4, L4, A100, RTX), o uso de ponto flutuante de 16 bits dobra a velocidade de inferência e reduz pela metade o consumo de VRAM sem perda perceptível de qualidade para ilustrações em preto e branco. Em CPU (ou com `half=False`), a inferência permanece em FP32.
- **Downscale Inteligente para e-Ink**: Telas de Kindle possuem resoluções entre 1072x1448 (Paperwhite 3/4) e 1236x1648 (Paperwhite 5). Escalar uma imagem para 8K geraria arquivos gigantescos e lentos para o processador do Kindle. O Kira redimensiona proporcionalmente para o limite ideal da tela (`max_dimension=2400px`).

Os workers podem ler e gravar páginas em paralelo. A inferência é serializada por instância do upscaler (`_enhance_lock`), pois o modelo reutiliza buffers entre chamadas. Se capítulos diferentes repetirem nomes de página, o upscale prefixa os arquivos com sua posição para preservar a ordem na conversão.

### 2.2.1. Paralelismo Híbrido de Volumes e Governador Adaptativo ([`kira/resources.py`](file:///home/henrique/projetos/kira/kira/resources.py), [`kira/pipeline.py`](file:///home/henrique/projetos/kira/kira/pipeline.py))
- **Arquitetura em 3 estágios por volume**: cada volume em `MangaPipeline` executa (1) extração em `work_dir` isolado, (2) upscale na GPU dentro de `with resource_governor.slot():` usando um `MangaUpscaler` obtido de um pool sob demanda (`create_isolated_upscaler`) que é liberado imediatamente ao fim do upscale, e (3) cópia de `ComicInfo.xml`, criação opcional do CBZ upscaled e conversão KCC/Canvas em uma instância dedicada de `KindleConverter` (evitando corrida em `last_fallback` e colisões de nome temporário no KCC).
- **Overlap GPU×CPU + Multi-volume GPU**:
  - `parallel_volumes=2, gpu_concurrency=1` (padrão `auto` em T4): sobrepõe GPU e CPU sem duplicar o modelo em VRAM.
  - `parallel_volumes>=2, gpu_concurrency=2` (padrão `auto` em L4/A100): executa múltiplos volumes na GPU com instâncias isoladas de `RealESRGANer` compartilhando pesos em disco e o mesmo `AdaptiveResourceGovernor`.
  - A lista `results` retornada por `process_directory` e por bundles expandidos preserva estritamente a ordem natural original dos volumes, e falhas individuais são acumuladas sob trava sem abortar volumes irmãos.
- **Governador adaptativo com histerese e OOM recovery**: `AdaptiveResourceGovernor` amostra VRAM (`torch.cuda.mem_get_info()`), RAM (`/proc/meminfo`) e disco (`shutil.disk_usage()`), reduzindo `current_limit` sob pressão (mínimo `1`, sem deadlock) e retomando gradualmente após `cooldown_seconds` abaixo dos limiares baixos. Em `CUDA OutOfMemoryError`, `MangaUpscaler` notifica `report_oom()`, limpa cache CUDA e tenta novamente reduzindo o `tile` pela metade (mínimo `128`, até 2 vezes) antes de recorrer ao fallback Lanczos.

### 2.3. Conformidade Comercial para Kindle ([`kira/metadata.py`](file:///home/henrique/projetos/kira/kira/metadata.py) e [`kira/converter.py`](file:///home/henrique/projetos/kira/kira/converter.py))
- **`ComicInfo.xml`**: O padrão universal de metadados para quadrinhos é gerado com tags essenciais:
  - `<Manga>YesAndRightToLeft</Manga>`: Faz o Kindle abrir da direita para a esquerda.
  - `<Title>`, `<Series>`, `<Number>`, `<Writer>`, `<Summary>`.
- **Preservação de metadados**. O pipeline copia o `ComicInfo.xml` da raiz do volume de entrada para a pasta do upscale. O CBZ intermediário inclui esse arquivo, e a conversão chama o KCC com `--keepcomicinfo` e `--metadatatitle 2`.
- **Correção de Flag Crítica**: No KCC, argumentos curtos como `-hq` são interpretados pelo `argparse` do Python como `-h` (help) + `-q`. O Kira padroniza o uso estrito de `--hq` para garantir a conversão em alta qualidade sem abortar o processo.

### 2.4. Orquestração Remota sem Head ([`kira/colab_runner.py`](file:///home/henrique/projetos/kira/kira/colab_runner.py))
- O módulo de execução remota usa o `google-colab-cli` para abrir a sessão com `colab new -s <sessão> --gpu <gpu>` e enviar o script via `colab exec`.
- O próprio script remoto chama `google.colab.drive.mount('/content/drive')` quando `/content/drive/MyDrive` ainda está indisponível. Depois instala as dependências e executa `kira process`.
- O processo local transmite a saída do script para o terminal. Ao terminar, encerra a sessão com `colab stop` por padrão. O usuário pode manter a sessão aberta com `--no-stop`.

---

## 3. Estrutura de Módulos

| Módulo | Arquivo | Responsabilidade Principal |
| :--- | :--- | :--- |
| **CLI** | [`kira/cli.py`](file:///home/henrique/projetos/kira/kira/cli.py) | Interface de linha de comando com Rich e Click |
| **Pipeline** | [`kira/pipeline.py`](file:///home/henrique/projetos/kira/kira/pipeline.py) | Orquestrador principal de processamento em lote |
| **Extractor** | [`kira/extractor.py`](file:///home/henrique/projetos/kira/kira/extractor.py) | Extração de `.cbz`, `.zip`, `.rar`, `.cbr` |
| **Upscaler** | [`kira/upscaler.py`](file:///home/henrique/projetos/kira/kira/upscaler.py) | IA Real-ESRGAN com PyTorch, Tiles, FP16, OOM recovery e instâncias isoladas |
| **Resources** | [`kira/resources.py`](file:///home/henrique/projetos/kira/kira/resources.py) | Auto-detecção de perfil de GPU (T4/L4/A100) e governador adaptativo de VRAM/RAM/disco |
| **Merger** | [`kira/merger.py`](file:///home/henrique/projetos/kira/kira/merger.py) | Agrupamento de capítulos avulsos em volumes oficiais |
| **Providers** | [`kira/providers.py`](file:///home/henrique/projetos/kira/kira/providers.py) | Integração com Wikipédia, AniList, MangaDex e Jikan com retries |
| **Metadata** | [`kira/metadata.py`](file:///home/henrique/projetos/kira/kira/metadata.py) | Geração de `ComicInfo.xml` e padronização de capa |
| **Converter** | [`kira/converter.py`](file:///home/henrique/projetos/kira/kira/converter.py) | Otimização para e-Ink via Kindle Comic Converter |
| **Colab Runner**| [`kira/colab_runner.py`](file:///home/henrique/projetos/kira/kira/colab_runner.py) | Provisionamento e execução remota de GPU no Colab |
| **Utils** | [`kira/utils.py`](file:///home/henrique/projetos/kira/kira/utils.py) | Ordenação natural, sanitização e suporte Rclone |

### Retomada de lotes (opcional)

`kira process --resume` grava o manifesto versionado em `OUTPUT/.kira/resume-manifest.json`. As unidades são itens de entrada ou volumes derivados do autoagrupamento. O manifesto identifica o conteúdo de entrada e a configuração e valida os artefatos EPUB/CBZ. Com `--confirm-drive`, cada unidade permanece `remote_pending` até a API do Drive verificar tamanho e SHA-256 dos arquivos e ler o checkpoint correspondente no Drive; o Kira grava `completed` localmente e exige uma segunda leitura remota que veja esse estado final antes de reportar sucesso. O ZIP estrito relê remotamente todos os checkpoints finais antes de iniciar o empacotamento. A confirmação é opt-in e exige um caminho sob `MyDrive`. O modo usa credenciais explícitas apontadas por `--drive-credentials` ou `GOOGLE_APPLICATION_CREDENTIALS`, inclusive no Colab; não chama o helper OAuth do Colab nem consulta credenciais implícitas do metadata server. Uma service account só é aceita com `--drive-folder-id`, que ancora a navegação numa pasta compartilhada e correspondente à primeira pasta do caminho montado. Cada worker usa seu próprio cliente/transporte HTTP; a chamada à API ocorre fora do lock do manifesto, então outro volume pode seguir processando. Atraso ou falha após o checkpoint local deixa um erro recuperável; numa repetição o Kira relê a saída já publicada e reconcilia o estado remoto sem reconverter. A verificação confirma o estado observável pela API naquele momento, mas não cria uma transação entre Drive e o runtime. Saídas preexistentes sem registro correspondente, alteradas, parciais ou de configuração diferente nunca são sobrescritas. Em execução paralela de volumes, `ResumeManifest.locked()` serializa threads do mesmo processo via `_PROCESS_LOCKS` enquanto preserva o lock de arquivo (`O_EXCL`) entre processos distintos, segurando o lock apenas durante leitura/check inicial e publicação/commit final (nunca durante upscale/KCC).

No Colab, os temporários ficam em `/content/kira_temp`. Em execução local,
o Kira usa `scratch/kira_temp` quando já existe uma pasta `scratch` no diretório
atual. Caso contrário, usa `kira_temp` sob a pasta temporária do sistema.

Uma interrupção durante upscale/conversão exige reprocessar o item/volume inteiro; páginas temporárias não são checkpoints. No Colab, a retomada após perda do runtime depende de preservar manifesto e saídas no Drive. A gravação e o lock do Drive montado são best-effort; execute uma sessão por pasta de saída. Um lock sem heartbeat por 15 minutos pode ser retomado automaticamente. Fallback CBZ é registrado separadamente e não conta como EPUB concluído.

`--zip-batch` reutiliza esse plano e só empacota após validar os artefatos primários de todos os itens. Cada livro permanece um arquivo membro separado; fallback de CBZ num lote EPUB bloqueia o pacote. O ZIP tem estado próprio no registro do lote, hash e lista de membros, então uma falha só no empacotamento pode ser retomada sem reprocessar volumes. O Kira preserva um ZIP final já existente que não corresponda ao registro verificado.
