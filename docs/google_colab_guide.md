# ⚡ Guia Completo do Google Colab & MCP Server

O **Google Colab** oferece acesso gratuito a aceleradores gráficos de alta performance (**NVIDIA T4, L4 e A100**), permitindo que você processe centenas de páginas de mangá em minutos sem consumir bateria ou aquecer sua máquina local.

O Kira suporta **três formas flexíveis** de utilização com o Google Colab:

---

## Modo 1: Execução Automatizada via Terminal (`kira colab-run`)

Esta é a forma mais prática e rápida. Você não precisa abrir nenhum navegador:

```bash
# Padrão: GPU NVIDIA L4 (24 GB VRAM, Colab Pro / Compute Units)
kira colab-run -i "Manga_Inputs" -o "Kindle_Outputs"

# Tier gratuito do Colab: selecione explicitamente a GPU T4 (16 GB VRAM)
kira colab-run -i "Manga_Inputs" -o "Kindle_Outputs" --gpu T4
```

> **Nota sobre GPU padrão (`L4`)**: `kira colab-run` usa `--gpu L4` por padrão para aproveitar 24 GB de VRAM e melhor throughput. A L4 consome Compute Units em contas Colab Pro; no plano gratuito, informe `--gpu T4`. Durante o upscaling, o Kira detecta o perfil da GPU em runtime (`A100`, `L4`, `T4`, GPU < 12 GB ou `CPU`), monitora VRAM/RAM/disco e executa recuperação automática de `CUDA OutOfMemoryError` reduzindo temporariamente o `tile` antes de recorrer ao fallback Lanczos.

### O que acontece nos bastidores:
1. O Kira provisiona uma sessão remota no Google Colab com a GPU selecionada.
2. Monta o seu Google Drive em `/content/drive/MyDrive`. Se a montagem falhar ou não permanecer ativa, o runner interrompe antes de instalar ou iniciar o pipeline, sem redirecionar a saída para o disco local da VM.
3. Dispara o processamento dos mangás encontrados em `Manga_Inputs`.
4. Transmite o log de upscale e conversão em tempo real no seu terminal local.
5. Salva os e-books prontos na sua pasta `Kindle_Outputs` do Google Drive.
6. **Desliga a GPU do Colab automaticamente** para economizar seus créditos!

---

## Modo 2: Execução Interativa no Navegador ([`Kira_Manga_Pipeline.ipynb`](file:///home/henrique/projetos/kira/Kira_Manga_Pipeline.ipynb))

Na seção **4. Upscale com IA**, o padrão `RealESRGAN_x4plus_anime_6B` é a
recomendação para uso misto e mantém páginas coloridas. Para scans antigos ou
lavados, mantenha esse modelo e ative `Auto_Levels_EInk` (equivalente a
`--auto-levels`); o benchmark usou apenas um proxy sintético JPEG, não um scan
antigo real. `MangaJaNai_2x_1600p` é uma alternativa especializada para mangá
P&B digital, tem escala nativa 2x e pode converter páginas coloridas para
monocromático. Os pesos Real-ESRGAN são BSD-3-Clause; MangaJaNai é CC BY-NC
4.0 e só pode ser usado para fins não comerciais. Os demais modelos
Real-ESRGAN permanecem disponíveis por compatibilidade.

Se você preferir uma interface visual em células interativas:

1. Abra o arquivo [`Kira_Manga_Pipeline.ipynb`](file:///home/henrique/projetos/kira/Kira_Manga_Pipeline.ipynb) no [Google Colab Web](https://colab.research.google.com).
2. Selecione o ambiente de execução com GPU:
   - Menu: **Ambiente de Execução** ➔ **Alterar tipo de ambiente de execução** ➔ **L4 GPU** (recomendado no Colab Pro / Compute Units) ou **T4 GPU** (tier gratuito).
3. Navegue pelo índice lateral (*Table of Contents*) e execute as células de código sequencialmente:
   - **Passo 1 (`Montar o Google Drive`)**: Montagem do Google Drive (`drive.mount('/content/drive')`).
   - **Passo 2 (`Instalar e Validar o Kira`)**: Bootstrap único do Kira, dependências, ferramentas de arquivo e KCC. A célula valida o checkout, as dependências, o import do pipeline e a versão do KCC antes de concluir.
   - **Guia Rápido (`Perfis de Kindle e Receitas Prontas`)**: Célula Markdown com blocos recolhíveis (`<details>`) contendo a tabela completa de códigos de `Kindle_Device` (perfis oficiais + aliases legados) e receitas prontas de combinação de parâmetros.
   - **Passo 3 (`Configurar e Executar o Pipeline`)**: Formulário único com micro-ajudas inline (`#@markdown`), *placeholders* nos campos de caminho e os 36 parâmetros organizados em 7 grupos progressivos (do essencial ao avançado):
     1. **Pastas no Google Drive (Essencial)**: `Manga_Input_Folder`, `Kindle_Output_Folder`.
     2. **Kindle e Formato de Saída (KCC)**: `Kindle_Device`, `Output_Format`, `Cropping_Mode`, `Preserve_Margin`, `Gamma_Correction`.
     3. **Canvas Fixo de Margens (K11 + EPUB)**: `Canvas_Mode` e as 4 margens percentuais.
     4. **Upscale com IA (Real-ESRGAN) e Imagem**: `RealESRGAN_Model`, `Smart_Upscale_Min_Dim`, `Max_Dimension_Px`, `Auto_Levels_EInk`, `Grayscale_EInk`, `GPU_Tile_Size`, `Concurrent_Workers`.
     5. **Agrupamento em Volumes (Auto-Merge)**: `Auto_Merge_Mode`, `Chapters_Per_Volume`, `Allow_Estimated_Fallback`, `Volume_Mapping_File`.
     6. **Execução do Lote, Limite do Kindle e Retomada**: `Dry_Run`, `Strict_Chapters`, `Resume_Progress`, `Size_Guard_Mode`, `Max_EPUB_MB`, `Keep_Upscaled_CBZ`, `Write_Batch_Report`, `Create_Batch_Zip` (marque `Resume_Progress` para manter o manifesto em `Kindle_Output_Folder/.kira`).
     7. **Performance: Paralelismo e Governador de VRAM (Avançado)**: `Parallel_Volumes`, `GPU_Concurrency`, `Adaptive_VRAM_Governor`, `VRAM_High_Watermark_Pct`, `VRAM_Low_Watermark_Pct`.

Com retomada habilitada, cada item/volume concluído é validado e registrado no destino persistente. Depois de uma interrupção ou perda do runtime, execute novamente com o mesmo destino e configuração: volumes completos são verificados e pulados; o volume que estava em execução é refeito por inteiro, incluindo todas as páginas. Não há checkpoint por página. Não use duas sessões no mesmo destino ao mesmo tempo. Arquivos existentes sem correspondência comprovada no manifesto são preservados e reportados como conflito.

Para exigir que a API do Drive confirme cada arquivo e seu checkpoint remoto antes de o Kira marcar o volume como concluído, use `--confirm-drive` em `kira process`/`kira colab-run` ou marque `Confirm_Drive_Persistence` no notebook. O modo ativa a retomada automaticamente e aceita somente destinos sob `MyDrive`. Configure um ADC de usuário explícito em arquivo no runtime e aponte `GOOGLE_APPLICATION_CREDENTIALS` a ele; no notebook, informe o caminho em `Drive_Credentials_File`. O Kira não chama `google.colab.auth.authenticate_user()` nem usa ADC descoberto pelo metadata server. A montagem (`drive.mount()`) continua separada e não serve à API. Para `kira colab-run`, o arquivo não é transferido pelo runner: disponibilize-o somente no runtime remoto por um mecanismo de segredo aprovado, sem copiá-lo para o notebook, repositório ou Drive montado. A chamada remota acontece após a publicação local e fora do lock do manifesto; volumes diferentes continuam em paralelo. Erros e timeout mantêm o volume pendente para retry. Essa verificação observa o que a API retorna naquele momento; ela não torna o mount transacional nem substitui o smoke test de perda de runtime.

Há duas configurações de teste. A mais simples usa uma conta Google dedicada contendo apenas fixtures descartáveis e ADC por um OAuth Client ID de teste; `drive.readonly` permite ler todos os arquivos daquela conta. Como alternativa, crie uma service account dedicada, compartilhe somente a pasta descartável com seu e-mail e use `--drive-folder-id ID` junto com `--drive-credentials PATH`; o Kira ancora a resolução de caminhos nessa pasta e recusa service account sem ID de pasta. Isso limita os objetos compartilhados com a identidade, mas depende de manter a ACL da conta sem outras pastas e de proteger a chave fora do notebook, Git e Drive. O Google documenta service accounts para acesso direto a arquivos/pastas compartilhados e ADC com OAuth Client ID para usuário: [acesso direto com service account](https://developers.google.com/workspace/guides/create-credentials), [ADC local com APIs fora do Google Cloud](https://docs.cloud.google.com/docs/authentication/set-up-adc-local-dev-environment), [escopos da API do Drive](https://developers.google.com/workspace/drive/api/guides/api-specific-auth). Não foi configurada nem presumida conta, service account, pasta ou OAuth Client ID de teste.

O código oficial do Colab documenta que `USE_AUTH_EPHEM=1` solicita `auth_user_ephemeral` e então habilita a metadata server para o gcloud; o helper valida ADC como usuário, mas o cliente da Drive API receberia a classe genérica de credenciais Compute Engine. Por isso, o Kira não infere identidade pela classe nem inicia novo consentimento amplo: [implementação de `google.colab.auth`](https://github.com/googlecolab/colabtools/blob/main/google/colab/auth.py).

Para opcionalmente criar um ZIP depois do lote completo, use `--zip-batch` no comando `kira process`/`kira colab-run` ou marque `Create_Batch_Zip` no notebook. O ZIP contém cada EPUB/CBZ válido como membro separado; não concatena livros. O Kira só o publica quando todos os itens do plano atual estão concluídos no formato solicitado. Se somente a criação do ZIP falhar, repita com as mesmas opções: os volumes concluídos serão verificados e pulados, e o empacotamento será tentado novamente. Um fallback CBZ durante um lote solicitado como EPUB impede o ZIP. O estado do arquivo é registrado separadamente no manifesto.

O manifesto e os EPUBs/CBZs finais devem ficar numa pasta do Google Drive montado para sobreviver à perda da VM. Imagens temporárias extraídas/upscaled e pesos do modelo permanecem no runtime. O modo de retomada não torna a gravação no Drive transacional; em caso de arquivo parcial ou estado ilegível, o Kira falha sem substituir a saída. Um lock sem heartbeat por 15 minutos é tratado como abandonado; espere esse prazo depois da perda abrupta do runtime antes de repetir o lote.

O bootstrap deve ser executado uma única vez por ambiente de execução. Ele instala pacotes do sistema em paralelo com checkout + uma chamada única para instalar Kira (`[drive,kcc]`) e Jedi; se `uv` já existir, usa `uv pip install --system`, caso contrário usa o `pip` do próprio runtime. As validações começam só após os dois fluxos concluírem. Em caso de falha, corrija a mensagem exibida e execute novamente em um runtime limpo.

O runtime atual do Colab usa Python 3.13. Para evitar a falha `KeyError: '__version__'` durante a instalação do `basicsr` publicado no PyPI, o Kira fixa no `pyproject.toml` e no `requirements.txt` uma revisão compatível do BasicSR. Se a instalação falhar, preserve o stderr completo exibido pelo bootstrap; não substitua a instalação por `pip install --no-deps`.

O bootstrap também instala `jedi`, exigido pelo IPython preinstalado no Colab, antes de executar `pip check`. A validação continua interrompendo a célula se encontrar outras dependências incompatíveis.

Na célula de configuração, `Cropping_Mode` usa `0` para preservar a página, `1` para remover margens e `2` para remover margens e numeração. Os formatos interativos são `EPUB`, `CBZ` e `KFX`; `AZW3` e `MOBI` são aliases legados da CLI e são convertidos para `EPUB`.

Para pacotes `.zip` de capítulos ou pastas com capítulos soltos, a seção **5. Agrupamento em Volumes (Auto-Merge)** oferece:
- `Auto_Merge_Mode`: `official` (padrão; usa `Volume_Mapping_File`, catálogo local, Wikipédia e MangaDex, falhando explicitamente caso 0 volumes sejam gerados sem fallback), `chunks` (blocos fixos de `Chapters_Per_Volume`, recomendado para obras grandes sem divisão oficial pelo limite de 200 MB do Send to Kindle), `off_chapters` (1 livro por capítulo) e `off_single` (concatena todos os capítulos em 1 livro único).
- `Chapters_Per_Volume`, `Allow_Estimated_Fallback` e `Volume_Mapping_File`: permitem controlar blocos fixos, estimativa por metadados ou arquivo JSON/YAML no Drive.
- Se qualquer item falhar (inclusive falha de auto-merge com 0 volumes), a célula interrompe com `RuntimeError` listando os erros em vez de reportar sucesso.

`Smart_Upscale_Min_Dim = 2000` pula o upscale em páginas com resolução suficiente. Em páginas duplas, compara a altura. Use `0` para forçar o upscale em todas as páginas. As opções equivalentes são `kira process --smart-upscale-min-dim` e `kira colab-run --smart-upscale-min-dim`.

Use `Auto_Levels_EInk = True` para limpar scans antigos ou amarelados. Com `Grayscale_EInk` desligado, páginas com saturação alta mantêm a cor. Equivale a `--auto-levels` em `kira process` e `kira colab-run`.

Marque `Dry_Run` para visualizar itens, mapeamento, avisos de capítulos e a ação de retomada antes do upscale. `Strict_Chapters` transforma lacunas na faixa local ou capítulos órfãos em falha de agrupamento. No terminal, passe `--dry-run` e `--strict-chapters` para `kira colab-run`.

`Size_Guard_Mode` e `Max_EPUB_MB` controlam a saída EPUB. Por padrão, o Kira mantém cada arquivo em até 195 MB quando possível e guarda todas as partes no manifesto de retomada e no ZIP do lote.

Com `Write_Batch_Report = True`, a célula grava `batch_report.md` na pasta de saída do Drive e mostra o caminho. O relatório registra resultados, avisos e falhas antes de você encerrar a sessão. Para desativá-lo pela CLI remota, use `kira colab-run --no-report`.

Na seção **7. Performance: Paralelismo e Governador de VRAM (Avançado)** da célula de configuração (e nas flags equivalentes de `kira process` / `kira colab-run`):
- `Parallel_Volumes = "auto"` e `GPU_Concurrency = "auto"` detectam a GPU do runtime automaticamente:
  - **T4 (16 GB)**: `2` volumes em paralelo / `1` slot GPU (overlap GPU×CPU puro — enquanto o Volume 1 converte no KCC/Canvas/CBZ na CPU, o Volume 2 já inicia o upscale na GPU).
  - **L4 (24 GB)**: `2` volumes em paralelo / `2` slots GPU com instâncias isoladas de `RealESRGANer` + overlap GPU×CPU.
  - **A100 (40–80 GB)**: `3` volumes em paralelo / `2` slots GPU + overlap GPU×CPU.
  - **GPU < 12 GB ou CPU**: `1` volume / `1` slot (sequencial seguro).
- O progresso do upscale identifica o volume e atualiza em intervalos para evitar uma linha por página no log do Colab.
- `Adaptive_VRAM_Governor = True` com `VRAM_High_Watermark_Pct = 80` e `VRAM_Low_Watermark_Pct = 60` monitora VRAM, RAM e espaço livre em disco: sob pressão (ou evento de `CUDA OOM`), reduz a concorrência até `1` (sem deadlock) e retoma gradualmente apenas abaixo do limiar baixo após cooldown.
- `Resume_Progress` e `Create_Batch_Zip` são totalmente compatíveis com execução paralela de volumes: o manifesto usa trava em processo para serializar apenas leitura/commit curto por volume e gera o ZIP final somente depois que todos os volumes terminam. O diretório temporário de cada volume é limpo imediatamente ao concluir no `finally`.

---

## Modo 3: Servidor MCP do Google Colab no Antigravity IDE

O Kira possui integração nativa com o protocolo MCP (*Model Context Protocol*) através do servidor `googlecolab/colab-mcp`.

### Configuração do MCP
O arquivo de configuração do MCP já está preparado no repositório em [`.agents/mcp_config.json`](file:///home/henrique/projetos/kira/.agents/mcp_config.json):

```json
{
  "mcpServers": {
    "colab-mcp": {
      "command": "/home/henrique/.local/bin/colab-mcp-runner",
      "args": []
    }
  }
}
```

O script utilitário `colab-mcp-runner` gerencia os sinais de encerramento (`SIGTERM`) e garante que a comunicação entre o assistente de IA e suas instâncias de nuvem permaneça estável.

---

## 📂 Estrutura de Pastas Recomendada no Google Drive

Para máxima organização, crie as seguintes pastas na raiz do seu Google Drive:

```
Meu Drive/
├── Manga_Inputs/            <- Coloque seus mangás aqui (.cbz, .zip, .rar ou pastas)
│   ├── Attack_on_Titan/
│   ├── Death_Note_Ch_01.cbz
│   └── Monster_Vol_01.zip
│
└── Kindle_Outputs/          <- O Kira salvará os e-books finais aqui (.epub prontos)
    ├── Attack_on_Titan_Vol_01.epub
    ├── Death_Note_Vol_01.epub
    └── Monster_Vol_01.epub
```

---

## 💰 Dicas para Economia de Recursos
- Com `--auto-stop` (padrão), `kira colab-run` solicita o desligamento ao terminar. Caso o Colab recuse o comando, a CLI mostra o erro da tentativa e retorna um código diferente de zero, mesmo quando os livros já foram gerados.
- Se estiver processando uma coleção muito grande (+1.000 páginas), a GPU **L4** ou **A100** oferece até 3x mais velocidade na passagem dos modelos neurais.
