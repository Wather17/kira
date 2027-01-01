# Benchmark de modelos de upscale na Colab T4

## Resumo

Execução em uma NVIDIA Tesla T4 real, no Colab, com Python 3.13.18,
PyTorch 2.14.1+cu130 e `spandrel` 0.4.2. Foram comparados quatro pesos pelo
backend `spandrel`, com `tile=400`, `half=True`, `max_dimension=2400` e seis
entradas iguais para todos os modelos. Não houve fallback para Lanczos.

O `MangaJaNai_2x_1600p` foi o mais rápido: 3,707 s/página no modo colorido,
contra 5,373 s/página do baseline atual `RealESRGAN_x4plus_anime_6B`
(31% menos tempo). Porém, os dois pesos MangaJaNai produziram a página colorida
em tons de cinza mesmo com `grayscale=False`. Portanto, **não recomendamos
MangaJaNai como padrão único para o fluxo misto**. Para a CLI atual, manter
`RealESRGAN_x4plus_anime_6B` como padrão até existir escolha por perfil ou uma
segunda rodada de revisão visual em resolução integral. O MangaJaNai 2x é um
candidato promissor para um perfil explicitamente P&B; o 4x não mostrou
vantagem de velocidade nesta amostra.

## Ambiente e método

- GPU: NVIDIA Tesla T4, 15 GiB nominais; PyTorch reportou cerca de 11 GiB
  livres antes/depois das inferências.
- `pip check`: passou (`No broken requirements found`) depois de instalar
  `jedi`, dependência ausente no ambiente base do Colab para `ipython`.
- Arquivo de execução: `scripts/benchmark_models_colab.py`.
- Comando usado no runtime:

  ```bash
  cd /content/kira
  PYTHONPATH=/content/kira \
    python /content/benchmark_models_colab.py /content/input.cbz \
    --output /content/kira-benchmark
  ```

- O tempo por página é a média dos seis arquivos; inclui decodificação e
  gravação, exclui download/carregamento do modelo e uma página de warm-up.
  A projeção de 200 páginas é `segundos_por_página × 200`, sem paralelismo.
- Pico de VRAM é `torch.cuda.max_memory_allocated()`; a reserva de cache do
  PyTorch aparece separadamente. Os valores medidos são por processo/modelo,
  com VRAM livre constante durante cada lote.
- Cada modelo foi executado com `grayscale=False` e `grayscale=True`.

## Amostra

O CBZ local tinha 56 páginas. Nenhuma imagem nem o CBZ foi copiado para o
repositório. A amostra pequena foi:

| Caso | Página de origem | Entrada usada |
| --- | --- | --- |
| P&B / retículas e traço fino | `015.jpg` (1060×1600) | original |
| Balões e texto pequeno | `012.jpg` (1044×1600) | original |
| Página dupla P&B | `006.jpg` (2115×1587) | original |
| Baixa resolução + JPEG | derivada de `015.jpg` | reduzida para 578×880, JPEG qualidade 55; **proxy sintético, não scan antigo real** |
| Página colorida | `005.jpg` (1116×1600) | original |
| Capa/dupla colorida | `003.jpg` (2268×1600) | original |

O conjunto representa os fluxos, mas não substitui uma coleção licenciada de
scans antigos reais. A execução mede as seis entradas; páginas protegidas
permanecem somente no runtime efêmero.

## Resultados

| Modelo | Cinza | s/página | Projeção 200 p. | Pico alocado (MiB) | Reservado (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `RealESRGAN_x4plus_anime_6B` | não | 5,373 | 1074,6 s (17,9 min) | 1388,6 | 3606 |
| `RealESRGAN_x4plus_anime_6B` | sim | 4,997 | 999,3 s (16,7 min) | 1388,6 | 3606 |
| `RealESRGAN_x4plus` | não | 13,281 | 2656,2 s (44,3 min) | 1420,6 | 3662 |
| `RealESRGAN_x4plus` | sim | 13,348 | 2669,6 s (44,5 min) | 1420,6 | 3662 |
| `MangaJaNai_2x_1600p` | não | 3,707 | 741,4 s (12,4 min) | 567,1 | 3696 |
| `MangaJaNai_2x_1600p` | sim | 3,641 | 728,3 s (12,1 min) | 567,1 | 3696 |
| `MangaJaNai_4x_1600p` | não | 13,391 | 2678,3 s (44,6 min) | 1484,6 | 3728 |
| `MangaJaNai_4x_1600p` | sim | 13,426 | 2685,3 s (44,8 min) | 1484,6 | 3728 |

`max_memory_reserved` não deve ser interpretado como VRAM ativa do modelo:
inclui o cache do allocator do PyTorch. A escala nativa foi 4x para ambos
Real-ESRGAN, 2x para MangaJaNai 2x e 4x para MangaJaNai 4x.

## Metadados dos pesos

Os SHA-256 dos pesos MangaJaNai foram conferidos contra o arquivo oficial da
release 1.0.0 e também calculados sobre os arquivos extraídos no Colab.
`spandrel` detectou `ESRGANArch` para os dois.

| Modelo | Arquitetura detectada | URL de origem | SHA-256 | Licença |
| --- | --- | --- | --- | --- |
| `RealESRGAN_x4plus_anime_6B` | RRDBNet / ESRGAN | [peso direto](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth) | `f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da` | BSD-3-Clause, repositório upstream |
| `RealESRGAN_x4plus` | RRDBNet / ESRGAN | [peso direto](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth) | `4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1` | BSD-3-Clause, repositório upstream |
| `MangaJaNai_2x_1600p` | ESRGAN (`ESRGANArch`) | [release 1.0.0](https://github.com/the-database/MangaJaNai/releases/tag/1.0.0), `MangaJaNai_V1_ModelsOnly.zip` | `6f5923f812dbc5d6aeed727635a21e74cacddce595afe6135cbd95078f6eee44` | CC BY-NC 4.0 |
| `MangaJaNai_4x_1600p` | ESRGAN (`ESRGANArch`) | [release 1.0.0](https://github.com/the-database/MangaJaNai/releases/tag/1.0.0), `MangaJaNai_V1_ModelsOnly.zip` | `c126ec8d4b7434d8f6a43d24bec1f56d343104ab8a86b5e01d5d25be6b5244c0` | CC BY-NC 4.0 |

O arquivo da release MangaJaNai tem aproximadamente 433 MB; os dois pesos
extraídos têm 33.708.528 bytes (2x) e 33.698.160 bytes (4x). A licença
CC BY-NC 4.0 restringe uso comercial; isso precisa continuar explícito em
qualquer catálogo de modelos.

## Avaliação visual

Os contact sheets abaixo foram montados no runtime com saídas após
`max_dimension=2400`, em `grayscale=False`. Os crops de retícula, texto e proxy
usam a mesma região relativa da página em todos os modelos; spread e páginas
coloridas são mostrados inteiros. A inspeção é qualitativa e feita em crops
ampliados/miniaturas lado a lado, não em uma avaliação cega de cada pixel.

| Categoria | Observação na comparação |
| --- | --- |
| Retículas / traço fino | Nos crops, os quatro modelos mantêm os balões e contornos reconhecíveis. Não há moiré novo claramente visível em relação ao baseline na escala inspecionada; não foi possível ordenar diferenças sutis de textura. |
| Texto pequeno | O texto nos balões permanece legível nos quatro resultados mostrados; não há um vencedor visual claro nesta amostra reduzida. |
| Página dupla | Os quatro resultados mantêm a composição do spread e detalhes grandes; nenhum ganho visual claro compensa o tempo muito maior de `RealESRGAN_x4plus` e MangaJaNai 4x. |
| Baixa resolução + JPEG (proxy) | A saída mantém contornos e texto reconhecíveis. Não foi observada vantagem clara de limpeza de JPEG do MangaJaNai 4x sobre o baseline. O teste é sintético, não um scan antigo real. |
| Página colorida | Os dois Real-ESRGAN preservam a cor. Os dois MangaJaNai tornam a imagem monocromática mesmo com `grayscale=False`, uma falha decisiva para uso misto. A capa/dupla colorida exibiu o mesmo comportamento. |

No modo `grayscale=True`, a API converte a saída para um canal de cinza depois
do upscale. A página colorida revisada nesse modo ficou monocromática para os
quatro modelos, como esperado; texto e contornos permaneceram reconhecíveis.
Esse modo é útil para e-ink, mas não deve ser usado para avaliar fidelidade de
cor. A inspeção visual não encontrou motivo para preferir um modelo mais lento
para páginas P&B; para afirmar superioridade fina de retículas/ruído seria
necessária uma avaliação em resolução integral e com mais páginas, fora desta
amostra rápida.

### Recomendação

- **Padrão para uso misto:** manter `RealESRGAN_x4plus_anime_6B`. Preserva a
  página colorida e é mais rápido que `RealESRGAN_x4plus` e MangaJaNai 4x. A
  amostra não demonstra superioridade visual geral, mas evita a perda de cor
  dos candidatos MangaJaNai.
- **Perfil opcional P&B:** `MangaJaNai_2x_1600p` é o candidato mais rápido
  (3,707 s/página, cerca de 31% menos que o padrão) e as comparações não
  mostraram regressão evidente em texto/traço nos crops. Deve ser selecionado
  só quando a entrada for P&B; o peso é CC BY-NC 4.0 e a escala nativa é 2x.
- **Não recomendar MangaJaNai 4x como padrão:** tem a mesma limitação de cor e
  é aproximadamente 2,5x mais lento que o baseline nesta T4.
- **Não recomendar `RealESRGAN_x4plus` como padrão:** consumiu cerca de 2,5x o
  tempo do baseline sem vantagem visual clara nesta amostra.

## Artefatos

Resultados completos do runtime: `/content/kira-benchmark/benchmark_results.json`.
Imagens processadas e o contact sheet ficaram somente no runtime efêmero do
Colab. O script não armazena pesos no repositório.
