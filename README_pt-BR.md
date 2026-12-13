# chaotic-pfc

<p align="right">
  <strong>🇧🇷 Português (Brasil)</strong> |
  <strong><a href="./README.md">🇺🇸 English</a></strong>
</p>

[![CI](https://github.com/fesa-academic-projects/chaotic-pfc/actions/workflows/ci.yml/badge.svg)](https://github.com/fesa-academic-projects/chaotic-pfc/actions/workflows/ci.yml)
[![Documentation Status](https://readthedocs.org/projects/chaotic-pfc/badge/?version=latest)](https://chaotic-pfc.readthedocs.io/)
[![codecov](https://codecov.io/gh/fesa-academic-projects/chaotic-pfc/branch/main/graph/badge.svg)](https://codecov.io/gh/fesa-academic-projects/chaotic-pfc)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![mypy: checked](https://img.shields.io/badge/mypy-checked-blue)](http://mypy-lang.org/)
[![License: BSD 3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22740317.svg)](https://doi.org/10.5281/zenodo.22740317)

Sistema de comunicação digital caótico baseado em sincronização
Pecora-Carroll com mapa de Hénon filtrado por FIR.
Projeto de PFC (*Projeto Final de Curso*).

<p align="center">
  <img src="figures/sweeps/Hamming (lowpass)/fig2_classification_interleaved.svg" width="600" alt="Mapa de classificação de Lyapunov: Hamming lowpass">
</p>
<p align="center">
  <em>Classificação dos expoentes de Lyapunov por ordem e cutoff: periódico (azul), caótico (vermelho), divergente (cinza).</em>
</p>

## Sobre o projeto

Este repositório contém a implementação de um sistema de comunicação digital
caótico baseado no mapa de Hénon. O transmissor modula uma mensagem binária
no estado de um mapa caótico; o receptor recupera a mensagem por
sincronização de Pecora-Carroll. O projeto inclui ainda um estudo numérico
completo dos expoentes de Lyapunov do mapa de Hénon e de variantes de ordem
superior com filtros FIR internos, incluindo varreduras de parâmetros sobre
ordem do filtro e frequência de corte: o que permite classificar regiões do
espaço de parâmetros como caóticas, periódicas ou divergentes (figura acima).

O projeto é organizado como um pacote Python instalável (`chaotic_pfc`)
com uma CLI unificada que reproduz cada experimento. A varredura pesada de
Lyapunov é compilada em JIT com Numba e paralelizada sobre a grade
`(ordem, cutoff)`.

## Instalação

Requer Python 3.13 ou superior.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,fast]"   # ferramentas de desenvolvimento + Numba
```

Para instalar sem Numba (mais lento, mas sem dependências binárias):

```bash
pip install -e ".[dev]"
```

Para uma reprodução byte-exata do ambiente testado no CI (útil ao
investigar regressões), instale a partir do lock file:

```bash
pip install --require-hashes -r requirements-lock.txt
```

## Uso

Execute o pipeline completo, salvando todas as figuras:

```bash
chaotic-pfc run all --no-display
```

Execute um experimento individual:

```bash
chaotic-pfc run attractors --save
chaotic-pfc run lyapunov --save --n-ci 20
```

Execute a varredura de Lyapunov. A varredura completa é pesada (dezenas de
minutos a horas, dependendo do hardware); o modo rápido usa uma grade reduzida
para testar o pipeline em segundos:

```bash
# Varredura completa para uma combinação (janela, filtro)
chaotic-pfc run sweep compute --window hamming --filter lowpass

# Teste rápido (~segundos)
chaotic-pfc run sweep compute --window hamming --filter lowpass --quick

# Gera as figuras de classificação (SVG) a partir do .npz salvo
chaotic-pfc run sweep plot --window hamming --filter lowpass
```

Os checkpoints em `data/sweeps/*.npz` são versionados no repositório, então
os gráficos podem ser regenerados a qualquer momento sem reexecutar a varredura.

Explore todos os comandos com `chaotic-pfc run --help` e as flags de cada
subcomando com `chaotic-pfc run <nome> --help`.

Tutorial: veja `examples/tour.ipynb` para um passo a passo completo (~1 minuto).

O cálculo de expoentes de Lyapunov foi validado contra valores de
referência publicados por Wolf et al. (1985) e Sprott (2003) para o
mapa de Hénon (forma generalizada, α=1,4, β=0,3, equivalente à forma
padrão sob mudança linear de variáveis), com erros
relativos inferiores a 0,35%. Uma identidade
analítica (λ₁ + λ₂ = ln|β|) confirma a exatidão em precisão de máquina.
Consulte `docs/validation.rst` para detalhes.

## Estrutura do projeto

```
chaotic-pfc/
├── pyproject.toml                 Metadados e dependências do pacote
├── src/chaotic_pfc/               Biblioteca instalável
│   ├── dynamics/                  Mapas de Hénon, expoentes de Lyapunov, sinais, análise espectral
│   ├── comms/                     Transmissor, modelos de canal, receptor
│   ├── analysis/                  Varreduras de parâmetros, pós-processamento estatístico, gráficos
│   │   └── sweep/                 Kernel JIT com Numba, pré-computação FIR, E/S
│   ├── plotting/                  Figuras com qualidade de publicação (atratores, sensibilidade, comunicação)
│   ├── cli/                       Módulos da CLI unificada
│   └── config.py                  Configuração centralizada
├── tests/                         Testes unitários
├── data/
│   ├── lyapunov/                  Tabelas CSV do protocolo ensemble
│   └── sweeps/                    Checkpoints .npz versionados das varreduras
├── figures/                       Figuras finais (SVG)
└── benchmarks/
    └── standalone.py             Benchmarks de performance para operações principais
```

### API pública

O namespace `chaotic_pfc` reexporta 75 símbolos que formam a API pública
estável. Eles são importáveis diretamente de `chaotic_pfc`:

```python
from chaotic_pfc import run_sweep, henon_standard, fir_channel, LyapunovResult
```

Detalhes internos de implementação (módulos privados com prefixo underscore, ex.
`chaotic_pfc.analysis.sweep._kernel`) podem mudar sem aviso e devem ser
importados apenas em testes ou scripts de pesquisa avançada.

Extras opcionais seguem um caminho de import separado. Por exemplo, a
visualização 3-D requer o extra `viz3d` (`pip install -e '.[viz3d]'`)
e é importada diretamente do seu módulo:

```python
from chaotic_pfc.analysis.sweep_plotting_3d import plot_3d_beta_volume
```

## Experimentos

| Subcomando | Descrição |
|------------|-----------|
| `chaotic-pfc run attractors`         | Retratos no espaço de fase das três variantes de Hénon. |
| `chaotic-pfc run sensitivity`        | Sensibilidade às condições iniciais (SDIC). |
| `chaotic-pfc run comm-ideal`         | Transmissor e receptor sobre um canal ideal. |
| `chaotic-pfc run comm-fir`           | Sistema ponta a ponta com canal FIR. |
| `chaotic-pfc run comm-order-n`       | Comunicação com mapa de ordem N filtrado. |
| `chaotic-pfc run lyapunov`           | Espectros de Lyapunov: CI única e ensemble para sistemas 2-D e 4-D. |
| `chaotic-pfc run sweep compute`      | Varredura paralela de Lyapunov sobre `(ordem × cutoff)`. |
| `chaotic-pfc run sweep plot`         | Mapas de classificação a partir dos dados salvos. |
| `chaotic-pfc run sweep beta-sweep`   | Varredura Kaiser β: agrega resultados de Lyapunov por β. |
| `chaotic-pfc run sweep plot-3d`      | Volume 3-D interativo das varreduras Kaiser β via Plotly. |
| `chaotic-pfc run analysis`           | Análise estatística dos resultados da varredura. |
| `chaotic-pfc run analysis plot-chaotic-map` | União binária das regiões caóticas entre varreduras. |
| `chaotic-pfc run analysis plot-chaotic-density` | Densidade de caos: concordância entre configurações. |
| `chaotic-pfc run analysis export-tables` | Exporta tabelas LaTeX bilíngues (top-k, rankings, sweet spots, Kaiser consolidado) para PFC/publicação. |
| `chaotic-pfc run paper-figures`      | Figuras SIMAC e JCIS em tamanho final de impressão. |
| `chaotic-pfc run all`                | Pipeline completo, em ordem. |

## Testes

Execute a suíte completa:

```bash
pytest
```

Exclua testes lentos durante o desenvolvimento:

```bash
pytest -m "not slow"
```

Ou use o Makefile:

```bash
make test          # suíte completa
make test-fast     # exclui testes lentos
make check-all     # lint + format + typecheck + testes rápidos
```

## Comandos do Makefile

| Comando | Ação |
|--------|------|
| `make setup` | Cria o venv, instala os extras dev/docs e os hooks do pre-commit |
| `make install` | Instala o pacote com as dependências de desenvolvimento e Numba |
| `make test` | Executa a suíte completa de testes |
| `make test-fast` | Executa testes excluindo os lentos |
| `make check-all` | Executa todas as verificações (lint + format + typecheck + testes rápidos) |
| `make check-paper` | Audita as fontes do manuscrito JCIS contra o repositório |
| `make check-venv` | Falha com mensagem clara quando o virtualenv do projeto está ausente |
| `make lint` | Executa o linter Ruff |
| `make format` | Aplica o Ruff auto-format |
| `make format-check` | Verifica a formatação sem alterar arquivos |
| `make typecheck` | Verificador estático mypy |
| `make docs` | Compila documentação Sphinx HTML (inglês) |
| `make docs-pt` | Compila documentação Sphinx HTML (português) |
| `make docs-all` | Compila documentação Sphinx HTML (ambos os idiomas) |
| `make docs-strict` | Compila a documentação com `-W -n` e roda os doctests |
| `make docs-i18n-check` | Falha quando um catálogo pt-BR narrativo está desatualizado ou não traduzido |
| `make docs-pdf` | Compila documentação Sphinx PDF (inglês) |
| `make docs-pdf-pt` | Compila documentação Sphinx PDF (português) |
| `make docs-epub` | Compila documentação Sphinx EPUB (inglês) |
| `make docs-epub-pt` | Compila documentação Sphinx EPUB (português) |
| `make paper-pdf` | Compila o PDF do manuscrito JCIS com cache limpo de conversão SVG |
| `make paper-diff` | Compila um PDF de latexdiff contra `BASE` (`make paper-diff BASE=<commit> NAME=<label>`); o estado base do manuscrito é o pai do commit que importou o manuscrito revisado do Overleaf, obtido pelo assunto com `git log --grep='from Overleaf'` |
| `make jcis-figures` | Regenera as figuras do JCIS não produzidas por outros comandos |
| `make benchmark` | Benchmarks de performance |
| `make pre-commit` | Executa todos os hooks de pre-commit |
| `make clean` | Remove artefatos de build e cache |
| `make help` | Mostra todos os comandos |

## Ferramentas de artigo e análise

A ferramenta do manuscrito e das varreduras vive no pacote e é conduzida pela
CLI:

| Comando | Finalidade |
|---------|------------|
| `chaotic-pfc paper numbers` | Recalcula cada número do manuscrito e emite JSON: `chaotic-pfc paper numbers --sweeps data/sweeps --json numbers.json`. |
| `chaotic-pfc paper audit` | Confere `articles/jcis/article.tex` com a bibliografia, as figuras e as tabelas de identidade (`make check-paper`). |
| `chaotic-pfc paper figures` | Gera as figuras do JCIS não produzidas em outro lugar (`make jcis-figures`). |
| `chaotic-pfc sweeps regenerate` | Recalcula os checkpoints versionados de `data/sweeps/` e reescreve o manifesto `SHA256SUMS`. |
| `chaotic-pfc sweeps compare` | Compara dois diretórios de varredura arquivo a arquivo (igualdade bit a bit após uma refatoração). |
| `chaotic-pfc sweeps stats` | Estatísticas por configuração lidas dos checkpoints `.npz` (CSV). |
| `tools/check_pt_br_translations.sh` | Verifica os catálogos pt-BR da documentação narrativa (ferramenta de documentação). |

`articles/jcis/article.pdf` é um artefato derivado e **versionado**, construído
de forma reprodutível por `make paper-pdf`, que o compila dentro da imagem
fixada do TeX Live `texlive/texlive@sha256:acd65bd2…` (TeX Live 2026, com o
Inkscape instalado no contêiner). Seu timestamp segue o último commit que tocou
`articles/jcis/article.tex`, `articles/jcis/references.bib` ou
`articles/jcis/Figures`, de modo que reconstruir o mesmo commit produz um PDF
idêntico. `make paper-pdf` exige Docker ou Podman (verificado por `make setup`);
se nenhum estiver instalado, ele falha e aponta para `make paper-pdf-local`, que
produz uma pré-visualização rápida com o TeX Live do sistema em
`articles/jcis/build/` (ignorado pelo git, nunca versionado). O job de CI
*Reprodutibilidade do PDF do manuscrito* reconstrói o PDF na mesma imagem fixada
e exige que ele seja idêntico byte a byte ao arquivo versionado. Outras
distribuições do TeX Live **não** são idênticas byte a byte: pacotes de fontes
diferentes dão a mesma saída visível mas bytes diferentes e até um mapeamento
`pdftotext` diferente, de modo que apenas a imagem fixada é autoritativa.

As tabelas LaTeX escritas por `chaotic-pfc run analysis export-tables` (e por
`chaotic-pfc run all`) são versionadas em `data/analysis_output/tables/{pt,en}/`
como a saída de referência da etapa de análise.

### Escopo

* A maquinaria de Lyapunov é para **mapas com Jacobiana analítica** (a família de
  Hénon aqui usada). Para expoentes de Lyapunov a partir de uma série temporal,
  use uma biblioteca dedicada, como [nolds](https://github.com/CSchoel/nolds).
* A varredura de parâmetros cobre **apenas filtros FIR**; filtros IIR são
  trabalho futuro.
* Os artefatos binários versionados (`data/sweeps/*.npz`, os PDFs do manuscrito
  e os arquivos `.docx` do SIMAC) são **canônicos**: regenere-os com a CLI em
  vez de editá-los à mão.

### Convenções da CLI

Todo comando aceita as flags globais `--quiet`/`-q`, `--verbose`/`-v`,
`--debug` (ou `$CHAOTIC_PFC_DEBUG=1`, que mostra o traceback completo),
`--color {auto,always,never}` (um valor explícito tem precedência; `auto`
respeita `$NO_COLOR`) e `--no-progress`. Operações longas imprimem um contador
`index/total` no **stderr**, apenas em um terminal e nem com `--quiet` nem com
`--no-progress`. `sweeps regenerate --dry-run` lista o que seria recalculado sem
escrever nada.

### Migrando de 0.8 para 0.9

A API da 0.9 renomeia vários parâmetros (por exemplo `a`/`b` → `alpha`/`beta`
nos mapas e nas funções de comunicação, `orders`/`cutoffs` →
`num_taps_grid`/`cutoff_grid` na varredura e nas funções de plotagem,
`QuickSweepParams.orders_*` → `.num_taps_grid_*`), renomeia o `lyapunov_max` 4-D
para `lyapunov_max_pole_filtered` e faz `classify` devolver códigos `int64`. Os
campos sem uso de `SweepConfig` `order_lo`, `order_hi`, `default_window`,
`default_filter_type` e `fig_fmts` foram removidos; eles não eram lidos pelo
código de varredura nem de plotagem. A tabela completa antigo→novo está no
[CHANGELOG](./CHANGELOG.md#unreleased).

## Documentação

A documentação completa está disponível em
[chaotic-pfc.readthedocs.io](https://chaotic-pfc.readthedocs.io/)
em inglês e português (Brasil), com formatos para download: PDF, EPUB e
HTMLZip.

Compile a documentação HTML localmente:

```bash
pip install -e ".[docs]"
cd docs
make html
```

Abra `docs/_build/html/index.html` no navegador. Cada módulo gera
automaticamente uma página de referência da API a partir das docstrings
no estilo NumPy.

## Desenvolvimento

Ative os hooks de pre-commit para que o Ruff execute automaticamente a
cada `git commit`:

```bash
pre-commit install
```

Execute todos os hooks manualmente (útil após `pre-commit autoupdate`
ou antes de push):

```bash
pre-commit run --all-files
```

## Como citar

Se você utilizar o chaotic-pfc em sua pesquisa, por favor cite:

```bibtex
@software{chaoticPFC2026,
  author    = {Silva, Kau\^e de Souza and Pereira, Roger Freitas and
               Soares, Marcos Felipe Correa and Santos, Guilherme Rodrigues dos and
               Borges, Vin\'icius da Silva},
  title     = {chaotic-pfc: Parametric Characterization of the Filtered
               H\'enon Map},
  year      = {2026},
  publisher = {Zenodo},
  version   = {0.8.0},
  doi       = {10.5281/zenodo.22740317},
  url       = {https://doi.org/10.5281/zenodo.22740317},
  note      = {BSD-3-Clause license}
}
```

## Licença

Distribuído sob os termos da Licença BSD 3-Clause. Veja
[LICENSE](LICENSE) para o texto completo.

## Autores

Desenvolvido por alunos da **Faculdade Engenheiro Salvador Arena (FESA)**.
Veja [AUTHORS](AUTHORS) para a lista completa de contribuidores.
