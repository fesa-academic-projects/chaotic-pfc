# chaotic-pfc

<p align="right">
  <strong>🇧🇷 Português (Brasil)</strong> |
  <strong><a href="./README.md">🇺🇸 English</a></strong>
</p>

[![CI](https://github.com/fesa-academic-projects/chaotic-pfc/actions/workflows/ci.yml/badge.svg)](https://github.com/fesa-academic-projects/chaotic-pfc/actions/workflows/ci.yml)
[![Documentation Status](https://readthedocs.org/projects/chaotic-pfc/badge/?version=latest)](https://chaotic-pfc.readthedocs.io/)
[![Documentation Status: stable](https://readthedocs.org/projects/chaotic-pfc/badge/?version=stable)](https://chaotic-pfc.readthedocs.io/en/stable/)
[![Python](https://img.shields.io/badge/python-3.13%20%7C%203.14-blue)](https://www.python.org/)
[![codecov](https://codecov.io/gh/fesa-academic-projects/chaotic-pfc/branch/main/graph/badge.svg)](https://codecov.io/gh/fesa-academic-projects/chaotic-pfc)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![mypy: checked](https://img.shields.io/badge/mypy-checked-blue)](http://mypy-lang.org/)
[![License: BSD 3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22740317.svg)](https://doi.org/10.5281/zenodo.22740317)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18081/badge)](https://www.bestpractices.dev/projects/18081)

Sistema de comunicação digital caótico baseado em sincronização
Pecora-Carroll com mapa de Hénon filtrado por FIR.
Projeto de PFC (*Projeto Final de Curso*).

<p align="center">
  <img src="figures/sweeps/Hamming (lowpass)/fig2_classification_interleaved.svg" width="600" alt="Mapa de classificação de Lyapunov: Hamming passa-baixas">
</p>

<p align="center">
  <em>Classificação dos expoentes de Lyapunov por ordem e frequência de corte: não caótico (verde-azulado), caótico (roxo), divergente (cinza-claro).</em>
</p>

## Por onde começar

- **Pesquisa**: reproduza os checkpoints, números e manuscritos em [Pesquisa](#pesquisa).
- **Uso**: instale o pacote e execute os experimentos em [Uso](#uso).
- **Desenvolvimento**: configure as ferramentas, os testes e a estrutura em [Desenvolvimento](#desenvolvimento).

## Pesquisa

**Artefatos canônicos.** Os checkpoints versionados `data/sweeps/*.npz` e seu
manifesto `SHA256SUMS` são os dados canônicos da varredura. As tabelas LaTeX em
`data/analysis_output/tables/{pt,en}/` são a saída de referência da análise. Os
PDFs dos artigos são entregas versionadas. Os PDFs do SIMAC são o registro
oficial; os `.docx` são reconstruções pesquisáveis em texto, e os quatro
artefatos do SIMAC estão fixados por `articles/simac/SHA256SUMS`. Regenere os
binários canônicos com a CLI em vez de editá-los à mão.

**Reproduzir a varredura.** O pacote é instalável e expõe uma CLI unificada; a
varredura é compilada em JIT com Numba e paralelizada sobre a grade de ordem e
frequência de corte. Os checkpoints versionados são regenerados e comparados
com:

```bash
chaotic-pfc checkpoints regenerate --src data/sweeps --dst /tmp/regen
chaotic-pfc checkpoints compare --old data/sweeps --new /tmp/regen
chaotic-pfc checkpoints stats
make regen-sweeps
```

O `checkpoints stats` imprime as tabelas por configuração; acrescente
`--csv CAMINHO` para gravar também o CSV. O cross-check de `tab:best` só roda
quando `--tex CAMINHO` é informado.

Reproduzir os checkpoints byte a byte exige Numba (`pip install -e '.[fast]'`);
sem ele os expoentes são estatisticamente equivalentes, mas não idênticos, com
|Δλ₁| ≤ 3,9×10⁻³ na varredura de referência (veja
[as notas do algoritmo](https://chaotic-pfc.readthedocs.io/pt-br/latest/source/algorithms/sweep.html)). O `make regen-sweeps` recalcula
`data/sweeps/` em `/tmp/chaotic-pfc-sweeps` e compara o resultado com a árvore
canônica.

**Números e manuscritos.**

| Comando | Finalidade |
|---|---|
| `chaotic-pfc paper numbers` | Recalcula cada número do manuscrito: `chaotic-pfc paper numbers --sweep-dir data/sweeps --json numbers.json`. |
| `chaotic-pfc paper audit` | Confere `articles/jcis/article.tex` com a bibliografia, as figuras e as tabelas de identidade. |
| `chaotic-pfc paper figures` | Gera as figuras do JCIS não produzidas em outro lugar (`make jcis-figures`). |
| `make check-paper` | Audita as fontes do JCIS contra o repositório. |
| `make pfc-check` | Recalcula e confere os números e diagramas do PFC. |
| `make check-paper-ftt` | Audita os números do FTT contra os rótulos do artigo. |

| Caminho | O que é | Como compila |
|---|---|---|
| `articles/pfc` | Artigo do PFC, em português. | `make pfc-pdf` (XeLaTeX e biber), ou `cd articles/pfc && latexmk -pdfxe artigo.tex`. |
| `articles/jcis` | Artigo do JCIS, em inglês. | `make paper-pdf` (imagem fixada do TeX Live). |
| `articles/simac` | Registro congelado do VIII SIMAC. | Sem build; os PDFs são oficiais e `cd articles/simac && sha256sum -c SHA256SUMS` confere os artefatos. |
| `articles/ftt` | Artigo do FTT em andamento. | `cd articles/ftt && latexmk -pdfxe artigo.tex`; `make check-paper-ftt` audita os números. |

**PDF reproduzível.** `articles/jcis/article.pdf` é versionado e construído por
`make paper-pdf` na imagem fixada `texlive/texlive@sha256:acd65bd2...` (TeX Live
2026 com Inkscape). O timestamp segue o último commit que tocou as fontes do
JCIS, então o mesmo commit gera bytes idênticos. `make paper-pdf-local` cria uma
prévia com o TeX Live do sistema em `articles/jcis/build/` (ignorado pelo git).
O CI reconstrói na mesma imagem e exige identidade byte a byte; outras
distribuições do TeX Live não são idênticas. `make paper-diff BASE=<commit>
NAME=<label>` gera um PDF de latexdiff.

**Validação e escopo.** A implementação de Lyapunov é validada contra Wolf et
al. (1985) e Sprott (2003) para o mapa de Hénon generalizado (α=1,4, β=0,3,
equivalente ao mapa padrão), com erros relativos abaixo de 0,35%. A identidade
λ₁ + λ₂ = ln|β| vale em precisão de máquina; veja [a página de validação](https://chaotic-pfc.readthedocs.io/pt-br/latest/validation.html). A
maquinaria é para mapas com Jacobiana analítica (a família de Hénon aqui). Para
expoentes de séries temporais, use uma biblioteca como
[nolds](https://github.com/CSchoel/nolds). A varredura cobre apenas filtros FIR;
IIR é trabalho futuro.

## Uso

**Instalação.** Requer Python 3.13 ou superior (SPEC 0).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,fast]"   # ferramentas de desenvolvimento + Numba

# ou: pip install -e ".[dev]"  # sem Numba

# ou: pip install --require-hashes -r requirements-lock.txt  # ambiente do CI
```

O `make paper-pdf` compila dentro da imagem fixada e precisa de Docker ou
Podman (verificado pelo `make setup`). O `make paper-pdf-local` usa o TeX Live
do sistema e precisa de pdflatex, bibtex, Inkscape e `-shell-escape`.

**Início rápido.** Execute o pipeline completo, um experimento ou a varredura:

```bash
chaotic-pfc run all --no-display
chaotic-pfc run attractors --save
chaotic-pfc run lyapunov --save --n-ci 20
chaotic-pfc run sweep compute --window hamming --filter lowpass
chaotic-pfc run sweep compute --window hamming --filter lowpass --quick
chaotic-pfc run sweep plot --window hamming --filter lowpass
```

Explore todos os comandos com `chaotic-pfc run --help` e as flags de cada
subcomando com `chaotic-pfc run <nome> --help`. O tutorial em
`examples/tour.ipynb` é um passo a passo de cerca de um minuto.

**Experimentos.**

| Subcomando | Descrição |
|---|---|
| `chaotic-pfc run attractors` | Retratos no espaço de fase das três variantes de Hénon. |
| `chaotic-pfc run sensitivity` | Sensibilidade às condições iniciais (SDIC). |
| `chaotic-pfc run comm-ideal` | Transmissor e receptor sobre um canal ideal. |
| `chaotic-pfc run comm-fir` | Sistema ponta a ponta com canal FIR. |
| `chaotic-pfc run comm-order-n` | Comunicação com mapa de ordem N filtrado. |
| `chaotic-pfc run lyapunov` | Espectros de Lyapunov: CI única e ensemble para sistemas 2-D e 4-D. |
| `chaotic-pfc run sweep compute` | Varredura paralela de Lyapunov sobre `(ordem × frequência de corte)`. |
| `chaotic-pfc run sweep plot` | Mapas de classificação a partir dos dados salvos. |
| `chaotic-pfc run sweep beta-sweep` | Varredura Kaiser β: agrega resultados de Lyapunov por β. |
| `chaotic-pfc run sweep plot-3d` | Volume 3-D interativo das varreduras Kaiser β via Plotly. |
| `chaotic-pfc run analysis` | Análise estatística dos resultados da varredura. |
| `chaotic-pfc run analysis plot-chaotic-map` | União binária das regiões caóticas entre varreduras. |
| `chaotic-pfc run analysis plot-chaotic-density` | Densidade de caos: concordância entre configurações. |
| `chaotic-pfc run analysis export-tables` | Exporta tabelas LaTeX bilíngues para o PFC e publicação. |
| `chaotic-pfc run paper-figures` | Figuras SIMAC e JCIS em tamanho final de impressão. |
| `chaotic-pfc run all` | Pipeline completo, em ordem. |

**API pública e extras.** O namespace `chaotic_pfc` reexporta os nomes listados em `__all__`, que
formam a API pública estável:

```python
from chaotic_pfc import run_sweep, henon_standard, fir_channel, LyapunovResult
from chaotic_pfc.plotting.volume3d import plot_3d_beta_volume  # [viz3d]
```

Módulos privados com prefixo underscore, como
`chaotic_pfc.sweep._kernel`, podem mudar sem aviso.

**Convenções da CLI.** Todo comando aceita `--quiet`/`-q`,
`--debug` (ou `$CHAOTIC_PFC_DEBUG=1`, que mostra o traceback completo), `--color
{auto,always,never}` (um valor explícito tem precedência; `auto` respeita
`$NO_COLOR`) e `--no-progress`. Operações longas imprimem um contador
`index/total` no stderr, apenas em terminal e nunca com `--quiet` ou
`--no-progress`. `checkpoints regenerate --dry-run` lista o que seria recalculado sem
escrever nada.

**Migrando de 0.8 para 0.9.** A API da 0.9 renomeia vários parâmetros (por
exemplo `a`/`b` → `alpha`/`beta` nos mapas e nas funções de comunicação,
`orders`/`cutoffs` → `num_taps_grid`/`cutoff_grid` na varredura e nas funções de
plotagem, `QuickSweepParams.orders_*` → `.num_taps_grid_*`), renomeia o
`lyapunov_max` 4-D para `lyapunov_max_pole_filtered` e faz `classify` devolver
códigos `int64`. Os aliases de palavra-chave da 0.8 `a=`, `b=`, `orders=` e
`cutoffs=` foram removidos. Os renomes mais usados são `Nitera` → `n_discard` na varredura,
`Nmap` → `n_map`, `SweepResult.h` → `SweepResult.lambda_max` e
`data_dir` → `sweep_dir`; a tabela `Renamed` completa está no CHANGELOG. O
`henon_fir_sequence` foi removido; use `henon_order_n` com
coeficientes FIR pré-calculados. O `load_sweep` não lê mais checkpoints
pickled legados, as chaves `coef`/`wcorte` nem `trust_legacy_pickle`: abra os
arquivos antigos com `chaotic-pfc 0.8` e salve de novo. Os campos sem uso de
`SweepConfig` `order_lo`, `order_hi`,
`default_window`, `default_filter_type` e `fig_fmts` foram removidos; eles não
eram lidos pelo código de varredura nem de plotagem. A tabela completa
antigo→novo está no [CHANGELOG](./CHANGELOG.md#unreleased).

**Documentação.** A documentação completa está em
[chaotic-pfc.readthedocs.io](https://chaotic-pfc.readthedocs.io/) em inglês e
português (Brasil), com formatos para download: PDF, EPUB e HTMLZip.

```bash
pip install -e ".[docs]"
cd docs
make html
```

Abra `docs/_build/html/index.html` no navegador. Cada módulo gera
automaticamente uma página de referência da API a partir das docstrings no
estilo NumPy. Os catálogos narrativos pt-BR são verificados por
`tools/check_pt_br_translations.sh`.

## Desenvolvimento

**Configuração.** O `make setup` cria o virtualenv, instala os extras de
desenvolvimento e documentação e instala os hooks do pre-commit.

```bash
make setup
pre-commit run --all-files
```

**Testes.**

```bash
pytest
pytest -m "not slow"
make test
make test-fast
make check-all
```

A regressão bit a bit da varredura é opt-in:

```bash
CHAOTIC_PFC_RUN_BASELINE=1 pytest tests/test_sweep_regressions.py
```

**Alvos do Makefile.**

| Alvo | Ação |
|---|---|
| `make setup` | Cria o venv, instala os extras dev/docs e os hooks do pre-commit. |
| `make test` | Executa a suíte completa de testes. |
| `make test-fast` | Executa testes excluindo os lentos. |
| `make check-all` | Executa lint, format, typecheck e testes rápidos. |
| `make docs-strict` | Compila a documentação com `-W -n` e roda os doctests. |
| `make check-paper` | Audita as fontes do JCIS. |
| `make pfc-check` | Recalcula e confere os números e diagramas do PFC. |
| `make paper-pdf` | Compila o PDF do JCIS na imagem fixada do TeX Live. |
| `make benchmark` | Executa os benchmarks de performance. |
| `make clean` | Remove artefatos de build e cache. |

O `make help` lista todos os alvos. Outros alvos incluem `install`, `lint`,
`format`, `format-check`, `typecheck`, `docs`, `docs-pt`, `docs-all`,
`docs-i18n-check`, `docs-pdf`, `docs-pdf-pt`, `docs-epub`, `docs-epub-pt`,
`paper-diff`, `jcis-figures`, `pre-commit`, `check-venv` e `check-paper-ftt`.

**Estrutura do projeto.**

```text
chaotic-pfc/
├── articles/       Artigos do PFC, JCIS, SIMAC e FTT
├── benchmarks/     Benchmarks de performance e baseline
├── data/           CSVs de Lyapunov, varreduras versionadas, tabelas de análise
├── docs/           Fontes Sphinx e catálogos pt-BR
├── examples/       tour.ipynb
├── figures/        Figuras SVG versionadas
├── src/chaotic_pfc/  Biblioteca: dynamics, comms, sweep, stats, plotting, checkpoints, cli
├── tests/          Testes unitários e de regressão
├── tools/          Ferramentas de documentação e manuscritos
├── Makefile, pyproject.toml, requirements-lock.txt
└── CONTRIBUTING.md, SECURITY.md, CHANGELOG.md
```

Veja [CONTRIBUTING.md](CONTRIBUTING.md) para o fluxo de contribuição e
[SECURITY.md](SECURITY.md) para a política de segurança.

## Como citar

Se você utilizar o chaotic-pfc em sua pesquisa, por favor cite:

```bibtex
@software{chaoticPFC2026,
  author    = {Freitas Pereira, Roger and
               de Souza Silva, Kau\^e and
               Correa Soares, Marcos Felipe and
               Rodrigues dos Santos, Guilherme and
               da Silva Borges, Vin\'icius},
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
