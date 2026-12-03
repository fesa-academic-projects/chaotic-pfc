# Item 13: BER do enlace com filtro

## Método

- Mensagem: 50.000 bits pseudoaleatórios, semente 42, antipodal NRZ, 20
  amostras por bit, 1.000.300 amostras.
- Filtro do enlace: passa-baixas de Hamming, 9 coeficientes, corte 0,52π,
  o mesmo no transmissor e no receptor.
- Canal: FIR de Hamming, 201 coeficientes, atraso de grupo de 100 amostras,
  sem ruído.
- Cortes do canal: 0,99, 0,90, 0,80, 0,70, 0,60, 0,55, 0,50 e 0,45 (em π).
- Resolução do filtro: ponto flutuante, 16, 12 e 8 bits, ponto fixo com escala
  pelo maior coeficiente.
- BER: fração de bits cujo sinal médio nas 20 amostras difere do bit
  transmitido, descartados o transitório de 200 amostras e o atraso de 100
  amostras. Resolução de 2×10⁻⁵.
- Sincronização: máximo de |x3(n−100) − x3_hat(n)| a partir de n0 = 200;
  sincroniza quando fica abaixo de 10⁻³.

## Resultados

| Corte | flutuante | 16 bits | 12 bits | 8 bits |
|---|---:|---:|---:|---:|
| 0,99 | <2×10⁻⁵ | <2×10⁻⁵ | <2×10⁻⁵ | <2×10⁻⁵ |
| 0,90 | <2×10⁻⁵† | <2×10⁻⁵† | <2×10⁻⁵† | <2×10⁻⁵† |
| 0,80 | <2×10⁻⁵† | <2×10⁻⁵† | <2×10⁻⁵† | <2×10⁻⁵† |
| 0,70 | <2×10⁻⁵† | <2×10⁻⁵† | <2×10⁻⁵† | <2×10⁻⁵† |
| 0,60 | <2×10⁻⁵† | <2×10⁻⁵† | <2×10⁻⁵† | <2×10⁻⁵† |
| 0,55 | 6,14×10⁻³† | 5,86×10⁻³† | 6,44×10⁻³† | 5,52×10⁻³† |
| 0,50 | 2,88×10⁻¹† | 2,86×10⁻¹† | 2,86×10⁻¹† | 2,85×10⁻¹† |
| 0,45 | 3,65×10⁻¹† | 3,63×10⁻¹† | 3,64×10⁻¹† | 3,67×10⁻¹† |

† erro de sincronização máximo ≥ 10⁻³.

## Leitura

- Até 0,60π a BER fica abaixo de 2×10⁻⁵, apesar de o critério estrito de
  sincronização falhar a partir de 0,90π.
- Em 0,55π a BER sobe para a ordem de 10⁻³; em 0,50π e 0,45π, para a ordem de
  10⁻¹.
- O corte de 0,50π fica abaixo do corte do filtro do enlace, 0,52π.
- A quantização de 8 bits não muda a ordem de grandeza. A maior diferença
  absoluta entre as quatro resoluções é 4,1×10⁻³, em 0,45π.

## Tempo e verificação

- 32 cenários em 277,6 s, cerca de 4 min 38 s.
- `make pfc-check`: 0 tokens não casados.
- Artigo: 29 páginas.

## Arquivos

- `articles/pfc/tools/medir_enlace.py`
- `data/analysis_output/enlace/ber.json`
- `data/analysis_output/enlace/ber.csv`
- `data/analysis_output/enlace/README.md`
