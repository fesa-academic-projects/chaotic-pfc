# Pendências do FTT

Estado aprovado até o commit `3a9348c`, no branch `feat/ftt`.
O PDF local tem 21 páginas e não é versionado.

## Seções pendentes

- Introdução.
- Resumo e abstract.
- Metodologia.
- Limitações.
- Considerações finais.
- Capa.

## Meta de páginas

A definir. Hoje o esqueleto compila com 21 páginas.

## check-paper-ftt

O alvo `make check-paper-ftt` encontra 26 números não casados no texto completo.
Todos vêm do texto herdado do PFC. As três seções centrais já estão com zero
números não casados quando o checker é restrito a elas.

## Precisão dos desvios

Padronizar os desvios de sementes em uma casa decimal no texto, por exemplo
`116,0 ± 1,8`. Os rótulos podem continuar com mais casas.

## Leitura aprovada dos platôs

- Passa-baixas: platô de 16 a 17. A diferença entre 17 e 16,5 também fica dentro
  de 1 desvio combinado. A queda fica resolvida em 17,5.
- Passa-altas: platô de 15 a 15,5. As quedas ficam resolvidas em 16 e em 16,5.
- Passa-faixa: platô de 15 a 16,5. Nada fica resolvido pelas sementes.
- Rejeita-faixa: queda monotônica resolvida desde βK = 0,5. A retangular
  (βK = 0, 116,0 ± 1,8 nas sementes do JCIS) supera todos os valores de Kaiser.
- βK = 16 global fica dentro dos platôs de passa-baixas e de passa-faixa e abaixo
  do platô de passa-altas.

## Correções da banca do PFC

A preencher.
