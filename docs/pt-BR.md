# ECGathlon em português

## Para avaliar uma nova LLM

Comece pelo [procedimento de avaliação](study.md). Instale o ambiente de pesquisa com Python 3.12 e `python -m pip install -r requirements-study.txt ".[research]"`. Rode os testes sintéticos com `python -m unittest discover -s tests`. O comando `ecgathlon-study template` mostra os campos de configuração. A rotina `build` gera as imagens com novos identificadores. A etapa `freeze` registra os arquivos e as regras. A etapa `run` usa apenas visão direta. O organizador executa `score` após receber a confirmação dos arquivos. O modo `--dry` em `freeze` simula abstenções e dispensa um servidor.

Este protocolo avalia concordância com medidas de referência. Para as dez provas, siga o protocolo de interpretação. Não some métricas de painéis diferentes. Consulte o [mapa de relato em saúde](health.md) e o [guia de governança, leitores independentes e teste externo](governance.md). Registre as decisões e o conhecimento prévio antes da coleta. Guarde mapas, gabaritos, imagens e respostas em ambiente restrito.


A pergunta central é se o modelo mede o traçado que recebeu. Se dois exames têm os mesmos códigos diagnósticos, ele consegue distinguir qual conjunto de medidas pertence a cada pessoa?

## Primeira execução

Após clonar o repositório, abra a pasta do projeto em um ambiente Python 3.10 ou mais recente.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[research]"
ecgathlon-c4 demo
ecgathlon demo --out ../ecgathlon-smoke
python -m unittest discover -s tests
```

As duas demonstrações geram sinais artificiais temporários. O segundo comando de demonstração produz um placar em `../ecgathlon-smoke/scorecard.html`. Os resultados servem para validar a instalação.

## O que cada número responde

| Métrica | Pergunta |
| --- | --- |
| C₄ | Em cada campo, a estimativa está mais perto do valor da própria pessoa que do valor de outra com os mesmos códigos? |
| C₄ operacional | Quanto resta desse desempenho quando a abstenção recebe zero? |
| M₄ | Em quantos ECGs as quatro medidas estão simultaneamente dentro das tolerâncias? |
| J | Nos casos elegíveis, as medidas e a lista completa de códigos estão corretas no mesmo exame? |
| Índice 1.1 | Qual é a média ponderada das dez provas nas quatro condições de qualidade? |

Um leitor que se abstém sempre faz 0,50 em C₄ e zero em C₄ operacional. Acertar apenas a frequência e manter os outros campos constantes pode chegar a 0,625. No outro extremo, o próprio gabarito pode ficar abaixo de 1 quando há empates entre referências. O índice 1.1 usa pontos de 0 a 100. Interpretá-lo como porcentagem de diagnósticos corretos levaria a conclusões erradas.

## Como organizar um estudo

1. Defina o protocolo, as exclusões por paciente e a configuração do leitor antes de abrir o teste.
2. Mantenha as bases, identificadores locais e gabaritos fora do repositório. Prepare o material com o [contrato de dados](data.md).
3. Envie ao leitor apenas as entradas permitidas em cada prova. O [C₄](c4.md) usa quatro painéis sem idade ou sexo. A [interpretação 1.1](interpretation.md) fornece ambos os metadados.
4. Congele as previsões antes de corrigir. Informe cobertura, estimativa pontual, incerteza, protocolo e controles. Mantenha separadas as [tarefas adicionais](extensions.md).
5. Trate o Dev100 como desenvolvimento. Para uma conclusão confirmatória, defina e preserve uma coorte independente.

A demonstração local dispensa chaves de API, contas de nuvem e GPU. Os arquivos necessários para reconstruir os painéis originais permanecem com o organizador.
