# ECGathlon em português

[Ranking das dez provas](https://fmenegui.com/ECGathlon/?lang=pt#leaderboard) · [Exemplos interativos](https://fmenegui.com/ECGathlon/?lang=pt#examples) · [Documentação](README.md)

O ECGathlon avalia a leitura de ECGs de 12 derivações por modelos de IA. Escolha o protocolo conforme a pergunta.

| Estudo | O que mede | Guia |
| --- | --- | --- |
| Interpretação 1.1 | Dez provas em 537 ECGs. Cada prova vale 10% da nota geral. | [Provas e pontuação](interpretation.md) |
| Dev100 | Concordância por paciente e acerto conjunto de quatro medidas em 100 ECGs. | [Medição](c4.md) |
| Predição | Tarefas adicionais com critérios de inclusão próprios. | [Extensões](extensions.md) |

Interpretação 1.1 e Dev100 são estudos exploratórios com 49 exames em comum. Não combine as notas. O [registro confirmatório](https://github.com/fmenegui/ECGathlon/blob/registry/ecg-sap-v2-20261231/ECG_SAP_v2.sha256) publica apenas os hashes do plano, da lista de pares e dos prompts.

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

## Avaliar um modelo novo

Para as dez provas, use o [piloto de campos nomeados](named-v2.md). Para medir a concordância por paciente, consulte o [procedimento controlado](study.md). A simulação com `--dry` dispensa o servidor. Verifique as [recomendações de relato em saúde](health.md) e as [regras de governança](governance.md) antes de interpretar os resultados.
