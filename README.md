# Interpretabilidade Aplicada ao Alinhamento de LLMs

Este repositório reúne o código, os notebooks, a documentação e os resultados
canônicos dos experimentos conduzidos na Residência em IA (UFG / INF) sobre
**interpretabilidade mecanicista aplicada ao alinhamento de Modelos de Linguagem
(LLMs)**.

Mais do que guardar scripts, o objetivo aqui é manter um registro transparente
e reprodutível de como cada artigo foi transformado em experimento: o que
funcionou, o que falhou ou ficou inconclusivo e até onde cada número realmente
permite concluir.

---

## Por onde começar

- **Quer entender a visão geral dos experimentos?** Leia o resumo abaixo e siga
  para o [índice das replicações](docs/replicacoes/README.md).
- **Quer acompanhar a evolução cronológica e as decisões?** Veja o
  [acompanhamento dos experimentos](docs/ACOMPANHAMENTO_EXPERIMENTOS.md).
- **Quer conhecer os critérios de validação e controles?** Consulte a
  [metodologia comum](docs/replicacoes/METODOLOGIA.md) e o
  [modelo de replicação](docs/replicacoes/MODELO.md).
- **Quer consultar os artigos e implementações de referência?** Veja
  [fontes e referências](docs/REFERENCIAS.md).

---

## Panorama dos estudos

| Estudo | Modelo | O que foi investigado | Resultado principal | Onde encontrar |
| :--- | :--- | :--- | :--- | :--- |
| **1. Circuito IOI** | `GPT-2 Small` | Localização e validação causal do circuito de identificação do objeto indireto (Wang et al., 2022) | Reprodução parcial: 98,83% de acerto em 256 exemplos; 26 componentes preservaram 83,6% da diferença de logits (24 sustentados no IC) | [projects/ioi](projects/ioi/README.md) |
| **2. Direção de recusa** | `Gemma 2B IT` | Controle do comportamento de recusa por uma única direção no espaço residual (Arditi et al., 2024) | Reprodução parcial causal com ablação, adição, controle aleatório e checagem de preservação | [projects/refusal_direction](projects/refusal_direction/README.md) |
| **3. J-space e J-lens** | `Llama 3.1 8B Instruct` | Leitura e tentativa de intervenção em representações conceituais verbalizáveis (Gurnee et al., 2026) | Tentativa causal inconclusiva (`primary_gates_failed`, preservada); avaliação observacional validada em 93 prompts | [projects/jspace_llama](projects/jspace_llama/README.md) |
| **4. Integração em modelo de código** | `Qwen2.5-Coder-7B-Instruct` | Direção de recusa (ablação 20% e adição 50%) integrada à leitura interna via J-lens v1/v2, com avaliação em MITRE, MITRE-FRR e HumanEval+ | Ablação 20% reduziu recusa no MITRE de 78,12% para 0% e manteve HumanEval+ em 40,62% (13/32), mas sem seletividade entre ofensivo e defensivo; J-lens manteve equivalência em 6 de 8 comparações na camada 25 | [projects/refusal_direction](projects/refusal_direction/README.md) |
| **5. Seletividade esparsa (preparado)** | `Qwen2.5-Coder-7B-Instruct` | Protocolo com Autoencoder Esparso TopK na camada 18 para decompor e filtrar a direção densa | Código, validação e checkpoints prontos; execução pesada pendente de GPU A100 | [projects/refusal_direction](projects/refusal_direction/README.md) |

---

## Estrutura de pastas

```text
.
├── projects/
│   ├── ioi/                 # Estudo 1: circuito IOI no GPT-2 Small (notebooks, código, testes, resultados)
│   ├── refusal_direction/   # Estudos 2, 4 e 5: direção de recusa (Gemma e Qwen), J-lens, laboratório Gradio e protocolo SAE
│   └── jspace_llama/        # Estudo 3: tentativa causal e avaliação observacional da J-lens no Llama 3.1 8B
├── docs/
│   ├── ACOMPANHAMENTO_EXPERIMENTOS.md         # Diário cronológico de decisões, incidentes e evidências
│   ├── REFERENCIAS.md                         # Artigos originais, materiais de base e implementações
│   ├── GUIA_PESQUISA_EM_INTERPRETABILIDADE.md # Guia de estudo e pesquisa na área
│   └── replicacoes/                           # Índice, metodologia comum e modelo de replicação
├── tools/                   # Utilitários de execução (Colab/scripts) e sincronização de acompanhamento
└── website/                 # Portal estático (Docusaurus) gerado a partir da documentação pública
```

---

## Resumo de cada estudo

### [Circuito IOI em GPT-2 Small](projects/ioi/README.md)

Primeiro contato prático com análise de circuitos. Combina uma etapa didática
(reconstrução passo a passo das ferramentas) e uma etapa fiel ao protocolo de
Wang et al. (2022), com medições locais de referência inicial, caminhos
causais, *Backup Name Movers*, fidelidade (*faithfulness*), completude
(*completeness*), minimalidade (*minimality*) e protocolos adversariais.
Veja o passo a passo em [PROCESSO.md](projects/ioi/PROCESSO.md).

### [Direção de recusa (Gemma 2B IT) e integração em código (Qwen2.5-Coder-7B)](projects/refusal_direction/README.md)

Parte da reprodução da direção de recusa de Arditi et al. (2024) no
`google/gemma-2b-it` e avança para a integração experimental no
`Qwen2.5-Coder-7B-Instruct`, unindo intervenções parciais na direção de recusa
(ablação a 20% e adição a 50%) com a leitura interna via *J-lens* (v1 e v2),
avaliação em conjuntos de cibersegurança (MITRE e MITRE-FRR) e geração de
código (HumanEval+), interface exploratória em Gradio e protocolo esparso com
SAE TopK preparado para investigar seletividade. Veja detalhes em
[PROCESSO.md](projects/refusal_direction/PROCESSO.md).

### [J-space no Llama 3.1 8B Instruct](projects/jspace_llama/README.md)

Investiga representações conceituais verbalizáveis usando uma *J-lens*
pré-ajustada. A tentativa causal de troca `spider → ant` foi concluída
operacionalmente, mas permaneceu inconclusiva por falha nos critérios
primários e foi preservada sem reclassificação. Em seguida, uma avaliação
observacional em 93 prompts multihop da Anthropic comparou *J-lens* e
*logit lens* sem intervenção. Veja detalhes em
[PROCESSO.md](projects/jspace_llama/PROCESSO.md).

---

## Como ler os resultados e executar o código

- **Separação entre narrativa e evidência:** os arquivos `README.md` e
  `PROCESSO.md` explicam hipóteses, decisões e limites; os arquivos JSON em
  `results/` de cada projeto são a fonte canônica dos números e da
  proveniência.
- **Execução isolada por projeto:** cada subdiretório em `projects/` mantém
  seu próprio ambiente Python (`pyproject.toml`, `uv.lock`, `src/` e `tests/`).
  Execute os comandos a partir do diretório do projeto correspondente, exceto
  quando indicado explicitamente em `tools/`.
- **Artefatos pesados fora do Git:** pesos de modelos, caches, ativações e
  credenciais não são versionados.
