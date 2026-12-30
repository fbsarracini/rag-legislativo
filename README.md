# RAG Legislativo

Sistema que coleta as proposições apresentadas na Câmara dos Deputados, organiza os dados e
responde perguntas em português, com link para a fonte oficial.

É um projeto de estudo de RAG (*Retrieval-Augmented Generation*), feito para rodar em casa.

> Projeto apresentado não é lei: ele ainda precisa ser analisado e aprovado.

## O que ele faz

- **Coleta** deputados, partidos, proposições (PL, PEC, PLP, PDL), autores, situação e o texto
  dos PDFs.
- **Organiza** os textos: remove ruído, divide a lei por artigo e a justificativa por
  significado, e registra o partido do autor na data do protocolo.
- **Busca** por significado (BGE-M3) e por palavra exata (BM25), com fusão RRF e re-ranking
  com ColBERT.
- **Responde** perguntas em português, pelo terminal ou pela API.
- **Gera um relatório mensal** com totais, rankings, assuntos e projetos mais avançados.

## Como funciona

```
API da Câmara ──> Postgres ──> chunking + embeddings ──> Qdrant

pergunta ──> Sistema ──> Groq (interpreta: devolve um JSON)
                │
                ▼
         Sistema decide
                │
                ├── contagem, lista, situação ──> Postgres ──> resposta
                │
                └── assunto ──> Qdrant (busca os trechos)
                                   │
                                   ▼
                                Postgres (dados atuais)
                                   │
                                   ▼
                                Groq (escreve) ──> resposta + fontes
```

O **Postgres** é a fonte da verdade. O **Qdrant** é um índice que pode ser recriado a partir
dele.

## Tecnologias

Python 3.12, uv, Typer, FastAPI, SQLAlchemy, Alembic, Postgres, Qdrant, Docker,
sentence-transformers (BGE-M3) e Groq (`openai/gpt-oss-120b`).

## Requisitos

- Linux ou WSL2
- [uv](https://docs.astral.sh/uv/) e Docker
- Uma chave da [Groq](https://console.groq.com)
- GPU NVIDIA recomendada (desenvolvido em uma RTX 3060 de notebook). Sem ela, a indexação
  fica bem mais lenta.
- Espaço em disco: cerca de 2,5 GB de índice por mês de dados, além do modelo (~2,3 GB) e das
  bibliotecas

## Instalação

```bash
uv sync
cp .env-sample .env      # preencha os valores de acordo
make up                  # sobe o Postgres e o Qdrant
make migrate             # cria as tabelas
make status              # deve mostrar "ok" nos dois bancos
```

## Primeira carga

```bash
make deputies                  # deputados e partidos
make sync month=2026-11        # coleta e indexa o mês
make topics month=2026-11      # classifica os assuntos
make report month=2026-11      # gera reports/2026-11.md
```

Na primeira indexação, o modelo de embeddings é baixado. A classificação de assuntos respeita
os limites da Groq e leva alguns minutos.

## Perguntas

```bash
uv run rag ask "o que foi proposto sobre notícias falsas?"
uv run rag ask "quantos PLs o PT apresentou em novembro de 2026?"
uv run rag ask "como está o PL 5742/2026?"
```

Para ver só os trechos encontrados, sem a Groq:

```bash
uv run rag search "transporte escolar na zona rural" --party PT
```

## API

```bash
make api
```

A documentação fica em `http://localhost:8000/docs`.

| Método | Rota | O que faz |
|---|---|---|
| GET | `/health` | Verifica se a API está no ar |
| GET | `/v1/politicians?name=` | Busca deputados pelo nome |
| GET | `/v1/politicians/{id}/propositions` | Proposições de um deputado |
| GET | `/v1/parties/{sigla}/propositions` | Proposições de um partido |
| POST | `/v1/answer` | Pergunta em português |

```bash
curl -X POST http://localhost:8000/v1/answer \
  -H "Content-Type: application/json" \
  -d '{"question": "o que foi proposto sobre notícias falsas?"}'
```

A API não tem autenticação.

## Rotina mensal

Por volta do dia 5, para fechar o mês anterior:

```bash
make backup                    # copia o Postgres para /mnt/g/backup
make reset-index               # apaga só o índice do Qdrant
make sync month=AAAA-MM
make topics month=AAAA-MM
make report month=AAAA-MM
```


## Desenvolvimento

```bash
make lint
make test
make evaluate            # compara os modos de busca e salva em evaluation/results/
uv run rag evaluate      # só o resumo, sem salvar
```

Respostas ao usuário em português.

## Limitações

- Só a Câmara dos Deputados. O Senado ainda não foi incluído.
- A base cobre apenas os meses coletados.
- Respostas e assuntos são gerados por IA e podem conter erros. Confira na fonte oficial.
- As perguntas, as ementas e os trechos consultados são enviados à Groq.

## Próximos passos

- [ ] Incluir o Senado
- [ ] Calcular o ColBERT na hora da pergunta, para reduzir o índice ?
- [ ] Melhorar a limpeza de pontilhado nos textos
- [ ] Acrescentar perguntas em `evaluation/questions.json`

## Fonte dos dados

[Dados Abertos da Câmara dos Deputados](https://dadosabertos.camara.leg.br).
