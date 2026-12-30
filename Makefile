.PHONY: up down ps logs psql api status test lint migration migrate deputies ingest authors details refresh texts sync parties index report topics evaluate

up:       ## sobe os bancos
	docker compose up -d

down:     ## remove os contêineres e mantém os dados
	docker compose down

ps:       ## mostra se estão rodando
	docker compose ps

logs:     ## acompanha os logs (Ctrl+C sai)
	docker compose logs -f

psql:     ## abre o terminal do Postgres
	docker compose exec postgres sh -c 'psql -U $$POSTGRES_USER -d $$POSTGRES_DB'

api:      ## sobe a API em modo de desenvolvimento
	uv run uvicorn rag_legislativo.api.main:app --reload --reload-dir src

status:   ## situação do projeto
	uv run rag status

test:     ## roda os testes
	uv run pytest -q

lint:     ## corrige e formata o código
	uv run ruff check --fix .
	uv run ruff format .

migration: ## gera uma migração: make migration m="create parties"
	uv run alembic revision --autogenerate -m "$(m)"

migrate:   ## aplica as migrações pendentes
	uv run alembic upgrade head

deputies:  ## busca e grava os deputados
	uv run rag deputies

ingest:    ## grava as proposições de um mês: make ingest month=2026-11
	@test -n "$(month)" || { echo "Usage: make ingest month=2026-11"; exit 1; }
	uv run rag ingest --month $(month)

authors:   ## busca os autores dos projetos pendentes
	uv run rag authors

details:   ## busca situação e link do texto dos projetos pendentes
	uv run rag details

refresh:   ## atualiza a situação de todos os projetos
	uv run rag details --refresh

texts:     ## baixa os PDFs pendentes e extrai o texto
	uv run rag texts

parties:   ## busca o histórico de partidos dos deputados
	uv run rag parties

index:     ## envia ao Qdrant o que é novo ou mudou
	uv run rag index

sync: ingest authors details texts parties index ## faz tudo de um mês: make sync month=2026-11

report:    ## gera o relatório do mês: make report month=2026-11
	uv run rag report $(month)

topics:    ## classifica os assuntos do mês: make topics month=2026-11
	uv run rag topics $(month)

evaluate:  ## compara os modos de busca e salva em evaluation/results/
	uv run rag evaluate --details --output evaluation/results
