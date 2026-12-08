CONFIG ?= config/local.yaml
PY     ?= python
export PYTHONPATH := src

.PHONY: setup data ingest search analytics api test go-test go-run demo clean

setup:            ## install with dev + cloud extras
	$(PY) -m pip install -e ".[dev,cloud]"

data:             ## generate the synthetic multi-format dataset
	$(PY) scripts/generate_sample_data.py sample_data

ingest:           ## run the ETL pipeline (incremental)
	$(PY) -m convokb.cli --config $(CONFIG) -v ingest

search:           ## example: make search Q="early termination fee waiver"
	$(PY) -m convokb.cli --config $(CONFIG) search "$(Q)"

analytics:        ## DuckDB on the lake
	$(PY) -m convokb.cli --config $(CONFIG) analytics intent_summary
	$(PY) -m convokb.cli --config $(CONFIG) analytics agent_talk_ratio

api:              ## REST API on :8000 (docs at /docs)
	CONVOKB_CONFIG=$(CONFIG) uvicorn convokb.api:app --reload

test:
	$(PY) -m pytest -q

go-test:
	cd go/lake-agent && go vet ./... && go test ./...

go-run:           ## land transcripts into the bronze zone with the Go agent
	cd go/lake-agent && go run . --src transcripts=../../sample_data/transcripts --include '*.json' --lake ../../.data/lake

demo: clean data ingest analytics  ## everything, end to end
	$(PY) -m convokb.cli --config $(CONFIG) search "can the early termination fee be waived for bad coverage?" --k 3

clean:
	rm -rf .data sample_data
