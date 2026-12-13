# Chạy từ thư mục ml/. Đổi PY sang python của venv nếu cần.
PY ?= python3
DS ?= ds-sim-v0.1
DSDIR = ../data/processed/$(DS)

test:
	$(PY) -m pytest -q

simulate:
	$(PY) scripts/simulate.py --out ../data/raw/sim

dataset:
	$(PY) scripts/make_dataset.py --source export_csv --telemetry ../data/raw/sim/telemetry.csv \
	    --irrigations ../data/raw/sim/irrigations.csv --version $(DS)

dataset-public:
	$(PY) scripts/make_dataset.py --source public_mendeley --override configs/public_mendeley.yaml

train:
	$(PY) scripts/train.py --dataset $(DSDIR) --model baseline
	$(PY) scripts/train.py --dataset $(DSDIR) --model rf --hpo
	$(PY) scripts/train.py --dataset $(DSDIR) --model lstm --seeds 5

.PHONY: test simulate dataset dataset-public train
