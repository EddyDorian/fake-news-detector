.PHONY: install serve train evaluate frontend clean

install:
	uv sync

serve:
	uv run serve

TRAIN  ?= data/train.csv
VAL    ?= data/val.csv
EPOCHS ?= 4
train:
	uv run train --train_csv $(TRAIN) --val_csv $(VAL) --epochs $(EPOCHS)

evaluate:
	uv run python evaluate.py

frontend:
	uv run python -m http.server 3000 --directory frontend

clean:
	rm -rf .venv
