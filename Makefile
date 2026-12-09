.PHONY: test demo bench fault-replay serve

PYTHONPATH ?= src

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) python3 -m boxvan_salvage_eval.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) python3 -m boxvan_salvage_eval.cli bench --items 500

fault-replay:
	PYTHONPATH=$(PYTHONPATH) python3 -m boxvan_salvage_eval.cli fault-replay

serve:
	PYTHONPATH=$(PYTHONPATH) python3 -m boxvan_salvage_eval.cli serve --host 0.0.0.0 --port 8000
