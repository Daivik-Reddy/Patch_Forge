.PHONY: test data dry-run eval serve

test:
	python -m unittest discover -s tests -v

data:
	python -m data.build_dataset

dry-run: data
	python -m training.train_sft --dry-run
	python -m training.train_dpo --dry-run

eval:
	python -m evaluation.benchmark_suite --backend oracle --min-pass-at-1 1.0 --fail-on-regression
	python -m evaluation.benchmark_suite --backend baseline

serve:
	python -m serving.app --backend baseline --host 127.0.0.1 --port 8000
