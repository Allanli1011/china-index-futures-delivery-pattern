.PHONY: install fetch run clean

install:
	pip install -r requirements.txt

fetch:
	python run_pipeline.py --fetch

run:
	python run_pipeline.py

clean:
	del /q /s data\raw\*.parquet
	del /q /s data\processed\*.parquet
	del /q /s data\contract_info\*.parquet
	del /q /s output\*.png
	del /q /s output\*.csv
	del /q /s output\*.txt
	echo Cleaned.
