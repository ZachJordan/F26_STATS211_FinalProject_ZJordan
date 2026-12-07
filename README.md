# Run the experiment

Put `run_experiment.py` and this README in the same folder. Run these commands there with Python 3.9–3.12.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy==2.0.2 PyYAML==6.0.3
.venv/bin/python run_experiment.py
```

The script includes the default experiment inputs and creates `outputs/final_report/` for the numerical results and LaTeX tables. Use `--config path/to/scenarios.yaml` for custom inputs or `--tables-only` to rebuild the tables from saved results.
