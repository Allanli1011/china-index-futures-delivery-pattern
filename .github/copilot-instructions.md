# Project Guidelines

## Code Style
Follow PEP 8 conventions with type annotations on all function signatures. Use dataclasses for data structures and protocols for interfaces. See `src/config.py` and `src/utils.py` for examples of clean, typed Python code.

## Architecture
Layered architecture: Data → Analysis → Strategy → Visualization. Contract-centric design with configuration-driven parameters. Single pipeline orchestration via `run_pipeline.py`. See README.md for component boundaries and data flow patterns.

## Build and Test
- Install: `pip install -r requirements.txt` or `make install`
- Run analysis: `python run_pipeline.py` (cached data) or `python run_pipeline.py --fetch` (fresh data)
- Clean: `make clean`
- Test: `pytest` (minimal test coverage currently; expand as needed)

## Conventions
- Contract codes: IF/IC/IH/IM + YYMM format (e.g., IF2401)
- Delivery dates: 3rd Friday of contract month
- Spread construction: Far month - near month prices
- Chinese market holidays and trading hours
- Z-score thresholds for mean-reversion strategies
- Output validation: Check `output/` directory for charts and reports

See README.md for detailed project structure and analysis methodology.