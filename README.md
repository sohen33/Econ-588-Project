# Econ 588 Project

Repository for the Econ 588 research project.

## Project overview

Add a short description of the research question, motivation, and empirical approach here.

## Repository layout

- `code/`: Stata do-files and other analysis scripts
- `data/raw/`: Original source data (kept out of Git)
- `data/intermediate/`: Cleaned or transformed data (kept out of Git)
- `data/processed/`: Analysis-ready datasets (kept out of Git)
- `output/figures/`: Figures produced by the analysis
- `output/tables/`: Tables produced by the analysis
- `logs/`: Stata logs and run records
- `docs/`: Notes, design documents, and project references

## Getting started

1. Clone this repository.
2. Put source data in the appropriate local `data/` folder. Data files are ignored by Git by default; check that you are allowed to use and share each dataset before changing that.
3. In your Stata do-files, use relative paths based on the project root so the code works on another computer.
4. Add a brief description of the required run order and software versions here once the analysis workflow is established.

## Reproducibility notes

Document data sources, sample restrictions, variable construction, and the order for running scripts. Keep credentials, private data, and machine-specific paths out of this repository.
