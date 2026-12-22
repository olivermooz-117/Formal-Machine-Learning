# Machine Learning Engineering Coursework

A structured ML curriculum: theory, mathematics, implementation, evaluation
and reproducible experiments in Python.

## Syllabus

| # | Module | Status |
|---|--------|--------|
| 01 | [Mathematics for ML](modules/01-mathematics-for-ml) | In progress |
| 02 | [Data preprocessing](modules/02-data-preprocessing) | In progress |
| 03 | [Supervised learning](modules/03-supervised-learning) | In progress |
| 04 | [Unsupervised learning](modules/04-unsupervised-learning) | Not started |
| 05 | [Model evaluation](modules/05-model-evaluation) | Not started |
| 06 | [Feature engineering](modules/06-feature-engineering) | Not started |
| 07 | [Ensemble learning](modules/07-ensemble-learning) | Not started |
| 08 | [Neural networks](modules/08-neural-networks) | Not started |
| 09 | [Model optimization](modules/09-model-optimization) | Not started |
| 10 | [ML deployment](modules/10-ml-deployment) | Not started |

## Module layout

- `README.md`: lecture notes and learning outcomes
- `experiment.py`: reproducible, seeded experiment
- `assignment.py`: exercises, graded by `test_assignment.py`
- `assessment.md`: written questions

## Setup

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pytest

Assignment tests fail until the exercises are solved.
