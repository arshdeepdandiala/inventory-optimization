# multi-echelon-inventory

Decide where to hold safety stock across a distribution centre (DC) and the stores it supplies,
and show what that is worth against each location keeping its own buffer.

> Status: scaffold. The formulation comes next, then data, model and analysis.

## 1. Business problem
_To be written in the formulation PR._

## 2. Mathematical formulation
_To be written in the formulation PR._

## 3. Approach and solver choice
_TBD._

## 4. Results
_TBD._

## 5. Sensitivity and scenario analysis
_TBD._

## 6. Limitations and next steps
_TBD._

## 7. How to run

```bash
git clone https://github.com/arshdeepdandiala/multi-echelon-inventory
cd multi-echelon-inventory
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```
