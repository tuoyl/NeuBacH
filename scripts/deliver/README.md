# Delivery

From the reduced data of observations to the default background product of the unified model.

| Script | What it does |
| --- | --- |
| `background.sh` | One call: `scripts/m2/recipes/new_observations.sh` (inputs and per-second predictions of the frozen fit) and then `products.py` |
| `products.py` | The files of `neubach.products.background` for every observation of a work directory of the recipe; default product (usable time, tie on changes, occultation monitor); assembles the seconds exactly as the scorecard does |
| `compare.py` | Two product directories array by array: a delivery against a judged run |

Checked on 2026-12-11: `products.py` on the work directory of the released forward observations
(`E:/NeuBacH/fwd25/work`, seven observations) gives files identical to those of the judged run
`D:/NeuBacH/runs/raise-reference-unified/blank_raise/product` (background with covariance, source spectrum,
response, light curves, check file; largest difference 0).

The text for users is `docs/delivery/`.
