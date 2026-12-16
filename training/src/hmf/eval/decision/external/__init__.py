"""
Runs two external decision benchmarks, OpenDecisions and DecisionPivot, on HMF decision models. Each benchmark's
items become decision rows as hmf decision-serve would build them, the model's log-probabilities of every row are
saved once, and the benchmark's prediction files are written from them at each temperature setting, so that another
temperature needs no second pass of the model. Both benchmarks are for evaluation only, so none of their items may go
into a training set or into this repository.

    - common.py: an item as a decision row, the log-probability records, and the temperature settings.
    - opendecisions.py: OpenDecisions' items and its predictions.jsonl.
    - decisionpivot.py: DecisionPivot's tasks and its run folders, with an answer file per task and _items.json.
"""
