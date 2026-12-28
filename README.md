# Payment Review Lab

An offline exercise in ranking payments for human review. All data is simulated. The starter implements historical graph features, a capacity-constrained benchmark and a negative control. The LLM and policy retrieval experiment is a proposed extension in the accompanying brief.

## Run

Tested with Python 3.12 and scikit-learn 1.8.0. From this folder, in a fresh Python environment, run the following commands.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python pilot.py
python pilot.py --no-link
python compare.py
```

The tests use only the standard library. The two scripts print results locally. The simulator creates an in-memory SQLite database per run. No external API, account or real payment data is used. To stress-test ordinary household device sharing, try `python pilot.py --shared 0.60`. The optional `--save filename.json` flag writes a new file.

## Interpretation

- Each stream has 120 days of 200 payments. Outcome labels mature seven days later. Time is represented by a unique payment sequence with 200 slots per day. The model never sees outcomes as features.
- The baseline uses log amount, buyer transaction count and buyer–seller transaction count. The graph arm adds distinct other buyers sharing the current device, and the subset that also paid the current seller. SQL queries exclude the current event and use a trailing seven-day window.
- Scores use only information available at each payment. The review policy is a daily batch queue with four slots and earlier IDs breaking ties. This does not simulate a live approval system. Validation and test windows are separated from training by label-maturity gaps.
- `example.json` records seed 23. `runs.txt` records five paired test runs with and without a device link. Each condition uses identical underlying payments except for device assignments. The control breaks the device link to the hidden ring, preserving the buyers, seller choices, amounts and fraud labels.
- Fraud is intentionally correlated with device use in the main simulation. A gain here demonstrates sensitivity to this construction. Other patterns, time drift, different sampling assumptions and realistic evaluation data require independent study. Average precision is computed over each complete split. Precision and recall are measured at four reviews per day.
- `evidence(db, payment_id)` returns up to five earlier peer payment IDs, with same-seller evidence first. Use it as a starting point for retrieval. Recompute claims over the full window before showing them to a reviewer. Five returned records alone cannot establish a total count.

## Suggested next commit

Add synthetic review policies and a hand-checked set of questions before connecting a language model. Keep evaluation labels out of all tool responses. Compare history-only retrieval with graph evidence and then with an independent claim verifier. Include cases where abstention is correct.
