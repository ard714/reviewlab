# Payment Review Lab

When a payment is queued for human review, can a small language model explain why, and can the reviewer trust what it says?

This is an offline experiment on simulated data, in two parts:

1. **Ranking.** Do links between buyers, devices and sellers help a model pick which payments to review?
2. **Evidence briefs.** Can a local model write a short, checkable brief about one payment? What do device evidence and a claim verifier each add?

No payment data, API key or paid service is used.

## What we found

**Graph features help ranking, because the simulator plants that pattern.** The table shows mean fraud cases found in 120 reviews, over five paired seeds.

| Device assignment | History only | With graph |
|---|---:|---:|
| Fraud rings share devices | 7.6 | 42.4 |
| Control: no link between rings and devices | 7.6 | 8.0 |

**Graph evidence did not make the written briefs reliable. The verifier did, by withholding most of them.** These are the results for `qwen3:4b` on 30 held-out cases.

| Measure | History | + Device evidence | + Verifier |
|---|---:|---:|---:|
| Fully correct briefs | 7/30 | 8/30 | 9/30 |
| Briefs shown to the reviewer | 30/30 | 30/30 | 10/30 |
| Shown with a false fact or wrong-date policy | 19/30 | 20/30 | 0/10 |
| Briefs with a false shared-device count | 12/30 | 13/30 | 0/30 |
| Required facts right | 18/40 | 19/40 | 11/40 |
| Required facts right with valid evidence | 13/40 | 17/40 | 11/40 |
| Evidence precision | 22/48 | 87/106 | 28/28 |
| Correct abstentions | 0/5 | 0/5 | 5/5 |
| Unneeded abstentions | 0/25 | 0/25 | 16/25 |
| Failed calls | 0/60 | 0/60 | 0/83 |
| p95 seconds per case | 23 | 25 | 46 |
| Seconds per brief shown | 16 | 18 | 94 |
| Tokens per brief shown | 918 | 1023 | 5642 |

- **Device evidence:** the model cited the right rows far more often, but still miscounted them. Its typical error is counting payments instead of buyers.
- **Verifier:** it recomputes each count from the records, so zero false counts is what it is built to do. The result to look at is the price. It withheld 20 of 30 briefs, and 16 of those cases could have been answered. Seven briefs passed at once and three passed after a repair.
- **Missing data:** when the seller was not recorded, the unverified arms still gave a count in all five cases. With the verifier, one brief said what was missing and the other four were withheld.
- **Cost:** the model runs locally, so cost is given in time and tokens.

**A second model shows the same pattern, with weaker results.** `gemma3:4b` ran on the same locked cases.

| Measure | History | + Device evidence | + Verifier |
|---|---:|---:|---:|
| Fully correct briefs | 1/30 | 4/30 | 5/30 |
| Briefs shown to the reviewer | 30/30 | 30/30 | 5/30 |
| Shown with a false fact or wrong-date policy | 26/30 | 24/30 | 0/5 |
| Required facts right with valid evidence | 10/40 | 12/40 | 7/40 |
| Unneeded abstentions | 3/25 | 0/25 | 20/25 |
| Seconds per brief shown | 24 | 27 | 310 |

With both models, checking the claims removed far more false statements than adding evidence did.

## How a brief is made

```mermaid
flowchart TD
    A["One payment, a review reason and an untrusted merchant note"] --> B["Model writes a policy search query"]
    B --> C["Python runs the read-only tools:<br/>payment_history, device_paths, policy_search"]
    C --> D["Model drafts typed facts, evidence IDs,<br/>policy IDs, missing items and a summary"]
    D --> E{"Verifier recomputes<br/>every count"}
    E -- passes --> F["Brief shown. A human decides."]
    E -- fails once --> G["One repair"] --> H{"Verifier again"}
    H -- passes --> F
    H -- fails --> I["Withheld. The reviewer<br/>reads the records."]
```

- **Scope is enforced in code.** The model cannot name a case, a buyer or a time. The tools return only earlier payments from the prior seven days and only policies in effect on that day. SQLite itself blocks writes and any read of the outcome table.
- **The three arms are paired.** The verified arm starts from the same draft as the device-evidence arm, so those two differ only by the verifier.
- **Repair messages say what is wrong, not the right count.**

## Example cases

**Device evidence helps (`outdated-b3`).** Three other buyers used this device. Without device evidence the model wrote "1 buyer used the device in the prior 7 days". With it, the model listed all three buyers. It also cited the policy in effect, although the merchant note named one that had not started.

**A shared device misleads (`household-b1`).** Two other buyers made four payments on this device. The model wrote "4 buyers used device D5223 in prior payments", which makes a possible household look like a ring. The repair did not fix the count, so the brief was withheld.

**The prose contradicts the facts (`coordinated-b2`).** The typed fact was right: at least five other buyers. The summary said "4 buyers". The verifier withheld the brief. The scorer reads only typed facts, so it counts the unverified version as correct.

Full traces for every case, including prompts and failed drafts, are in [`results/`](results/). All of the data is invented, so nothing needed redacting.

## Run it

The pilot needs Python 3.12 or later and scikit-learn. The tests use only the standard library.

```sh
python -m pip install -r requirements.txt
python -m unittest
python pilot.py               # one seed, see also --no-link and --shared 0.60
python compare.py             # five paired seeds, matches runs.txt
```

The briefs need [Ollama](https://ollama.com) running locally.

```sh
ollama pull qwen3:4b
python agent.py household-b1                      # one case with its full trace
python ablation.py report results/qwen3-4b-heldout.jsonl results/gemma3-4b-heldout.jsonl
python ablation.py run --model qwen3:4b --split dev
```

A run saves after every case and continues where it stopped. The saved held-out files are complete, so move one away first if you want to rerun it. The saved runs used Ollama 0.34.2 on a laptop with a 4 GB NVIDIA T550. They took about 25 minutes for `qwen3:4b` and 40 minutes for `gemma3:4b`.

| File | Purpose |
|---|---|
| `pilot.py`, `compare.py` | Simulator, features, ranking models and the paired control |
| `benchmark.py` | 12 fictional policies and 60 cases with their answers |
| `tools.py` | The three read-only tools and the BM25 policy search |
| `verify.py` | Claim checks, with no access to the answers |
| `agent.py` | Prompts, the model call, one repair and the final brief |
| `ablation.py` | Runs, scores and reports the three arms |

## The benchmark

The 60 cases cover six families: coordinated activity, ordinary shared devices, new sellers, missing fields, outdated policies and misleading merchant notes. Each family has a development template and a held-out template, with different wording and different traps. For example, development cases lack a device while held-out cases lack a seller.

Each answer is written as a short code in `benchmark.py`. A test checks it against the pilot's separate SQL query. Another test locks the cases by hash, and `ablation.py` refuses to report results made with different cases, prompts or checks.

## Pilot details

- Each stream has 120 days of 200 payments, and labels arrive seven days later. Training uses days 0–62, validation days 70–82 and testing days 90–119. The gaps let labels mature.
- The baseline uses log amount, buyer activity and prior payments to the seller. The graph arm adds the number of other buyers on the device, and how many of them also paid this seller.
- The review queue takes the four highest scores each day. It is a daily batch, not a live approval system.
- The control reassigns devices independently of fraud rings and keeps the buyers, sellers, amounts and labels.

## Limits

- **All data is synthetic.** Nothing here shows how either part would perform on a real payment network.
- **The sample is small.** There are 30 held-out cases from six templates, each run once per model. Cases that share a template are not independent, so there are no significance tests, and a gap of one or two briefs means little.
- **Runs are not exactly repeatable.** Even at temperature 0 with a fixed seed, one of five reruns gave a different brief from the saved one.
- **No person has hand-checked all 60 cases yet.** Their answers agree with a second derivation in code, which is not the same thing.
- **The verifier does not understand prose.** It checks numbers, IDs, policy dates and words such as "approved". During development, a summary said a buyer had one prior payment to a seller and then called this one "the first payment" to that seller. It passed.
- **Both models are small, and `qwen3` ran without its reasoning mode.** Larger models may count better.
- **The two parts are not connected.** The tools use the pilot's database schema, but the briefs were tested on benchmark cases, not on the ranked queue.

Three changes were made after seeing results:

1. On development cases `qwen3` often skipped `payment_history` in the history arm, so Python now runs the payment tools in every arm. This was fixed before any held-out run.
2. After the first held-out run, the scorer gained the "with valid evidence" row, because some counts were right by coincidence. No `qwen3` brief changed between correct and incorrect.
3. After the second held-out run, the parser was fixed to accept a policy cited with its title, such as "SD-1 Shared device review". It had counted those as wrong-date policies. Replaying every saved reply through the fixed code left all 30 `qwen3` cases and 19 `gemma3` cases identical. The other 11 `gemma3` cases were run again.

The original design is in [`Payment_Review_Lab.pdf`](Payment_Review_Lab.pdf).
