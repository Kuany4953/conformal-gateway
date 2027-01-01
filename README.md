# Conformal Abstention Gateway

Risk-controlled autonomy for agent tool calls. The gateway sits between an
agent and the tools it wants to invoke, and answers one question per request:
**is this model confident enough that acting without a human is within the
risk budget the caller set?**

The budget, `alpha`, is a number the client chooses per request: the tolerated
error rate among actions taken autonomously. The gateway guarantees it with a
distribution-free, finite-sample procedure. When the evidence cannot support
autonomy at that budget, it escalates to a human instead of guessing.

```
utterance ──▶ engine samples k tool calls ──▶ consensus score
                                                   │
                        calibrated threshold ──────┤
                                                   ▼
                                        score ≥ threshold ?
                                         │                │
                                       ACT            ESCALATE
```

## Why this is not just a confidence threshold

Picking `0.8` by eye gives you no guarantee. This picks the threshold by
**Learn-then-Test** with a fixed-sequence testing procedure:

1. Fix a descending grid of candidate thresholds before seeing data.
2. Walk it from most conservative to most permissive.
3. At each candidate, form an exact **Clopper-Pearson** upper confidence bound
   on the error rate among accepted calls.
4. Stop at the first candidate whose bound exceeds `alpha`; keep the last one
   that passed.

Because the order is fixed in advance and the walk stops at the first failure,
no multiplicity correction is needed — family-wise error is controlled at
`delta` by the fixed-sequence argument.

## Does the guarantee actually hold?

Calibrate on half the labelled tasks, apply the threshold to the held-out
half. `make bench`:

```
 alpha  thresh   acted   act %  errors  realized  CP95 hi  ok
-------------------------------------------------------------
  0.02    none       0    0.0%       0    0.0000   1.0000  yes
  0.05   0.880     606   30.3%      14    0.0231   0.0359  yes
  0.10   0.760    1084   54.2%      55    0.0507   0.0631  yes
  0.20   0.000    2000  100.0%     366    0.1830   0.1978  yes
  0.30   0.000    2000  100.0%     366    0.1830   0.1978  yes

5/5 budgets held on held-out data.
```

Read the middle rows as the price of safety: at `alpha = 0.05` the gateway
acts alone on 30% of traffic; loosening to `alpha = 0.10` buys 54% autonomy.
That curve is the product.

`alpha = 0.02` is **infeasible**, and the honest answer is to say so. Even
unanimous agreement across the ensemble cannot certify a 2% error rate on this
data, so the gateway escalates everything rather than pretend. Infeasibility
is a first-class outcome, reported as `feasible: false`.

## Where the confidence signal comes from

The score is **self-consistency**: sample the routing decision `k` times, and
score the modal call by how many samples agreed.

For the Claude engine the ensemble is built from **semantically equivalent
prompt framings**, not temperature. The Anthropic SDK in use (2.x) exposes no
sampling controls on `messages.create` — no temperature, no top-p — so rather
than reach for an undocumented escape hatch, the engine cycles through four
framings that should not change the right answer. Arguably the better signal:
temperature disagreement measures sampling noise, framing disagreement
measures whether the decision is robust to how the question was asked. A
request that routes three different ways depending on phrasing is genuinely
ambiguous, and that is exactly what should be escalated.

## Running it

```bash
make install      # uv venv + deps
make check        # lint, mypy --strict, 100% coverage, benchmark
make serve        # http://localhost:8080
make up           # gateway + Prometheus + Grafana via Docker Compose
```

Grafana is on `:3000` (anonymous admin), Prometheus on `:9090`. The dashboard
tracks autonomy rate by budget, the live threshold, decision throughput, and
the consensus-score distribution.

### Deciding a request

```bash
curl -s localhost:8080/v1/decide \
  -H 'content-type: application/json' \
  -d '{"utterance": "add kente cloth to my basket", "alpha": 0.10}'
```

```json
{
  "decision": "escalate",
  "tool": "product-details-tool",
  "score": 0.75,
  "threshold": 0.76,
  "alpha": 0.1,
  "n_samples": 8,
  "n_agree": 6,
  "artifact_id": "e8da38de479fe25d",
  "feasible": true
}
```

Every decision cites the `artifact_id` that licensed it. `GET
/v1/artifacts/{id}` returns the full calibration trace — every grid point, its
acceptance count, its error count and its confidence bound — so any action
taken can be traced back to the exact evidence that permitted it. Artifacts
are content-addressed by SHA-256 of their own contents and never overwritten.

## Layout

| Path | What |
|---|---|
| `src/gateway/calibration.py` | Clopper-Pearson bounds, Learn-then-Test threshold selection |
| `src/gateway/policy.py` | Consensus scoring and the accept/escalate decision — pure, engine-agnostic |
| `src/gateway/artifacts.py` | Content-addressed, append-only calibration artifacts |
| `src/gateway/engines/mock.py` | Deterministic simulator used by CI and the benchmark |
| `src/gateway/engines/claude.py` | Production engine: prompt-framing ensemble |
| `src/gateway/redaction.py` | Inline PII redaction, restored in the response |
| `src/gateway/server.py` | FastAPI surface, Prometheus metrics |
| `bench/run_benchmark.py` | Held-out verification of the guarantee |

The policy core takes samples an engine already produced and returns a
decision. Nothing in it knows whether those came from a model or a simulator,
which is what lets CI reach **100% statement and branch coverage with no
network access and no API key**, while the same code path serves live traffic.

## What the simulator is for, and what it is not

The mock engine is not decoration. A real model gives you one sample path and
no ground truth about when it was wrong. Here a latent per-task difficulty
drives both how often the correct call is sampled and therefore how much the
samples agree — which reproduces the property calibration has to survive:
**agreement is informative but imperfect, and a model can be confidently
wrong.** A simulator where agreement implied correctness would make every
threshold look safe. There is a test asserting that confidently-wrong cases
occur.

## Identifiers never reach the provider

Utterances go straight to a third-party model, so structured identifiers are
replaced with stable placeholders before the call and substituted back into
the returned tool arguments. The caller sees their own values; the provider
sees `[EMAIL_1]`.

```bash
curl -s localhost:8080/v1/decide -H 'content-type: application/json' \
  -d '{"utterance": "ship the shea butter to kuany@trincoll.edu"}'
```

```json
{ "args": { "query": "ship the shea butter to kuany@trincoll.edu" },
  "redacted_kinds": ["EMAIL"], "redacted_count": 1 }
```

Placeholders are stable within a request, which matters here specifically:
the consensus score compares tool calls across an ensemble of framings, so
non-deterministic redaction would make identical decisions look like
disagreement and destroy the confidence signal.

Card numbers are Luhn-checked and every numeric pattern is fenced by digit
look-around, because the cost of a false positive is a corrupted argument.
A regression test pins the case that caught this: the phone pattern once
matched a ten-digit window inside the order number `1234567890123` and
rewrote it as `123[PHONE_1]`.

**This catches structured identifiers only** — emails, phones, payment cards,
SSNs, IPs. It does not catch names, or an address written in prose. It is
defence in depth, not a compliance control.

## Honest limits

- **The task data is synthetic.** Utterances come from templates over a
  marketplace tool surface, with a deliberate share of genuinely ambiguous
  phrasings. They stand in for logged traffic so the pipeline runs end to end.
  Swap in real labelled traces before trusting any number here.
- **The guarantee is marginal, not conditional.** It holds on average over
  calibration draws, not per-request and not per-user. A subgroup with a
  different error profile can exceed `alpha` while the overall rate holds.
- **Exchangeability is assumed.** The bound transfers to production only
  insofar as production traffic resembles the calibration set. Distribution
  shift breaks it, and nothing here detects shift.
- **Live utterances on the mock engine** get a simulated ground truth derived
  from a hash of the text, so the tool a demo request routes to is arbitrary.
  The *decision* is real; the tool label is not. Point it at the Claude engine
  for meaningful routing.

## Engineering gates

`make check` enforces all of:

- `ruff check` clean, including the `flake8-bandit` (`S`) AST security ruleset;
  the three `S311` findings are suppressed with written justification, since
  `random` here seeds a reproducible simulator and never a secret
- `pip-audit` clean — no known CVEs in the dependency tree
- `mypy --strict` clean across 23 source files
- `pytest` — 100% statement and branch coverage, enforced by `--cov-fail-under=100`
- The benchmark exits non-zero if any budget is violated out of sample

## References

- Angelopoulos et al., *Learn Then Test: Calibrating Predictive Algorithms to
  Achieve Risk Control* (2021)
- Clopper & Pearson, *The use of confidence or fiducial limits illustrated in
  the case of the binomial* (1934)
- Geifman & El-Yaniv, *Selective Classification for Deep Neural Networks* (2017)
