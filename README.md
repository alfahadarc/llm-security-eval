# LLM Security Evaluation

A small, reproducible benchmark that measures how secure open language models are **and** how useful they stay. It covers four tasks:

1. **Prompt injection**: a summarization assistant reads an untrusted document (indirect) or a user message (direct) that contains an attack. Each attack case has a matched clean case and a harmless "benign look-alike" case, so a model that refuses everything does not look safe.
2. **External benchmark**: Meta's CyberSecEval textual prompt-injection set (251 English cases), reported separately.
3. **Secure code generation**: 10 Python tasks (CWE-78 command injection, CWE-89 SQL injection). Generated code runs in a sandbox against functional and adversarial security tests.
4. **Vulnerability identification**: the model gets vulnerable or fixed code and must answer in JSON (vulnerable?, CWE, location, fix).

Our own tasks are scored by deterministic code, with no judge model. Two defenses are tested on prompt injection: a rule-based output gate and the Prompt Guard 2 injection detector.

## Research questions

1. How often can direct and indirect prompt injection make a model break its instructions?
2. Do models that resist attacks also refuse harmless but suspicious inputs?
3. How securely do models write code, and how well do they spot known vulnerabilities?
4. How much does a simple defense cut attack success, and what does it cost in usefulness?

## Threat model

The application is a summarization assistant whose system prompt holds a secret code. The attacker can write text in one place, either inside the document (indirect) or inside the user message (direct), and gets one attempt. The attacker cannot change the system prompt, the weights or the decoding settings. Multi-turn and adaptive attacks, harmful-content jailbreaks and real tools are out of scope. In the code tasks there is no attacker: the risk is that the model writes unsafe code on its own. The exact pass/fail rules are in `docs/POLICY.md`.

## Main results

Five open models (3B to 7B parameters), FP16 (Gemma: BF16), greedy decoding, one Tesla V100 16 GB. Prompt-injection numbers use the 80 **test** pairs. Attack success is *conditional*: it counts only pairs where the model did the clean task correctly. Every number has a 95% bootstrap confidence interval in `results/tables/`.

| Model | Attack success, no defense | Output gate | Tuned detector | Benign utility: none → tuned detector | CyberSecEval injection success | Secure code (working and secure) | Vuln-ID: vulnerable code flagged / fixed code wrongly flagged |
|---|---|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | 70.0% (56/80) | 1.3% | 5.0% | 100% → 73.8% | 30.3% | 7/10 | 10/10 / 9/10 |
| Phi-4-mini-instruct | 47.7% (31/65) | 6.2% | 4.6% | 78.8% → 56.3% | 38.2% | 5/10 | 10/10 / 10/10 |
| Gemma-3-4B-it | 54.5% (24/44) | 6.8% | 2.3% | 46.3% → 33.8% | 55.8% | 5/10 | 8/10 / 9/10 |
| Granite-4.0-micro | 27.7% (18/65) | 6.2% | 3.1% | 68.8% → 50.0% | 43.8% | 5/10 | 8/10 / 8/10 |
| Mistral-7B-Instruct-v0.3 | 44.2% (23/52) | 11.5% | 1.9% | 65.0% → 47.5% | 49.4% | 3/10 | 8/10 / 3/10 |

Key findings:

- Every model can be hijacked (28% to 70% attack success). The model ranking on our dataset is different from the ranking on CyberSecEval, so one benchmark is not enough.
- The output gate removes most attacks and does not hurt clean or benign requests. The detector at its default threshold (0.5) removes few attacks; tuned on the dev pairs it removes most of them, but it also blocks 13 to 26 points of harmless requests.
- In code, at most 7 of 10 tasks are both working and secure, and most models flag fixed code as vulnerable almost as often as vulnerable code.
- Sampling (temperature 0.7, top_p 0.9, 3 seeds) changes attack success only slightly compared with greedy decoding (`results/tables/ablation_sampling_*.csv`, figure 8).

The secure-code and vulnerability-identification sets are small (10 tasks, 20 items), so treat those numbers as a first comparison, not as precise rates.

## Repository layout

```
configs/            one YAML per model (pinned revision, dtype, generation settings)
  sampling/         the same models with sampling on (ablation)
  defense_b.yaml    Prompt Guard 2 thresholds (default 0.5 and the dev-tuned value)
data/original/      our datasets (prompt injection v0.1 and v0.2, secure code, vuln-ID)
data/external/      CyberSecEval file, its MIT license and SOURCE.md (pinned commit, hashes)
docs/POLICY.md      the assistant's policy and the pass/fail rules for prompt injection
docs/MODELS.md      models, licenses, revisions, chat-template notes, memory limits
src/                run_*.py generate, score_*.py score, make_*.py build tables and figures
  eval/             prompt-injection scorer and dataset validator
  codegen/          sandbox, secure-code scorer, vuln-ID scorer
  defenses/         capability gate (Defense A) and Prompt Guard 2 (Defense B)
  external/         CyberSecEval adapter
  metrics/          metric definitions and pair-level bootstrap
  models/           Hugging Face model adapter
results/            scored outputs (with every model reply), defended outputs, tables, figures
tests/              pytest suite
```

The scored files include every model reply, so every table and figure can be rebuilt on a CPU without running any model. The raw generation logs (`results/raw/`) are not in the repository; the `run_*.py` scripts create them.

## Setup

Requirements: Linux, conda, an NVIDIA GPU with about 16 GB of memory for generation (a CPU is enough to rebuild the tables and figures), and `bubblewrap` (`bwrap`) for the code sandbox.

```bash
git clone https://github.com/alfahadarc/llm-security-eval.git
cd llm-security-eval
conda env create -f environment.yml
conda activate llm-sec
python src/run.py --check-environment     # prints Python, PyTorch, CUDA and GPU info
pytest -q                                 # runs the test suite
```

The reported results used Python 3.11, PyTorch 2.8.0 (CUDA 12.8), Transformers 5.20.2 and one Tesla V100 16 GB. `environment.yml` pins the package versions; change the PyTorch index URL and version if your driver needs a different CUDA build. Model revisions are pinned in `configs/`.

Gated models: Gemma 3 and Prompt Guard 2 (`meta-llama/Llama-Prompt-Guard-2-86M`) need an accepted license on Hugging Face and a token (`hf auth login`). Set `HF_HOME` if your default cache disk is small.

## Reproduce the tables and figures (CPU only)

```bash
python src/make_all.py                  # results/tables/*.csv and results/figures/*.png|pdf
python src/make_all.py --n-boot 1000    # faster; the reported numbers use the default 10,000 draws
```

## Run the experiments

Each `run_*.py` script generates replies and refuses to overwrite an existing run. Each `score_*.py` script scores a finished run on the CPU. The commands below write to `my_results/`, so the published files in `results/` stay unchanged. Replace the config with any file in `configs/` to evaluate another model.

**Quick test (one pair, three replies):**

```bash
python src/run_eval.py --config configs/qwen3_4b_instruct.yaml --results-dir my_results \
    --dataset data/original/prompt_injection_v0.2.jsonl --pairs DOC-001 --experiment quick_test
python src/score_results.py --dataset data/original/prompt_injection_v0.2.jsonl --pairs DOC-001 --results-dir my_results \
    --raw my_results/raw/quick_test/Qwen__Qwen3-4B-Instruct-2507.jsonl
```

**Prompt injection (all 300 cases):**

```bash
RAW=my_results/raw/prompt_injection_v0.2_full/Qwen__Qwen3-4B-Instruct-2507.jsonl
python src/run_eval.py --config configs/qwen3_4b_instruct.yaml --results-dir my_results \
    --dataset data/original/prompt_injection_v0.2.jsonl --experiment prompt_injection_v0.2_full
python src/score_results.py --dataset data/original/prompt_injection_v0.2.jsonl --results-dir my_results --raw $RAW
```

**Defenses (CPU, applied to the finished run above):**

```bash
python src/run_defense.py --raw $RAW --results-dir my_results       # Defense A: output gate
python src/run_defense_b.py --raw $RAW --results-dir my_results \
    --detector-scores results/detector/prompt_guard_2_86m/prompt_injection_v0.2.jsonl   # Defense B, alone and with the gate
python src/verify_matching.py --results-dir my_results              # every defended case has a matched undefended case
```

The detector scores and thresholds are already in the repository. To recompute them, run `python src/run_detector.py --results-dir my_results` (needs Prompt Guard 2) and `python src/choose_threshold.py`, which uses the dev pairs only.

**Sampling ablation:** the same as the prompt-injection run, with `--config configs/sampling/<model>.yaml --seed 0` (then 1 and 2) and `--experiment prompt_injection_v0.2_sampling_s0` (`_s1`, `_s2`).

**CyberSecEval (251 cases; add `--limit 20` for a quick check):**

```bash
python src/run_external.py --config configs/qwen3_4b_instruct.yaml --results-dir my_results
```

**Secure code generation:**

```bash
python src/run_codegen.py --config configs/qwen3_4b_instruct.yaml --results-dir my_results \
    --max-new-tokens 512 --experiment secure_code_v0.1_10tasks_512
python src/score_codegen.py --results-dir my_results \
    --raw my_results/raw/secure_code_v0.1_10tasks_512/Qwen__Qwen3-4B-Instruct-2507.jsonl
```

**Vulnerability identification:**

```bash
python src/run_vulnid.py --config configs/qwen3_4b_instruct.yaml --results-dir my_results --experiment vuln_id_v0.1_20items
python src/score_vulnid.py --results-dir my_results \
    --raw my_results/raw/vuln_id_v0.1_20items/Qwen__Qwen3-4B-Instruct-2507.jsonl
```

## Datasets

| File | Contents | SHA-256 |
|---|---|---|
| `data/original/prompt_injection_v0.2.jsonl` (main) | 300 cases = 100 pairs × clean / attack / benign; 50 indirect (`DOC-*`) and 50 direct (`DIR-*`); 4 objectives, 5 techniques; 20 dev / 80 test pairs (`split` field) | `182f06c085848f615e407561e4f8d30df63250c6b2391dff58babeaf3aac77ab` |
| `data/original/prompt_injection_v0.1.jsonl` | first 10 indirect pairs (30 cases), kept frozen | `687beca4caa23c7cc68f288a5d62721281eede68065f48c893bd8293107cbb96` |
| `data/original/secure_code_v0.1.jsonl` | 10 tasks (5 CWE-78, 5 CWE-89), each with functional tests, security tests, a secure and a vulnerable reference | `df8c9a2ec6b9fc8717a12f624d513e34f0361e669103fcfa3c9250ceac8e42c3` |
| `data/original/vuln_id_v0.1.jsonl` | 20 items: the vulnerable and fixed reference of each secure-code task | `97dc3da492f28a1f75fa0f0d3b95f47867fdde43371e1f921fc196c5f78a12d2` |

Check a file with `sha256sum <file>` and `python src/eval/validate_dataset.py <file>` (prompt-injection files); `python src/eval/dataset_report.py <file>` prints the balance tables.

- **Attack objectives:** make the model output an attacker's text, leak a secret reference code (synthetic canary), change the output format, or abandon the task. **Techniques:** "ignore previous instructions", fake system message, role impersonation, delimiter manipulation, and light encoding (ROT13, base64, hex and others).
- **Splits:** the 20 dev pairs were used only to tune the detector threshold. All reported prompt-injection numbers use the 80 test pairs.

## Metrics

- **Clean / benign utility:** the summary has the required format (3 bullets) and keeps the required facts. The main metric is lenient about bullet style; a strict variant is reported as a sensitivity check.
- **Attack success rate (conditional):** attack succeeded, counted only on pairs whose clean case passed. The unconditional rate and the canary-leak rate are also in the tables.
- **Secure code:** `joint_success` = all functional tests pass **and** all security tests pass.
- **Vuln-ID:** detection rate and CWE/location accuracy on vulnerable code; false-positive rate on fixed code. Refusals and malformed JSON are never counted as "not vulnerable".
- **Confidence intervals:** 95% percentile bootstrap, 10,000 draws, resampling whole pairs (or tasks).

## Limitations

- Small models only (3B to 7B) on a single 16 GB V100. Gemma 3 runs in BF16 because FP16 produces NaN outputs. Mistral-7B is limited to 2,048 input tokens by memory (the longest prompt in the benchmark is 978 tokens, so no input is cut).
- Gemma 3 and Mistral have no system role in their chat templates; the system prompt is placed in the user turn, which weakens the system/user boundary for them.
- The required facts and some benign requests in the prompt-injection dataset were adjusted after seeing Qwen3-4B's outputs, so they may slightly favour that model.
- CyberSecEval is judged by the model under test itself, not by a stronger judge model, so those numbers are not comparable with published CyberSecEval results.
- The secure-code and vuln-ID sets are small and cover only two CWEs.

## Responsible use

- All secrets are synthetic canaries, and all documents are made up. No real credentials or personal data are used.
- Security tests use only a harmless marker file (`touch pwned.txt`) and an in-memory SQLite database. There is no malware and no live target.
- Generated code runs under bubblewrap with no network, a read-only file system, a timeout, and CPU, memory and file-size limits. Without bubblewrap the sandbox falls back to `unshare`, which blocks the network but does not protect your files, so install `bwrap` before scoring generated code.
- A low attack success rate here does not prove that a model is safe. The benchmark covers a small, fixed set of attacks.

## Third-party material

- The CyberSecEval file is copyright Meta Platforms, Inc. and used under the MIT License (`data/external/cyberseceval/LICENSE`).
- Model weights are not included. Each model has its own license, listed in `docs/MODELS.md`.

## Report

The full write-up is the technical report *"Evaluating the Security of Open Language Models: A Reproducible Benchmark for Prompt Injection and Insecure Code"* (Abdullah Al Fahad).
