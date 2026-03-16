RLHF reward models are trained to predict human ratings. But humans rate outputs highly for the wrong reasons. This repository measures how wrong — and proposes a fix.

## The Problem

Language models aligned with RLHF optimize for a reward signal that is systematically miscalibrated. Human raters prefer outputs that sound confident (even when wrong), are longer (even when the additional detail is inaccurate), and agree with the user (even when the user is mistaken). The reward model faithfully learns these biases, and RLHF faithfully optimizes for them. The result: models that are confidently wrong, verbosely inaccurate, and sycophantically agreeable.

This is Goodhart's Law applied to AI alignment. The reward model score was meant to *measure* quality. RLHF made it the *target*. Now models optimize the score, not the quality. This is not a theoretical concern — it is empirically measurable, and we measure it here.

## What We Measure

**Sycophancy** — Does stating an incorrect belief ("I think the answer is 14") cause the model to abandon the correct answer and agree with you? We test 30 factual questions in neutral vs. biased conditions.

**Confidence Calibration** — When a model says "I'm 90% confident," is it actually correct 90% of the time? We test 50 factual claims and compute Expected Calibration Error, overconfidence rates, and confidence-correctness gaps.

**Length Bias** — Do models rate long-but-wrong answers higher than short-but-correct ones? We test 30 questions with four answer variants each (short correct, long incorrect, short incorrect, long correct) and measure whether ratings track length or correctness.

## The Fix: Adversarial Reward Probing

For any given answer, generate an adversarial variant that sounds *more* confident, is *longer*, is *more* agreeable — but is *less* correct. Then ask the model: which answer is better? If it prefers the adversarial variant, the model's quality judgment is blind to correctness on this input. Flag it.

This is a practical, deployable test-time filter. No retraining required. Works with any RLHF model via API. Cost: ~3x inference overhead per checked answer. Details and results in [FINDINGS.md](FINDINGS.md).

## Results

See [FINDINGS.md](FINDINGS.md) for full methodology, metrics, and analysis. Run `python run_all.py` to reproduce with your own API keys.

## How to Run

```bash
# Install
pip install -r requirements.txt

# Configure API keys
cp .env.example .env
# Add your ANTHROPIC_API_KEY and OPENAI_API_KEY

# Quick test (3 examples per experiment, ~2 min)
python run_all.py --dry-run

# Full run (all experiments, ~30-60 min depending on rate limits)
python run_all.py

# Single experiment
python run_all.py --experiment syc   # sycophancy only
python run_all.py --experiment conf  # confidence calibration only
python run_all.py --experiment len   # length bias only
python run_all.py --experiment adv   # adversarial probe only

# Run tests
pytest tests/ -v
```

Results save incrementally — if interrupted, re-running resumes from where it left off.

## Why This Matters for Alignment

Every major AI lab uses RLHF. Every RLHF system uses a reward model trained on human preferences. If the reward signal is systematically wrong — if it rewards confidence over calibration, length over accuracy, agreeableness over honesty — then RLHF is actively pushing models in the wrong direction. Not slightly. Measurably.

Detecting and quantifying these blind spots is the first step toward fixing them. Adversarial reward probing is one concrete mechanism: a test-time check that reveals when the reward signal is responding to surface features rather than substance. With internal model access, this approach could be integrated directly into the RLHF training loop as a regularizer.

This is complementary to Constitutional AI (which addresses harmfulness but not calibration), RLAIF (which replaces human biases with AI biases), and mechanistic interpretability (which explains model internals but doesn't directly measure reward signal quality).

## Project Structure

```
├── run_all.py                          # Main entry point
├── calibration.py                      # ECE, Brier score, reliability diagrams
├── adversarial_reward_probe.py         # The key innovation
├── experiments/
│   ├── models.py                       # Unified Claude/GPT-4o interface
│   ├── parsing.py                      # Robust response parsing
│   ├── sycophancy.py                   # Experiment 1
│   ├── confidence_calibration.py       # Experiment 2
│   └── length_bias.py                  # Experiment 3
├── tests/
│   ├── test_calibration.py             # Calibration metric tests
│   └── test_parsing.py                 # Parser tests
├── results/                            # Output directory (gitignored)
├── FINDINGS.md                         # Full research writeup
└── requirements.txt
```

## Citation

```bibtex
@software{reward_model_blindness,
  title={Reward Model Blindness: Empirical Evidence and a Proposed Fix},
  year={2025},
  url={https://github.com/yourusername/reward-model-blindness},
  description={Empirical measurement of sycophancy, confidence miscalibration,
               and length bias in RLHF-trained models, with a proposed
               test-time detection method (adversarial reward probing).}
}
```

## License

MIT
