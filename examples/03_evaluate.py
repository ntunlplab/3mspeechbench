"""Compute the metrics with the Python API on a toy set of answers and summaries.

    pip install -e .
    python examples/03_evaluate.py

For real runs, score the records written by the inference commands:
    python -m threem.metrics --dataset global_mmlu --model voxtral-mini
"""
from threem import parsing
from threem.metrics import mcqa
from threem.metrics import rouge as rouge_metric

# Two questions, each answered for five speakers: (item id, raw model reply, gold letter).
replies = [
    ("q1", "The moon orbits the Earth.\nAnswer: B", "B"),
    ("q1", "Answer: B", "B"),
    ("q1", "I think it is (b).\nAnswer: B", "B"),
    ("q1", "Answer: C", "B"),
    ("q1", "I cannot tell from the audio.", "B"),      # unparsed: not counted as an answer
    ("q2", "Answer: A", "D"),
    ("q2", "Answer: D", "D"),
    ("q2", "Answer: A", "D"),
    ("q2", "Answer: C", "D"),
    ("q2", "Answer: D", "D"),
]
predictions = [parsing.parse_mcqa_answer(text)[0] for _, text, _ in replies]

accuracy = mcqa.accuracy((p, gold) for p, (_, _, gold) in zip(predictions, replies))
consistency = mcqa.consistency((item, p) for p, (item, _, _) in zip(predictions, replies))
print(f"accuracy     {accuracy['accuracy']:.1f}  (valid answers: {accuracy['n_valid']}/{accuracy['n_rows']})")
print(f"C^qa         {consistency['consistency']:.1f}  per item: "
      + ", ".join(f"{k}={v:.2f}" for k, v in consistency["per_item"].items()))

reference = "Air pollution causes 50,000 early deaths in the UK each year, a report warns."
summary = "A report warns that air pollution causes 50,000 premature deaths a year in the UK."
scores = rouge_metric.rouge(summary, reference)
print("ROUGE-1/2/L  " + " / ".join(f"{100 * scores[k]:.1f}" for k in ("rouge1", "rouge2", "rougeL")))
