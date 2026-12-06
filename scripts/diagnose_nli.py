"""Manual, synthetic-only CUDA diagnostic for pinned NLI label semantics."""
import json
import torch
from transformers import AutoModelForSequenceClassification

from citerepair.gpu import initialize, release
from citerepair.models import nli_tokenizer, revision
from citerepair.storage import read_json, ROOT


CASES = [
    ("A person named Ada wrote the paper.", "Ada wrote the paper."),
    ("A person named Ada wrote the paper.", "Ada authored the paper."),
    ("The park has 34 trails.", "The park has 35 trails."),
    ("Ada wrote the paper.", "Bob wrote the paper."),
    ("The game was released in 2017.", "The game was released in 2018."),
    ("Ada did not write the paper.", "Ada wrote the paper."),
    ("A message from his wife, Mia, drew Ethan Winters to the plantation in Dulvey, Louisiana.",
     "Ethan Winters was drawn to the plantation in Dulvey, Louisiana, by a message from his wife."),
]


def main():
    initialize()
    cfg = read_json(ROOT / "configs" / "default.json")
    try:
        for name in (cfg["nli_model"], cfg["evaluator_model"]):
            tokenizer = nli_tokenizer(name)
            model = AutoModelForSequenceClassification.from_pretrained(
                name, revision=revision(name), local_files_only=True,
                torch_dtype=torch.float16).to("cuda:0").eval()
            try:
                print(json.dumps({"model": name, "labels": model.config.id2label,
                                  "device": str(next(model.parameters()).device)}))
                for premise, hypothesis in CASES:
                    encoded = tokenizer(premise, hypothesis, return_tensors="pt", truncation=False).to("cuda:0")
                    with torch.inference_mode():
                        logits = model(**encoded).logits.float()[0].cpu()
                    probs = logits.softmax(-1)
                    print(json.dumps({"premise": premise, "hypothesis": hypothesis,
                                      "tokens": int(encoded["input_ids"].shape[1]),
                                      "logits": logits.tolist(),
                                      "probabilities": {model.config.id2label[i]: float(v)
                                                        for i, v in enumerate(probs)}}))
            finally:
                del model
                release()
    finally:
        release()


if __name__ == "__main__":
    main()
