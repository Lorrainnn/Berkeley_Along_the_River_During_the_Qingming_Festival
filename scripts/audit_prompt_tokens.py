"""Audit both SDXL tokenizers from an existing local model cache on CPU."""

import argparse
import json
from pathlib import Path


def audit(rows, tokenizers):
    results = []
    for row in rows:
        for name, tokenizer in tokenizers.items():
            limit = tokenizer.model_max_length
            for kind, prompts in [("positive", row["positive_prompts"]),
                                  ("negative", [row["negative_prompt"]])]:
                for index, prompt in enumerate(prompts):
                    ids = tokenizer(prompt, truncation=False, add_special_tokens=True)["input_ids"]
                    results.append({
                        "variant": row["variant"], "region": row["region"],
                        "tokenizer": name, "kind": kind, "prompt_index": index,
                        "tokens_with_special": len(ids), "limit": limit,
                        "truncated": len(ids) > limit,
                        "removed_text": tokenizer.decode(ids[limit - 1:-1]) if len(ids) > limit else "",
                    })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--model", required=True, help="Cached SDXL repo ID or local snapshot.")
    parser.add_argument("--cache-dir")
    parser.add_argument("--revision")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    from transformers import CLIPTokenizer

    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(destination)
    tokenizers = {
        name: CLIPTokenizer.from_pretrained(
            args.model, subfolder=name, cache_dir=args.cache_dir,
            revision=args.revision, local_files_only=True,
        ) for name in ["tokenizer", "tokenizer_2"]
    }
    result = audit(json.loads(Path(args.audit).read_text()), tokenizers)
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved {len(result)} tokenizer checks to {destination}")
