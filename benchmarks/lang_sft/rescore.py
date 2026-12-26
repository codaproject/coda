"""Print strict and spelling-tolerant scores of saved cluster results.

Clips whose text is also in the training transcripts are left out.
"""
import argparse
import json
from pathlib import Path

from scoring import normalize, score

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+")
    parser.add_argument("--train", required=True,
                        help="Transcripts from mt_sources.py")
    args = parser.parse_args()
    train = {normalize(json.loads(line)["source"])
             for line in open(args.train)}
    for path in args.results:
        data = json.loads(Path(path).read_text())
        keep = [r not in train for r in data["references"]]
        print(Path(path).stem, sum(keep), "of", len(keep), "clips")
        for result in data["results"]:
            pairs = [p for p, k in zip(zip(data["references"],
                                           result["texts"]), keep) if k]
            print(f"  {Path(result['model']).name[-22:]:22}",
                  f"{result['condition']:9}",
                  " ".join(f"{k} {v:.3f}" for k, v in score(pairs).items()))
