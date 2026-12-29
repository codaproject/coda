"""Build translation inputs from the written interviews kept for testing."""
import argparse
import json
import random

from train_mt import interviews, mishear, word_errors

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--interviews", required=True)
parser.add_argument("--hypotheses", nargs="+", required=True)
parser.add_argument("--transcripts", required=True)
parser.add_argument("--agreement", type=float, default=55)
parser.add_argument("--output", required=True)
args = parser.parse_args()
random.seed(0)
heard = word_errors(args.hypotheses, args.transcripts)
with open(args.output, "w") as out:
    for row in interviews(args.interviews, args.agreement, test=True):
        for kind, source in (
                ("case_interview", row["source"]),
                ("case_misheard", mishear(row["source"],
                                          heard[row["lang"]]))):
            out.write(json.dumps({
                "lang": row["lang"], "kind": kind, "id": row["id"],
                "source": source, "english": row["english"]},
                ensure_ascii=False) + "\n")
