"""Print chrF of each translated test set, by language and kind of input."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import sacrebleu

table = {}
for path in sorted(Path(sys.argv[1]).glob("*.jsonl")):
    pairs = defaultdict(lambda: ([], []))
    cases = defaultdict(list)
    for row in map(json.loads, open(path)):
        if row["kind"] == "case_asr40":
            # Rejoin the chunks of a case before scoring
            case = row["lang"], row["id"].split("/")[0], row["english"]
            cases[case].append(row["translation"])
        elif row["english"]:
            hypotheses, references = pairs[row["lang"], row["kind"]]
            hypotheses.append(row["translation"])
            references.append(row["english"])
    for (lang, _, english), texts in cases.items():
        hypotheses, references = pairs[lang, "case_asr40"]
        hypotheses.append(" ".join(texts))
        references.append(english)
    table[path.stem] = {key: sacrebleu.corpus_chrf(h, [r]).score
                        for key, (h, r) in pairs.items()}
print(pd.DataFrame(table).T.sort_index(axis=1).round(1).to_string())
