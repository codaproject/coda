"""Translate a test set the way CODA does, with a local NLLB conversion.

CODA translates each sentence on its own. With --whole the sentences of an
input are translated together instead, so each has the others for context.
"""
import argparse
import json
import re
import time
from functools import lru_cache

from coda.translate import ct2


class LocalTranslator(ct2.CTranslate2Translator):
    path = None

    @lru_cache
    def load(self):
        if not self.path:
            return super().load()
        import ctranslate2
        from transformers import AutoTokenizer
        return (ctranslate2.Translator(self.path, compute_type="int8"),
                AutoTokenizer.from_pretrained(self.path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", help="Folder, CODA's nllb-1.3b by default")
    parser.add_argument("--whole", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.whole:
        ct2.SENTENCE_END = re.compile("$^")
    translator = LocalTranslator("nllb-1.3b")
    translator.path = args.model
    translator.load()
    start, words = time.time(), 0
    with open(args.output, "w") as out:
        for row in map(json.loads, open(args.input)):
            text = translator._translate(
                row["source"], translator.normalize_language(row["lang"]))
            words += len(row["source"].split())
            out.write(json.dumps({**row, "translation": text},
                                 ensure_ascii=False) + "\n")
    print("%.0f words a second" % (words / (time.time() - start)))
