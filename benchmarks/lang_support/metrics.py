"""Language-independent ASR scoring."""


def levenshtein_ops(reference, hypothesis, free_lead_in=False):
    """Return substitutions, deletions, insertions, and reference length.

    With free_lead_in, hypothesis tokens before the first reference token are
    not counted as insertions.
    """
    n, m = len(reference), len(hypothesis)
    distance = [[0] * (m + 1) for _ in range(n + 1)]
    operation = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        distance[i][0], operation[i][0] = i, "D"
    for j in range(1, m + 1):
        distance[0][j], operation[0][j] = 0 if free_lead_in else j, "I"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                distance[i][j], operation[i][j] = distance[i - 1][j - 1], "E"
            else:
                # Rank keys break distance ties toward substitution, then
                # insertion, so the S/D/I split stays stable across runs
                _, _, operation[i][j] = best = min(
                    (distance[i - 1][j - 1] + 1, 0, "S"),
                    (distance[i][j - 1] + 1, 1, "I"),
                    (distance[i - 1][j] + 1, 2, "D"),
                )
                distance[i][j] = best[0]
    i, j = n, m
    substitutions = deletions = insertions = 0
    while i or j:
        if free_lead_in and not i:
            break
        op = operation[i][j]
        if op == "E":
            i, j = i - 1, j - 1
        elif op == "S":
            substitutions, i, j = substitutions + 1, i - 1, j - 1
        elif op == "I":
            insertions, j = insertions + 1, j - 1
        elif op == "D":
            deletions, i = deletions + 1, i - 1
        else:
            raise AssertionError(f"No edit operation at {(i, j)}")
    return substitutions, deletions, insertions, n


def wer_details(reference, hypothesis, normalize, free_lead_in=False):
    """Return WER, S, D, I, N, and accuracy after normalization."""
    r, h = normalize(reference).split(), normalize(hypothesis).split()
    s, d, i, n = levenshtein_ops(r, h, free_lead_in)
    errors = s + d + i
    return (errors / n if n else float("nan"), s, d, i, n,
            (n - errors) / n if n else float("nan"))


def cer(reference, hypothesis, normalize, free_lead_in=False):
    """Return character error rate after normalization."""
    r = list(normalize(reference).replace(" ", ""))
    h = list(normalize(hypothesis).replace(" ", ""))
    s, d, i, n = levenshtein_ops(r, h, free_lead_in)
    return (s + d + i) / n if n else float("nan")


# Most adjacent words joined on either side when matching across spaces
MAX_JOIN = 4


def spacing_wer(reference, hypothesis, normalize, free_lead_in=False):
    """Return WER that does not count differences in word boundaries.

    Up to MAX_JOIN adjacent words on either side match at no cost when they
    spell the same text without spaces, so "sɛ deɛ" matches "sɛdeɛ".
    """
    r, h = normalize(reference).split(), normalize(hypothesis).split()
    n, m = len(r), len(h)
    r_joined = [["".join(r[i - a:i]) for a in range(min(MAX_JOIN, i) + 1)]
                for i in range(n + 1)]
    h_joined = [["".join(h[j - b:j]) for b in range(min(MAX_JOIN, j) + 1)]
                for j in range(m + 1)]
    distance = [[0 if free_lead_in else j for j in range(m + 1)]]
    for i in range(1, n + 1):
        row = [i]
        for j in range(1, m + 1):
            best = min(distance[i - 1][j] + 1, row[j - 1] + 1,
                       distance[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
            for a in range(1, len(r_joined[i])):
                for b in range(1, len(h_joined[j])):
                    if a + b > 2 and r_joined[i][a] == h_joined[j][b]:
                        best = min(best, distance[i - a][j - b])
            row.append(best)
        distance.append(row)
    return distance[n][m] / n if n else float("nan")
