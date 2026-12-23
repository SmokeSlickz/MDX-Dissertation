"""Scores kg_mapping.py against reference_set.csv (columns: input, expected), which holds
the evidence-to-article links of Table 4.3. Prints the result and the rows of Table 4.6."""
import pandas as pd
from kg_mapping import G, map_to_articles, accuracy

ref = pd.read_csv("reference_set.csv").dropna()
pairs = list(zip(ref.input.str.strip(), ref.expected.str.strip()))
if not pairs:
    raise SystemExit("reference_set.csv is empty - add your reference mappings first")
for i in sorted({i for i, _ in pairs if i not in G}):
    print("WARNING: input is not a node in the graph:", i)
ok = sum(e in map_to_articles(i) for i, e in pairs)
print(f"assignments: {len(pairs)} (distinct: {len(set(pairs))}) correct: {ok} accuracy: {accuracy(pairs):.2f}")
extra = {(i, a) for i, _ in pairs for a in map_to_articles(i)} - set(pairs)
print("articles returned that are not in the reference set:", len(extra))
print("\nErrors for Table 4.6")
for i, e in pairs:
    if e not in map_to_articles(i):
        print(f"{i} | expected: {e} | engine returned: {', '.join(map_to_articles(i)) or 'nothing'}")
