"""Module 3 - Knowledge-Graph compliance mapping engine (networkx).
Maps a detected threat type and/or forensic artefact type to candidate legal articles.
"""
import networkx as nx

G = nx.DiGraph()
ARTICLES = {
    ("CL", 2): "Hacking", ("CL", 6): "Infringement of Personal Data and Information",
    ("CL", 9): "Unauthorized Acquisition of Third Party's Codes and Ciphers",
    ("CL", 10): "Circumventing an Information Network with the Intention of Committing a Crime",
    ("CL", 42): "Cyberextortion and Cyber Threats", ("CL", 43): "Defamation and Slander",
    ("CL", 44): "Revealing Secrets and Invasion of Privacy",
    ("PDPL", 4): "Processing Personal Data without Consent", ("PDPL", 5): "Personal Data Processing Controls",
    ("PDPL", 6): "Terms of Consent to Data Processing", ("PDPL", 9): "Reporting Personal Data Breach",
    ("PDPL", 20): "Personal Data Security",
}
STATUTE = {"CL": "Federal Decree-Law No. 34 of 2021", "PDPL": "Federal Decree-Law No. 45 of 2021"}
for (law, n), title in ARTICLES.items():
    art = f"{law} Art. {n}"
    G.add_node(art, kind="LegalArticle", title=title)
    G.add_node(STATUTE[law], kind="Statute")
    G.add_edge(art, STATUTE[law], rel="PART_OF")
    G.add_edge(art, "Criminal" if law == "CL" else "Data protection", rel="HAS_CATEGORY")

TRIPLES = [  # (subject, relation, object)
    ("Extortion", "ENGAGES", "CL Art. 42"), ("Defamation", "ENGAGES", "CL Art. 43"),
    ("PrivacyInvasion", "ENGAGES", "CL Art. 44"), ("UnauthorisedAccess", "ENGAGES", "CL Art. 2"),
    ("CredentialTheft", "ENGAGES", "CL Art. 9"), ("VPNConcealment", "ENGAGES", "CL Art. 10"),
    ("Threat message", "EVIDENCES", "Extortion"), ("Defamatory post", "EVIDENCES", "Defamation"),
    ("Intimate image access", "EVIDENCES", "PrivacyInvasion"),
    ("Intimate image access", "CONTAINS", "Personal data (image)"),
    ("Cloud login artefact", "EVIDENCES", "UnauthorisedAccess"),
    ("Cloud login artefact", "CONTAINS", "Account credentials"),
    ("VPN/DNS-leak artefact", "EVIDENCES", "VPNConcealment"),
    ("Personal data (image)", "PROTECTED_BY", "CL Art. 6"), ("Personal data (image)", "PROTECTED_BY", "PDPL Art. 4"),
    ("Account credentials", "PROTECTED_BY", "PDPL Art. 20"), ("Account credentials", "PROTECTED_BY", "PDPL Art. 9"),
]
for s, r, o in TRIPLES:
    G.add_edge(s, o, rel=r)

def map_to_articles(node: str) -> list[str]:
    """Return every LegalArticle reachable from a threat or artefact node within 3 hops."""
    if node not in G:
        return []
    reach = nx.single_source_shortest_path_length(G, node, cutoff=3)
    return sorted(n for n in reach if G.nodes[n].get("kind") == "LegalArticle")

def accuracy(ground_truth: list[tuple[str, str]]) -> float:
    """ground_truth: (input node, expected article). Correct if expected article is returned."""
    ok = sum(exp in map_to_articles(inp) for inp, exp in ground_truth)
    return ok / len(ground_truth)

if __name__ == "__main__":
    for q in ["Threat message", "Intimate image access", "Cloud login artefact", "VPN/DNS-leak artefact"]:
        print(q, "->", map_to_articles(q))
