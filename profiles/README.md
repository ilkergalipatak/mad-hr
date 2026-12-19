# Profiles

MAD-HR keeps every language- or domain-specific resource in a profile, outside the code. The active profile is selected with the `PROFILE` setting (`.env` or environment variable):

| Profile | Purpose |
|---|---|
| `tr_ohs` (default) | Turkish occupational health and safety legislation. Reproduces the configuration reported in the paper. |
| `en_generic` | English, domain-neutral template for other legal corpora with a general and a special collection. |

## Structure

```
profiles/<name>/
├── profile.json            labels and the text blocks the judge and agents show to the LLM
├── prompts/                LLM prompts
│   ├── router_system.txt
│   ├── advocate_system.txt
│   ├── opponent_system.txt
│   ├── agent_user.txt              ({question} and {context} placeholders)
│   ├── judge_detect_system.txt
│   ├── judge_resolve_system.txt
│   ├── judge_synthesis_system.txt
│   └── judge_grounding_system.txt
├── lexicon/                patterns and word lists, one file per module
│   ├── chunker.json        article / section heading patterns used for clause-level chunking
│   ├── ingestion.json      OCR language, hierarchy levels and the file-name keywords that identify them
│   ├── retrieval.json      norm-relation statement patterns (relation-aware slot reservation)
│   ├── numeric.json        number words, units and numeric claim patterns (claim gate)
│   ├── normative.json      topics, qualifiers (at least / at most), modalities
│   ├── deontic.json        obligation / prohibition / permission patterns
│   ├── resolver.json       structured pre-detection report texts
│   ├── claim_gate.json     gate warnings and regeneration instruction
│   ├── grounding.json      answer headings checked by the grounding pass
│   └── direction.json      settings of the protectiveness-direction derivation
└── direction_table.json    protectiveness direction per (topic, unit), derived from the corpus
```

## Adapting MAD-HR to a new corpus

1. Copy `en_generic` (or `tr_ohs`) to `profiles/<your_profile>/`.
2. Edit the prompts so that they describe your domain, the two collections and the rules for resolving conflicts between them. Keep the JSON output keys unchanged; the code reads them.
3. Edit the lexicon files for the language and the document conventions of your corpus. Above all, adapt the article heading pattern (`chunker.json`), the hierarchy levels (`ingestion.json`), units and number words (`numeric.json`), and the topic list (`normative.json`).
4. Put the documents in `data/raw/general/` and `data/raw/special/`, set `PROFILE=<your_profile>` and build the index:
   ```bash
   python -m src.ingestion.indexer
   python -m src.ingestion.derive_direction_table
   ```
5. Run the tests (`python -m pytest -q`) and a few questions through `python cli.py ask "..." --details` to check each stage.

The collection names and data folders are settings (`COLLECTION_GENERAL`, `COLLECTION_SPECIAL`, `RAW_GENERAL_DIR`, `RAW_SPECIAL_DIR`), so several corpora can be indexed side by side.
