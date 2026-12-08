# Chemical–Disease Extraction from Biomedical Abstracts (BC5CDR)

**How much do entity errors cost a relation extraction pipeline?**

This project builds a two-stage NLP pipeline on the BioCreative V Chemical-Disease Relation (BC5CDR)
corpus. Stage one finds chemical and disease mentions in PubMed abstracts and links them to MeSH
identifiers. Stage two decides which chemicals the abstract says *induce* which diseases. The pipeline is
then run twice, once with the dataset's gold entities and once with its own predicted entities, to measure
how much of the end-to-end loss starts before the relation classifier ever sees the text.

It was a two-person course project for DS250. The short answer: **the entity steps lose more relations
than the relation classifier does, and most of that loss is in MeSH normalisation, not in finding the
mentions.**

| | Test result |
|---|---|
| NER, BiomedBERT, strict F1 | **0.886** (dictionary baseline 0.707) |
| Relation extraction, gold entities, F1 | **0.663** (best co-occurrence baseline 0.429) |
| Relation extraction, predicted entities (end to end), F1 | **0.518** |
| Gold relations lost because an entity identifier was missing | **37%** (classifier misses: 22%) |

![NER and RE pipeline](docs/figures/pipeline.png)

---

## Why this problem

Resources such as the Comparative Toxicogenomics Database, which records which chemicals cause which
diseases, are curated by people reading papers by hand. Text mining can help, but only if both steps work:
a relation can only be found between entities that were recognised and identified first. Relation
extraction is usually reported with gold entities, which hides how much of a real system's error comes
from the entity side. This project measures that gap directly.

BC5CDR also has a built-in generalisation test: 36% to 39% of the mentions in the dev and test splits never
appear in the training data, so a model cannot do well by memorising names.

## Dataset

- **Source:** BC5CDR [Li et al., 2016], downloaded from the BigBIO collection on Hugging Face
  (`bigbio/bc5cdr`, Public Domain Mark 1.0).
- **Size:** 1,500 PubMed titles and abstracts, with the standard 500 / 500 / 500 train / dev / test split.
- **Entities:** 28,785 chemical and disease mentions (about 55% chemicals), each linked to a MeSH
  identifier where possible.
- **Relations:** 3,116 chemical-induced disease (CID) relations, about two per abstract. Relations are
  defined between **MeSH identifiers at abstract level**, not between text spans, and 24% to 30% of them
  never have both concepts in the same sentence.

Preprocessing converts the PubTator files into a shared JSON Lines format with character offsets
([`docs/data_schema.md`](docs/data_schema.md)). All 28,785 offsets match their source text, there are no
overlapping or nested spans, and no abstract is shared between splits.

## Approach

### 1. Named entity recognition

- **Model:** `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`, fine-tuned for BIO token
  classification (O, B/I-Chemical, B/I-Disease). Train split only, 5 epochs, learning rate 3e-5, batch
  size 8, seed 42; the checkpoint with the best dev F1 was kept (0.893).
- **Long abstracts:** 2.2% to 3.6% of abstracts exceed 512 subwords, so text is split into overlapping
  510-subword windows (128 overlap). Each subword takes its prediction from the window where it has the
  most context.
- **Label alignment:** character spans are converted to subword labels and back; the round trip recovers
  99.95% of gold mentions.
- **Baseline:** a longest-match dictionary of training-set mention strings, keeping only strings that are
  annotated in at least half of their occurrences (this filters out words like "lead").

### 2. MeSH normalisation

A transparent dictionary built from the training annotations (train + dev for the test split). Four steps,
first hit wins:

1. Expand abbreviations defined in the same abstract (Schwartz–Hearst), e.g. "acute liver failure (ALF)".
2. Exact lower-cased match.
3. Loose match ignoring punctuation, spaces and a plural "s".
4. Character 3–4-gram TF-IDF nearest neighbour, if cosine similarity ≥ 0.8.

A dictionary was chosen on purpose: it is fast, easy to inspect, and makes it possible to measure exactly
what is lost between NER and normalisation.

### 3. Relation extraction

- **Candidates:** every chemical × disease MeSH-id pair in an abstract (about 4 negatives per positive).
  Pairs are not restricted to one sentence, because that would cap recall at roughly 70%.
- **Model:** BiomedBERT over the whole abstract with `[CHEM]…[/CHEM]` and `[DIS]…[/DIS]` markers around
  every mention of the two concepts. The pair representation is `[CLS]` + mean of the chemical start
  markers + mean of the disease start markers, followed by a linear layer.
- **Training:** class-weighted cross-entropy (positive weight ≈ 4.2), 5 epochs, learning rate 2e-5, seed
  42. The decision threshold (0.80) was chosen on dev with gold entities and reused unchanged for the
  end-to-end run.
- **Baselines:** abstract co-occurrence (every candidate is positive) and same-sentence co-occurrence.

## Results (test split)

### NER

| Method | Matching | Precision | Recall | F1 | Chemical F1 | Disease F1 |
|---|---|---|---|---|---|---|
| Dictionary baseline | strict | 0.895 | 0.584 | 0.707 | 0.731 | 0.678 |
| BiomedBERT | strict | 0.860 | 0.912 | **0.886** | 0.928 | 0.835 |
| BiomedBERT | lenient | 0.909 | 0.964 | 0.935 | 0.951 | 0.917 |

On mentions **never seen in training**, BiomedBERT recalls 90.2% of chemicals and 80.1% of diseases. The
dictionary baseline recalls none by construction.

### MeSH normalisation (document-level concept scores)

| Input mentions | Precision | Recall | F1 |
|---|---|---|---|
| Gold mentions | 0.968 | 0.771 | 0.858 |
| BiomedBERT predictions | 0.919 | 0.733 | 0.815 |

### Relation extraction

| Method | Entities | Precision | Recall | F1 |
|---|---|---|---|---|
| Abstract co-occurrence | gold | 0.197 | 1.000 | 0.329 |
| Same-sentence co-occurrence | gold | 0.309 | 0.703 | 0.429 |
| BiomedBERT + entity markers | gold | 0.679 | 0.648 | **0.663** |
| BiomedBERT + entity markers | predicted | 0.693 | 0.414 | **0.518** |

![RE F1 on the test set](reports/figures/re_f1_comparison.png)

## Key findings

**1. The end-to-end drop is entirely a recall problem.** Swapping gold entities for predicted ones costs
0.145 F1, but precision does not fall (0.679 → 0.693). Recall falls from 0.648 to 0.414.

**2. The entity steps lose more relations than the classifier.** Every gold test relation was traced to
an outcome:

| Outcome (1,066 gold test relations) | Relations | Share |
|---|---|---|
| Found | 441 | 41.4% |
| Missed by the classifier (both ids were available) | 230 | 21.6% |
| Chemical id not predicted | 158 | 14.8% |
| Disease id not predicted | 168 | 15.8% |
| Neither id predicted | 69 | 6.5% |

395 relations (37%) were never candidates at all. When both identifiers were available, the classifier
recalled 65.7% of relations, close to its 0.648 with gold entities.

**3. Normalisation, not recognition, is the bottleneck.** Of the 464 relation arguments whose identifier
was missing, 78% belonged to a mention that NER *had found* but that the dictionary could not map to MeSH.
Only 8% were mentions NER missed or typed wrongly. 27% of predicted test mentions got no identifier,
which is why predicted entities produce 3,538 candidates instead of 5,405. Better normalisation looks like
the most promising place to improve the whole pipeline (not tested here).

**4. Cross-sentence relations are harder, but not the main source of misses.** With gold entities the
classifier finds 70.9% of same-sentence relations and 50.5% of cross-sentence ones. Cross-sentence pairs
are 30% of the gold relations but 42% of the misses; still, most misses are same-sentence pairs.

## Error analysis highlights

**NER (strict, 9,809 gold test mentions):** 347 missed, 493 boundary errors, 19 type errors, 939 spurious.

- **Boundaries matter more than types.** Boundary errors are 57% of false negatives and 75% of them are
  diseases ("glomerular hypertrophy" for "hypertrophy", "vasculitis" for a longer vasculitis phrase). Strict
  vs lenient F1 (0.886 vs 0.935) puts about five points on boundaries alone. Some of this likely reflects
  inconsistent annotation of modifiers.
- **Missed mentions are mostly unseen names** (66%): short symbols such as LNNA or 5-HT, adjective forms
  such as "arrhythmic", and pieces of compounds such as Zn in Cu/Zn-superoxide dismutase.
- **Type errors are rare** (0.2%). The typical pattern is a disease that contains a chemical name ("cocaine
  abuse") being truncated to the chemical.
- **Spurious predictions outnumber misses**, which is why precision is below recall. The most frequent are
  general terms such as "death" that the annotation guidelines may not cover.
- Abbreviations were *not* harder than other mentions (7.8% vs 8.9% error rate), against what the EDA
  suggested.

**Relation extraction (gold entities):**

- Missed relations often use no explicit causal wording ("a patient taking diphenylhydantoin") or bury the
  drug in a list in a later sentence.
- Several false positives involve one drug of a multi-drug regimen, or text that does describe an effect
  ("bupivacaine-induced cardiotoxicity") but where the annotation points elsewhere. The corpus annotations
  are non-exhaustive, so not every unlabelled pair is truly negative.

## Repository layout

```
bc5cdr-ner-re/
├── notebooks/
│   ├── 00_eda_bc5cdr.ipynb     dataset overview and exploratory analysis
│   ├── 01_ner.ipynb            NER: baseline, BiomedBERT, evaluation, normalisation, error analysis
│   └── 02_re.ipynb             RE: candidates, baselines, classifier results, cascade analysis
├── src/
│   ├── bc5cdr_io.py            PubTator parser, Document / Entity / Relation, JSONL load / save
│   ├── ner_data.py             character spans <-> subword BIO labels, sliding windows
│   ├── ner_baseline.py         dictionary tagger
│   ├── ner_eval.py             strict / lenient scoring and error categories
│   ├── normalize.py            mention -> MeSH id (abbreviations, exact, loose, TF-IDF)
│   ├── re_data.py              candidate pairs, sentence scope, entity-marker inputs
│   ├── re_baseline.py          co-occurrence baselines
│   ├── re_model.py             BiomedBERT pair classifier and training loop
│   └── re_eval.py              pair scoring, scope recall, cascade report
├── scripts/
│   ├── download_data.py        fetch the corpus from Hugging Face
│   ├── prepare_data.py         PubTator -> JSON Lines
│   └── run_re.py               train / evaluate the RE model from the command line
├── tests/                      pytest suite (no model download needed)
├── reports/                    RE results, training history, cascade report, figures
└── docs/
    ├── data_schema.md          shared JSON Lines format
    └── re_architecture_and_instructions.md   RE design decisions
```

`data/` and `models/` are generated locally and are not in git.

## Reproducing the results

Requires Python 3.10+. `requirements.txt` pins PyTorch 2.15 and Transformers 5.24, so the install is a few
GB. A GPU is recommended for training (roughly 5 to 10 minutes per NER run on a GPU, a few hours on CPU).

```bash
git clone https://github.com/jaymart-latigay/bc5cdr-ner-re.git
cd bc5cdr-ner-re
python -m venv .venv
source .venv/bin/activate            # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Get the data.** The corpus is not stored in this repository. Download it from Hugging Face and convert
it:

```bash
python scripts/download_data.py                                              # bigbio/bc5cdr -> data/raw/bc5cdr
python -m zipfile -e data/raw/bc5cdr/CDR_Data.zip data/raw/cdr_extracted     # unzip
python -m scripts.prepare_data                                               # -> data/processed/bc5cdr_{train,dev,test}.jsonl
python -m pytest -q                                                          # sanity check
```

**Run the pipeline.**

1. `notebooks/00_eda_bc5cdr.ipynb`: dataset statistics.
2. `notebooks/01_ner.ipynb`: trains BiomedBERT, evaluates NER and normalisation, and writes
   `data/predictions/ner_{dev,test}.jsonl` for the end-to-end run.
3. `python -m scripts.run_re train` then `python -m scripts.run_re evaluate`: trains the RE model and
   writes `reports/re_results.json`.
4. `notebooks/02_re.ipynb`: reads those outputs and builds the RE tables and figures.

Run commands from the project root so that `from src... import ...` resolves.

## Limitations

- **One run, one seed, no hyperparameter search.** Differences of a few hundredths should not be
  over-read, and no confidence intervals are reported. The RE threshold chosen on dev moved between 0.30
  and 0.80 across epochs.
- **Annotations are non-exhaustive** and treat modifiers inconsistently, so some "errors" may be in the
  reference rather than the model.
- **The normaliser is a simple dictionary.** It gives no identifier to 21% of gold mentions even with
  gold spans, which caps the whole pipeline.
- **RE input is cut at 512 subwords**, pairs are classified independently, and mentions without an
  identifier never form candidates. No method designed specifically for cross-sentence reasoning was used.
- **The causal claims about the cascade were not ablated.** The analysis attributes each lost relation to a
  cause, but it does not swap in gold annotations one component at a time.
- **Abstracts only.** BC5CDR covers PubMed abstracts on chemicals and diseases; nothing here shows how the
  models behave on full text or other domains.

## Team and credit

A two-person project for DS250.

- **Jaymart Latigay:** data parsing and shared schema, exploratory analysis, NER (BiomedBERT and
  dictionary baseline), MeSH normalisation, NER error analysis, and the NER and dataset parts of the
  report.
- **Francesca Nicole Rivera:** relation extraction (candidate generation, baselines, classifier,
  evaluation with gold and predicted entities, cascade and RE error analysis) and the RE parts of the
  report.

## References

- J. Li et al., "BioCreative V CDR task corpus: a resource for chemical disease relation extraction,"
  *Database*, 2016. doi:10.1093/database/baw068
- C.-H. Wei et al., "Assessing the state of the art in biomedical relation extraction: overview of the
  BioCreative V chemical-disease relation (CDR) task," *Database*, 2016. doi:10.1093/database/baw032
- Y. Gu et al., "Domain-specific language model pretraining for biomedical natural language processing,"
  *ACM Trans. Comput. Healthcare*, 2021. doi:10.1145/3458754
- J. A. Fries et al., "BigBIO: A framework for data-centric biomedical natural language processing,"
  NeurIPS Datasets and Benchmarks, 2022. https://huggingface.co/datasets/bigbio/bc5cdr
- A. S. Schwartz and M. A. Hearst, "A simple algorithm for identifying abbreviation definitions in
  biomedical text," PSB, 2003.
- L. Baldini Soares et al., "Matching the blanks: Distributional similarity for relation learning," ACL,
  2019. doi:10.18653/v1/P19-1279
- W. Zhou and M. Chen, "An improved baseline for sentence-level relation extraction," AACL-IJCNLP, 2022.
  doi:10.18653/v1/2022.aacl-short.21
- T. Wolf et al., "Transformers: State-of-the-art natural language processing," EMNLP Demos, 2020.
- H. Nakayama, "seqeval: A Python framework for sequence labeling evaluation," 2018.
- N. Sadvilkar and M. Neumann, "PySBD: Pragmatic sentence boundary disambiguation," NLP-OSS, 2020.
