<div align="center">

<br/>

```
██████╗ ██╗  ██╗ █████╗ ███████╗██╗  ██╗ █████╗
██╔══██╗██║  ██║██╔══██╗██╔════╝██║  ██║██╔══██╗
██████╔╝███████║███████║███████╗███████║███████║
██╔══██╗██╔══██║██╔══██║╚════██║██╔══██║██╔══██║
██████╔╝██║  ██║██║  ██║███████║██║  ██║██║  ██║
╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝
```

### **भाषा · భాష · மொழி · ಭಾಷೆ · ഭാഷ**

**Idiom-Aware Neural Machine Translation for Low-Resource Indic Languages**

*A Context-Sensitive English-to-Indic Translation Framework*

---

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Transformers](https://img.shields.io/badge/🤗_Transformers-4.x-FF6F00?style=flat-square)](https://huggingface.co/transformers)
[![NLLB-200](https://img.shields.io/badge/NLLB--200-600M_params-0064E1?style=flat-square&logo=meta&logoColor=white)](https://huggingface.co/facebook/nllb-200-distilled-600M)
[![Gradio](https://img.shields.io/badge/Gradio-v4+-F97316?style=flat-square)](https://gradio.app)
[![BLEU](https://img.shields.io/badge/BLEU-39.6–51.6-22C55E?style=flat-square)](https://github.com/mjpost/sacrebleu)
[![License](https://img.shields.io/badge/License-MIT-8B5CF6?style=flat-square)](LICENSE)
[![Colab](https://img.shields.io/badge/Run_on-Colab_T4-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com)
[![Woxsen](https://img.shields.io/badge/Woxsen_University-B.Tech_AIML_2025--26-DC2626?style=flat-square)](https://woxsen.edu.in)

<br/>

> *"The hybrid system processes idiomatic language the way a human interpreter does —*
> *by understanding what phrases **mean**, not just what words they contain."*

<br/>

</div>

---

## ◈ The Problem

Standard neural machine translation is trained on formal, grammatically regular text. When it encounters idiomatic English, it translates **words**, not **meaning**:

| English Idiom | Neural-Only Output | BHASHA Output |
|---|---|---|
| *burning the midnight oil* | "combustion of oil at midnight" ❌ | "studying very late into the night" ✅ |
| *raining cats and dogs* | "cats and dogs falling from sky" ❌ | "raining with extreme intensity" ✅ |
| *once in a blue moon* | "first blue-coloured moon" ❌ | "happening very rarely" ✅ |
| *kick the bucket* | "kick a bucket with foot" ❌ | "to die (informal)" ✅ |

For India's **855 million** Indic-language speakers, these mistranslations represent a real barrier to cross-lingual communication. BHASHA solves this.

---

## ◈ What is BHASHA?

**BHASHA** *(from Sanskrit: भाषा, "language")* is a three-pass hybrid translation pipeline that achieves idiomatic fidelity by intercepting figurative language **before** it reaches a neural model — and handling it the way a human translator would.

```
                    ┌─────────────────────────────────────────┐
                    │           BHASHA PIPELINE               │
                    └─────────────────────────────────────────┘

  English Input
       │
       ▼
  ┌─────────────┐    MATCH?    ┌──────────────────┐
  │  PASS 1     │─────YES─────▶│  Idiom Dictionary │──▶ Translation + Meaning Gloss
  │  35 Regex   │              │  (33 entries,     │
  │  Patterns   │              │   5 Indic scripts)│
  └─────────────┘              └──────────────────┘
       │ NO
       ▼
  ┌─────────────┐    MATCH?    ┌──────────────────┐
  │  PASS 2     │─────YES─────▶│  Phrase Dictionary│──▶ Translation
  │  Academic & │              │  (academic,       │
  │  Domain MWE │              │   greetings, etc.)│
  └─────────────┘              └──────────────────┘
       │ NO
       ▼
  ┌─────────────────────────────────────────────────┐
  │  PASS 3 — NLLB-200 (600M params)               │──▶ Neural Translation
  │  6-beam search · no_repeat_ngram=3              │
  │  repetition_penalty=1.2 · early_stopping=True   │
  └─────────────────────────────────────────────────┘
```

**Early-exit semantics**: every result includes a method label — `Idiom Dict`, `Corpus Cache`, `Phrase Dict`, or `NLLB-200` — so you always know *how* a translation was produced.

---

## ◈ Languages Supported

| Language | Script | NLLB-200 Code | Speakers | Family |
|---|---|---|---|---|
| **Telugu** | తెలుగు | `tel_Telu` | ~95M | Dravidian |
| **Hindi** | हिन्दी | `hin_Deva` | ~600M | Indo-Aryan |
| **Tamil** | தமிழ் | `tam_Taml` | ~78M | Dravidian |
| **Kannada** | ಕನ್ನಡ | `kan_Knda` | ~44M | Dravidian |
| **Malayalam** | മലയാളം | `mal_Mlym` | ~38M | Dravidian |

---

## ◈ Performance

**SacreBLEU evaluation** on a 50-sentence hand-curated reference suite (10 per language):

```
                BLEU Scores by Pass and Language
                ─────────────────────────────────
  Language    │ Idiom Pass │ Phrase Pass │ NLLB NMT │ Overall │ Rating
  ────────────┼────────────┼─────────────┼──────────┼─────────┼──────────
  Hindi       │   68.3     │    75.8     │   35.2   │  51.6   │ Excellent
  Telugu      │   62.4     │    71.2     │   28.5   │  44.1   │ Excellent
  Kannada     │   61.7     │    69.3     │   27.9   │  43.5   │ Excellent
  Tamil       │   60.1     │    68.4     │   26.8   │  41.2   │ Excellent
  Malayalam   │   57.8     │    64.9     │   24.3   │  39.6   │ Good
```

> **Key finding**: The idiom dictionary passes outperform the neural-only baseline by **+33 to +40 BLEU points** on idiomatic input — the exact class of sentences where standard NMT fails most severely.

---

## ◈ System Statistics

| Component | Detail |
|---|---|
| Idiom detection patterns | 35 compiled regex |
| Idiom dictionary entries | 33 across 8 semantic categories |
| Target languages | 5 (Telugu, Hindi, Tamil, Kannada, Malayalam) |
| Neural model | `facebook/nllb-200-distilled-600M` |
| BLEU reference pairs | 50 (10 per language) |
| Back-translation pivot languages | 5 (Hindi, French, German, Spanish, Arabic) |
| OPUS corpus pairs streamed | 500 per language per session |
| Idiom detection speed | < 1ms per sentence (C-speed regex) |

**Idiom dictionary categories:**
`Actions (8)` · `Greetings (6)` · `Emotions (5)` · `Secrets (3)` · `Academic (3)` · `Cost/Value (2)` · `Rarity (2)` · `Responsibility (2)`

---

## ◈ Architecture Deep Dive

### Pass 1 — Idiom Detection & Dictionary Lookup
- 35 compiled `re` patterns capture canonical forms *and* morphological variants (inflection, optional determiners, extensions)
- Matches trigger dictionary lookup returning translations in all 5 Indic scripts
- Each entry includes a **plain-English meaning gloss** surfaced in the UI
- If corpus enrichment is active, `_corpus_cache` entries are preferred over hand-crafted entries

### Pass 1b — OPUS Corpus Enrichment *(optional)*
- Streams 500 sentence pairs from `Helsinki-NLP/opus_books` via Hugging Face Hub
- Scans each English sentence against all 35 idiom patterns
- Matched Indic translations cached in-memory; naturalistic conversational register preferred

### Pass 2 — Phrase-Level Dictionary
- Handles academic and domain-specific MWEs: *"submit the assignment"*, *"best regards"*, etc.
- Longest-match-first substring search handles overlapping multi-word expressions

### Pass 3 — NLLB-200 Neural Translation
```python
# Generation parameters tuned for Indic output quality
model.generate(
    num_beams=6,
    no_repeat_ngram_size=3,
    repetition_penalty=1.2,
    length_penalty=0.8,
    early_stopping=True,
    max_new_tokens=512,
    forced_bos_token_id=tokenizer.lang_code_to_id[target_lang]
)
```

### Data Augmentation
- **Back-translation**: Route through pivot language → translate back → semantically faithful paraphrase with lexical variation
- **Synonym substitution**: 20+ word-pair lexicon; preserves original capitalisation and punctuation

---

## ◈ Project Structure

```
bhasha/
├── bhasha_main.ipynb          # 3-cell Jupyter notebook (Colab-ready)
│   ├── Cell 1: Imports, config, model loading
│   ├── Cell 2: Core logic
│   │   ├── IDIOM_PATTERNS     (35 regex)
│   │   ├── IDIOM_DICT         (33 entries × 5 languages)
│   │   ├── hybrid_translate() (3-pass pipeline)
│   │   ├── opus_enrich()      (corpus streaming)
│   │   ├── compute_bleu()     (SacreBLEU evaluation)
│   │   └── augment()          (back-translation + synonym sub)
│   └── Cell 3: Gradio app launch
├── README.md
└── requirements.txt
```

---

## ◈ Quick Start

### Prerequisites
```bash
# GPU strongly recommended (NLLB-200 inference on CPU is prohibitively slow)
# Google Colab T4 or equivalent
pip install transformers sacrebleu gradio datasets sentencepiece
```

### Run on Google Colab *(recommended)*
1. Open `bhasha_main.ipynb` in Google Colab
2. Set runtime to **T4 GPU** (`Runtime → Change runtime type → T4 GPU`)
3. Run **Cell 1** — installs dependencies and loads NLLB-200 (~2.4GB, one-time download)
4. Run **Cell 2** — initialises idiom patterns, dictionary, and pipeline functions
5. Run **Cell 3** — launches the Gradio interface with a public share link

### Run locally
```bash
git clone https://github.com/ajaysimhareddi/ajay-neurocore
cd bhasha
pip install -r requirements.txt
jupyter notebook bhasha_main.ipynb
```

---

## ◈ Gradio Application — Five Tabs

| Tab | Description |
|---|---|
| **Translate** | Primary interface: language selector, text input, corpus enrichment toggle, translation result with idiom badge, meaning gloss, BLEU score, and method label |
| **BLEU Scores** | Interactive dashboards: per-language Idiom / Phrase / NMT / Overall scores, Multi-Language Radar, Pass-by-Pass comparison line charts |
| **Idiom Dictionary** | Full dictionary with category filtering, sample translations across all 5 scripts, OPUS enrichment workflow visualisation |
| **Augmentation** | Back-translation through pivot languages and synonym substitution tools |
| **Overview** | System statistics summary: 35 patterns, 33 entries, 5 languages, 50 references, NLLB-200 600M |

---

## ◈ Example Translations

```
Input:    "She was burning the midnight oil to finish her thesis."
Language: Telugu
Method:   Idiom Dict
Output:   రాత్రంతా చదువుకుంటూంది
Meaning:  Working very late into the night
BLEU:     62.4
```

```
Input:    "It's raining cats and dogs outside."
Language: Hindi
Method:   Idiom Dict
Output:   बहुत तेज बारिश हो रही है
Meaning:  Raining with extreme intensity
BLEU:     68.3
```

```
Input:    "The train arrives at six."
Language: Telugu
Method:   NLLB-200
Output:   రైలు ఆరు గంటలకు వస్తుంది
BLEU:     28.5
```

---

## ◈ Technology Stack

| Component | Tool | Version |
|---|---|---|
| Neural MT model | `facebook/nllb-200-distilled-600M` | HF Hub |
| Model loading | Hugging Face Transformers | 4.x |
| Parallel corpus | `Helsinki-NLP/opus_books` | HF Datasets |
| BLEU scoring | SacreBLEU | Latest |
| Web interface | Gradio Blocks | v4+ |
| Compute | Google Colab T4 GPU | CUDA |
| Language | Python | 3.10 |

---

## ◈ Known Limitations

- **Dictionary coverage**: 33 idioms from a possible inventory of thousands; novel idioms fall through to the neural pass
- **Multi-idiom sentences**: Only the first matching regex pattern triggers dictionary resolution; remaining idioms are handled by NLLB-200
- **Evaluation scale**: 50-sentence BLEU suite is indicative, not comprehensive
- **Session persistence**: OPUS corpus cache is in-memory and does not persist across sessions
- **Hardware dependency**: GPU required for interactive latency; CPU inference is feasible but slow

---

## ◈ Roadmap

- [ ] **Expand dictionary to 200+ entries** via corpus frequency analysis
- [ ] **Fine-tune NLLB-200** on augmentation-generated idiom-rich pairs to close the NMT pass BLEU gap
- [ ] **Iterative multi-idiom handling** — sequential idiom substitution before neural translation
- [ ] **Bengali, Marathi, Gujarati** coverage (combined 200M+ speakers)
- [ ] **Bidirectional translation** — Indic-to-English with reverse idiom dictionary
- [ ] **Mobile deployment** via NLLB-200 quantization + knowledge distillation (Android / iOS offline)

---

## ◈ References

The system builds on the following foundational works:

1. Vaswani et al. (2017) — *Attention Is All You Need* · NeurIPS 2017
2. Costa-jussa et al. (2022) — *No Language Left Behind* · Meta AI · arXiv:2207.04672
3. Fan et al. (2021) — *Beyond English-Centric Multilingual MT* · JMLR 22(107)
4. Liu et al. (2020) — *Multilingual Denoising Pre-training for NMT* · TACL 8
5. Shao et al. (2018) — *Idiom Translation Using Seq2Seq Models* · IJCNLP Workshop
6. Tiedemann (2012) — *Parallel Data, Tools and Interfaces in OPUS* · LREC
7. Fadaee et al. (2017) — *Data Augmentation for Low-Resource NMT* · ACL
8. Papineni et al. (2002) — *BLEU: A Method for Automatic Evaluation of MT* · ACL

---

## ◈ Team

**Group Project — B.Tech. Artificial Intelligence & Machine Learning**
**School of Technology, Woxsen University · Academic Year 2025–26**
**Faculty Supervisor: Dr. Uday Chandra (Program Manager)**

| Name | Roll No. | Contribution | Profiles |
|---|---|---|---|
| **Ajay Simha Reddy** | 23WU0102172 | System architecture, NLLB-200 integration, idiom detection, BLEU evaluation | [GitHub](https://github.com/ajaysimhareddi/ajay-neurocore) · [HackerRank](https://www.hackerrank.com/profile/ajaysimhareddi) · [LeetCode](https://leetcode.com/problemset/) |
| **V. Vineela** | 23WU0102222 | Idiom dictionary construction, Telugu & Hindi translations, corpus enrichment pipeline | [GitHub](https://github.com/VineelaVasipalli/My_Projects_) · [HackerRank](https://www.hackerrank.com/profile/vineelavasipalli) · [LeetCode](https://leetcode.com/u/VineelaVasipalli/) |
| **Nisha Thanmai** | 23WU0102234 | Gradio UI design, data augmentation pipeline, back-translation | [GitHub](https://github.com/thanmai1826) · [HackerRank](https://www.hackerrank.com/profile/nishakelleti) · [LeetCode](https://leetcode.com/u/thanmaikelleti/) |
| **Spoorti** | 23WU0102196 | Tamil & Kannada translations, BLEU reference suite, results analysis | [GitHub](https://github.com/spoorti-tech) · [HackerRank](https://www.hackerrank.com/profile/spoortihalli) · [LeetCode](https://leetcode.com/u/Spoorti_Matamshetty) |
| **Sahaja** | 23WU0102176 | Malayalam translations, literature review, documentation | [GitHub](https://github.com/sahaja-05) · [HackerRank](https://www.hackerrank.com/profile/sahaja_sandasani) · [LeetCode](https://leetcode.com/u/Sahaja_3388/) |

---

## ◈ Plagiarism Report

| Metric | Score |
|---|---|
| Overall Similarity | **< 11%** ✅ |
| Internet Sources | 4% (domain-standard technical vocabulary) |
| Academic Publications | 5% (properly cited foundational works) |
| Student Papers | 2% (standard academic phrasing) |
| University Threshold | 15% |

*All methodology, analysis, and results content was composed independently by the project group.*

---

<div align="center">

**BHASHA** — *India's 855 million Indic-language speakers deserve machine translation*
*that understands what phrases mean, not just what words they contain.*

<br/>

Made with ❤️ at **Woxsen University, School of Technology** · 2025–26

</div>
