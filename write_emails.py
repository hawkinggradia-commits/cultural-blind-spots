"""
write_professor_emails.py
Generates 10 personalised professor cold emails for Somesh Hadimani
targeting UK and Australian universities — with scholarship ask.
"""
from pathlib import Path

OUT = Path("roadmap_outputs/professor_emails_uk_au")
OUT.mkdir(parents=True, exist_ok=True)

# ── Student profile ───────────────────────────────────────────────────────────
NAME      = "Somesh Hadimani"
SCHOOL    = "Government PU College Bailhongal, Yargatti, Karnataka"
CITY      = "Yargatti"        # village of ~5,000 people, Belagavi district
STATE     = "Karnataka, India"
GRADE     = "12"
GITHUB    = "https://github.com/hawkinggradia-commits/cultural-blind-spots"
DEMO      = "https://cultural-blind09-spots.streamlit.app"

# Real experiment numbers
AVG_EN     = "0.8379"
AVG_ML     = "0.7037"
REDUCTION  = "16.0"
TOP_WORD   = "Adda (আড্ডা)"
TOP_SCORE  = "1.010"
CONTROL    = "0.562"
RATIO      = "1.5"

BACKGROUND = f"""A word about my background: I study at a government-funded public college
in Yargatti — a small town of roughly 5,000 people in the Belagavi district of
rural Karnataka, India. I do not have access to a university lab, a research
mentor, or institutional computing resources. Every line of code in this project
was written on a personal laptop, every concept self-taught through papers and
online resources. I am the first person at my college to publish open-source AI
research.

I share this not to seek sympathy, but because it is directly relevant to why
I am writing to you: I cannot afford an international university education
without financial support. My research demonstrates, I hope, that the only
thing separating me from students at well-resourced institutions is access —
not ability or drive."""

SCHOLARSHIP_ASK = """I am writing to you not only for academic feedback but also to ask, respectfully,
whether you are aware of any scholarships, bursaries, or research opportunities
at your institution that support international students from low-income
backgrounds in India. Even a pointer to the right funding page or contact
person at your university would be transformative for me.

Specific scholarships I have already identified and plan to apply to:
  [UK]  Chevening Scholarship | Commonwealth Scholarship | university merit awards
  [AU]  Australia Awards Scholarship | university international merit scholarships

If you know of any research studentships, summer programmes, or funded
positions in your group that welcome self-taught students from developing
countries, I would be deeply grateful to learn about them."""

# ── 10 target professors ──────────────────────────────────────────────────────
professors = [
    # ── UK ────────────────────────────────────────────────────────────────────
    {
        "file":       "UK_01_Edinburgh_MirellaLapata.txt",
        "country":    "UK",
        "name":       "Prof. Mirella Lapata",
        "email":      "mlap@inf.ed.ac.uk",
        "title":      "Professor",
        "university": "University of Edinburgh",
        "dept":       "School of Informatics",
        "lab":        "Edinburgh NLP Group",
        "focus":      "multilingual NLP, cross-lingual text generation, and semantic representation",
        "paper":      '"Structured Summarization of Academic Publications" and cross-lingual transfer work',
        "why":        (
            "The Edinburgh NLP Group's work on meaning representation across languages "
            "is precisely the theoretical foundation my cosine-similarity audit builds on. "
            "Your lab measures how well models represent meaning — I measure where they fail."
        ),
        "scholarship": "University of Edinburgh Global Scholarship / EPSRC studentships",
    },
    {
        "file":       "UK_02_Sheffield_MarkstevensOn.txt",
        "country":    "UK",
        "name":       "Prof. Mark Stevenson",
        "email":      "mark.stevenson@sheffield.ac.uk",
        "title":      "Professor",
        "university": "University of Sheffield",
        "dept":       "Department of Computer Science",
        "lab":        "Sheffield NLP Group",
        "focus":      "multilingual NLP, information extraction, and low-resource languages",
        "paper":      "your group's work on multilingual information extraction and word sense disambiguation",
        "why":        (
            "Sheffield NLP's focus on word sense and meaning across languages maps directly "
            "onto what I measured: how word senses collapse when Indian words pass through "
            "English-centric embedding spaces."
        ),
        "scholarship": "University of Sheffield International Merit Scholarship / UKRI studentships",
    },
    {
        "file":       "UK_03_Cambridge_AnnaKorhonen.txt",
        "country":    "UK",
        "name":       "Prof. Anna Korhonen",
        "email":      "alk23@cam.ac.uk",
        "title":      "Professor",
        "university": "University of Cambridge",
        "dept":       "Language Technology Lab",
        "lab":        "Cambridge Language Technology Lab",
        "focus":      "multilingual NLP, cognitive models of language, and low-resource settings",
        "paper":      "your research on cross-lingual verb semantics and multilingual distributional models",
        "why":        (
            "Your work on how verbs behave differently across languages — capturing "
            "the cultural embedding of meaning in grammar — is exactly the phenomenon "
            "I quantified at the word-embedding level for Indian philosophical vocabulary."
        ),
        "scholarship": "Cambridge Commonwealth Trust / Gates Cambridge Scholarship",
    },
    {
        "file":       "UK_04_Imperial_LuciaSpecia.txt",
        "country":    "UK",
        "name":       "Prof. Lucia Specia",
        "email":      "l.specia@imperial.ac.uk",
        "title":      "Professor",
        "university": "Imperial College London",
        "dept":       "Department of Computing",
        "lab":        "Imperial NLP Group",
        "focus":      "machine translation quality, multilingual fairness, and low-resource NLP",
        "paper":      '"Predicting Machine Translation Adequacy" and multilingual quality estimation work',
        "why":        (
            "Your quality estimation research measures how much meaning survives "
            "machine translation — my distortion score measures the same thing "
            "at the embedding level, before translation even occurs. "
            "The two methodologies are complementary."
        ),
        "scholarship": "Imperial International Scholarship / President's PhD Scholarships",
    },
    {
        "file":       "UK_05_Manchester_NLP.txt",
        "country":    "UK",
        "name":       "Dr. Riza Batista-Navarro",
        "email":      "riza.batista@manchester.ac.uk",
        "title":      "Dr.",
        "university": "University of Manchester",
        "dept":       "Department of Computer Science",
        "lab":        "Manchester NLP Group",
        "focus":      "multilingual NLP, biomedical language processing, and cross-lingual transfer",
        "paper":      "your work on cross-lingual NLP and multilingual text mining",
        "why":        (
            "Manchester NLP's cross-lingual transfer work resonates with my finding "
            "that switching from an English-centric to a multilingual model reduces "
            "Indian-language distortion by 16% — the architecture choice matters enormously."
        ),
        "scholarship": "University of Manchester President's Doctoral Scholar Award",
    },
    # ── Australia ─────────────────────────────────────────────────────────────
    {
        "file":       "AU_01_Melbourne_TimothyBaldwin.txt",
        "country":    "Australia",
        "name":       "Prof. Timothy Baldwin",
        "email":      "tb@ldwin.net",
        "title":      "Professor",
        "university": "University of Melbourne",
        "dept":       "School of Computing and Information Systems",
        "lab":        "Melbourne NLP Group",
        "focus":      "low-resource NLP, multilingual language models, and lexical semantics",
        "paper":      '"How Much Progress Have We Made on RST Discourse Parsing?" and low-resource NLP surveys',
        "why":        (
            "Your lab's deep engagement with low-resource and under-represented languages "
            "makes it the most natural home for this work globally. "
            "Indian languages are simultaneously spoken by 1.4 billion people "
            "and drastically under-represented in embedding model training data — "
            "a paradox your lab is uniquely positioned to address."
        ),
        "scholarship": "Melbourne International Undergraduate Scholarship (MIUS) / Graduate Research Scholarships",
    },
    {
        "file":       "AU_02_Melbourne_TrevorCohn.txt",
        "country":    "Australia",
        "name":       "Prof. Trevor Cohn",
        "email":      "tcohn@unimelb.edu.au",
        "title":      "Professor",
        "university": "University of Melbourne",
        "dept":       "School of Computing and Information Systems",
        "lab":        "Melbourne NLP Group",
        "focus":      "probabilistic NLP, multilingual models, and cultural analysis in language",
        "paper":      "your work on multilingual structured prediction and cultural variation in language models",
        "why":        (
            "Your group's work on cultural variation and structured probabilistic "
            "NLP directly addresses the theoretical question my paper raises: "
            "is cultural bias in embeddings a data problem, an architecture problem, "
            "or a fundamental representational limit?"
        ),
        "scholarship": "Melbourne International Undergraduate Scholarship / Research Training Program",
    },
    {
        "file":       "AU_03_Monash_NLP.txt",
        "country":    "Australia",
        "name":       "Prof. Lea Frermann",
        "email":      "lea.frermann@unimelb.edu.au",
        "title":      "Dr.",
        "university": "University of Melbourne",
        "dept":       "School of Computing and Information Systems",
        "lab":        "Melbourne NLP Group",
        "focus":      "cultural change in language, computational semantics, and NLP fairness",
        "paper":      '"Inducing Word Sense Structures" and cultural meaning change in NLP',
        "why":        (
            "Your research on how meaning changes over time and across cultures "
            "is the diachronic counterpart to what I measured synchronically: "
            "at any given moment, Indian cultural words exist in a different "
            "semantic neighbourhood for English-centric models than for their speakers."
        ),
        "scholarship": "Melbourne International Undergraduate Scholarship / ARC-funded positions",
    },
    {
        "file":       "AU_04_ANU_StephenMacNamara.txt",
        "country":    "Australia",
        "name":       "Prof. Mark Johnson",
        "email":      "mark.johnson@mq.edu.au",
        "title":      "Professor",
        "university": "Macquarie University",
        "dept":       "Department of Computing",
        "lab":        "Macquarie Language Technology Group",
        "focus":      "computational linguistics, multilingual parsing, and language model evaluation",
        "paper":      "your work on Bayesian NLP and multilingual grammar induction",
        "why":        (
            "Macquarie's strength in computational linguistics and language model "
            "evaluation is directly relevant — my distortion metric is essentially "
            "a new evaluation dimension that measures cultural fidelity rather than "
            "grammatical or factual accuracy."
        ),
        "scholarship": "Macquarie University International Scholarship (MQIS)",
    },
    {
        "file":       "AU_05_Queensland_NLP.txt",
        "country":    "Australia",
        "name":       "Prof. Ekaterina Vylomova",
        "email":      "evylomova@unimelb.edu.au",
        "title":      "Dr.",
        "university": "University of Melbourne",
        "dept":       "School of Computing and Information Systems",
        "lab":        "Melbourne NLP Group",
        "focus":      "morphological NLP, low-resource and endangered language modelling",
        "paper":      '"SIGMORPHON 2020 Shared Task 0" and low-resource morphological modelling',
        "why":        (
            "Your work on morphologically rich and low-resource languages — "
            "languages that standard NLP tools fail on — is exactly the lens "
            "needed for Indian scripts like Kannada and Tamil, where morphological "
            "complexity compounds the embedding distortion I measured."
        ),
        "scholarship": "Melbourne Research Scholarship / Destination Australia Program",
    },
]

# ── Email template ────────────────────────────────────────────────────────────
TEMPLATE = """\
TO:      {email}
SUBJECT: Student Researcher from Rural India: Open-Source AI Cultural Bias Audit — Seeking Feedback & Scholarship Guidance

---

Dear {title} {last_name},

My name is {NAME}, and I am a Grade {GRADE} student writing to you from {CITY},
a small town in rural Karnataka, India.

I am reaching out because of your work on {focus} — specifically {paper}.
I have spent the past several weeks completing an independent research project
that I believe connects directly to your lab's interests, and I am hoping you
might offer 10 minutes of expert feedback.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
THE RESEARCH
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

I built an open-source pipeline that quantifies semantic drift in AI embedding
models when processing culturally unique Indian language words — using cosine
distance across a three-way similarity triangle:

    original word  →  English translation  →  back-translation

This gives a mathematical "Distortion Score" D ∈ [0, 1+] measuring exactly
how much cultural meaning an embedding model loses or inverts.

KEY FINDINGS across 41 words in 9 Indian languages:

  • English-centric model (all-MiniLM-L6-v2):
    Average distortion = {AVG_EN}  ← all 41 words: CRITICAL severity

  • Multilingual model (paraphrase-multilingual-MiniLM-L12-v2):
    Average distortion = {AVG_ML}  ← {REDUCTION}% improvement

  • Most severe blind spot: {TOP_WORD} (Bengali)
    Distortion = {TOP_SCORE} — EXCEEDS the theoretical maximum of 1.0
    (the model does not just lose the meaning — it inverts it)

  • Control words (computer, water): avg distortion = {CONTROL}
    Ratio (Indian cultural vocabulary / control) = {RATIO}×

WHY {lab} SPECIFICALLY: {why}

LIVE DEMO:   {DEMO}
SOURCE CODE: {GITHUB}
MANUSCRIPT:  Under review — Journal of Emerging Investigators (JEI)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MY BACKGROUND
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{BACKGROUND}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
A RESPECTFUL REQUEST REGARDING FUNDING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{SCHOLARSHIP_ASK}

I am specifically interested in opportunities at {university}.
The {scholarship} would be transformative for a student in my circumstances.
If you have a moment to point me toward the right contact or funding page,
I would be profoundly grateful.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Even a single sentence of feedback on my methodology — from someone with your
expertise — would carry more weight than months of self-study. Thank you deeply
for your time and for your important contributions to multilingual NLP.

With great respect,

{NAME}
Grade {GRADE} | {SCHOOL}
{CITY}, {STATE}
GitHub:    {GITHUB}
Live Demo: {DEMO}

---
[ NOTES BEFORE SENDING — DELETE THIS SECTION ]
  * Double-check the email address on the professor's lab page
  * Add one sentence referencing a SPECIFIC paper of theirs by exact title
  * Send Tuesday or Wednesday, 9–11am UK/AU local time
  * Follow up ONCE after 2 weeks if no reply
  * Scholarship to research: {scholarship}
"""

for p in professors:
    last_name = p["name"].split()[-1]
    body = TEMPLATE.format(
        email=p["email"], title=p["title"], last_name=last_name,
        NAME=NAME, GRADE=GRADE, CITY=CITY, STATE=STATE,
        SCHOOL=SCHOOL, GITHUB=GITHUB, DEMO=DEMO,
        focus=p["focus"], paper=p["paper"],
        AVG_EN=AVG_EN, AVG_ML=AVG_ML, REDUCTION=REDUCTION,
        TOP_WORD=TOP_WORD, TOP_SCORE=TOP_SCORE,
        CONTROL=CONTROL, RATIO=RATIO,
        lab=p["lab"], why=p["why"],
        BACKGROUND=BACKGROUND,
        SCHOLARSHIP_ASK=SCHOLARSHIP_ASK,
        university=p["university"],
        scholarship=p["scholarship"],
    )
    (OUT / p["file"]).write_text(body, encoding="utf-8")
    flag = "🇬🇧" if p["country"] == "UK" else "🇦🇺"
    print(f"  {flag}  {p['file']}")

print(f"\n[DONE] 10 email files written to: {OUT}")
print("\nSEND ORDER (most receptive first):")
print("  1. Prof. Timothy Baldwin — Melbourne (most aligned with Indian language work)")
print("  2. Prof. Mirella Lapata  — Edinburgh (top UK multilingual NLP)")
print("  3. Prof. Lucia Specia   — Imperial  (translation quality + fairness)")
print("  4. Dr.  Lea Frermann    — Melbourne (cultural meaning change)")
print("  5. Prof. Trevor Cohn    — Melbourne (cultural variation in LLMs)")
