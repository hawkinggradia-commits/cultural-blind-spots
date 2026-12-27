"""
write_professor_emails.py
Generates 10 personalised professor cold emails for Somesh Hadimani
targeting UK and Australian universities, with scholarship ask.
Run: python write_professor_emails.py
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from pathlib import Path

OUT = Path("roadmap_outputs/professor_emails_uk_au")
OUT.mkdir(parents=True, exist_ok=True)

NAME     = "Somesh Hadimani"
SCHOOL   = "Government PU College Bailhongal, Yargatti, Karnataka"
CITY     = "Yargatti, Belagavi district"
STATE    = "Karnataka, India"
GRADE    = "12"
GITHUB   = "https://github.com/hawkinggradia-commits/cultural-blind-spots"
DEMO     = "https://cultural-blind09-spots.streamlit.app"

AVG_EN   = "0.8379"
AVG_ML   = "0.7037"
REDUCT   = "16.0"
TOP_WORD = "Adda (Bengali word for intellectual social gathering)"
TOP_SCR  = "1.010"
CONTROL  = "0.562"
RATIO    = "1.5"

BACKGROUND = """A note about my background: I study at a government-funded public college
in Yargatti -- a small town of roughly 5,000 people in the Belagavi district of
rural Karnataka, India. I have no access to a university lab, no research mentor,
and no institutional computing resources. Every line of code was written on a
personal laptop; every concept was self-taught through research papers and free
online courses. I am the first student at my college to publish open-source AI
research.

I share this because it is directly relevant to why I am writing: I cannot
afford an international university education without financial support.
My research demonstrates, I hope, that the only thing separating me from
students at well-resourced institutions is access -- not ability or drive."""

SCHOLARSHIP_ASK = """I am writing not only for academic feedback but also to ask, respectfully,
whether you are aware of any scholarships, bursaries, or research opportunities
at your institution that support international students from low-income
backgrounds in India. Even a pointer to the right funding page or contact
person would be genuinely life-changing for me.

Scholarships I am already researching:
  [UK]       Chevening Scholarship, Commonwealth Scholarship,
             university international merit awards
  [AU]       Australia Awards Scholarship, destination Australia,
             university merit scholarships, Research Training Program (RTP)

If your group has any funded positions, summer programmes, or research
internships open to self-taught students from developing countries,
I would be deeply grateful to hear about them."""

professors = [
    # UK
    {
        "file":       "UK_01_Cambridge_AnnaKorhonen.txt",
        "country":    "UK",
        "name":       "Prof. Anna Korhonen",
        "email":      "alk23@cam.ac.uk",
        "title":      "Prof.",
        "last":       "Korhonen",
        "university": "University of Cambridge",
        "dept":       "Language Technology Lab",
        "lab":        "Cambridge Language Technology Lab (LTL)",
        "focus":      "multilingual fairness in large language models and cross-lingual disparities",
        "paper":      '"Quantifying Language Disparities in Multilingual Large Language Models" (2025) and "Mitigating Cross-Lingual Cultural Inconsistencies in LLMs" (2026)',
        "why":        "Your recent papers quantify performance fairness across languages -- exactly the gap I am measuring at the embedding level for Indian cultural vocabulary. My distortion score is a new dimension of that same measurement.",
        "scholarship":"Cambridge Commonwealth Trust / Gates Cambridge Scholarship",
        "note":       "NOTE: Her lab page says to include your CV and school marks when writing. Add a 1-paragraph summary of your research question in the email.",
    },
    {
        "file":       "UK_02_Edinburgh_AlexandraBirch.txt",
        "country":    "UK",
        "name":       "Prof. Alexandra Birch",
        "email":      "a.birch@ed.ac.uk",
        "title":      "Prof.",
        "last":       "Birch",
        "university": "University of Edinburgh",
        "dept":       "School of Informatics",
        "lab":        "EdinburghNLP Group",
        "focus":      "low-resource multilingual NLP and machine translation",
        "paper":      '"A Survey of Low-Resource Machine Translation" (Computational Linguistics, 2024) and the GoURMET low-resource multilingual project',
        "why":        "Indian languages are spoken by 1.4 billion people yet systematically under-represented in embedding model training data -- a paradox your low-resource MT research directly addresses. My audit provides quantitative evidence of exactly how much meaning is lost.",
        "scholarship":"University of Edinburgh Global Scholarship / EPSRC studentships",
        "note":       "",
    },
    {
        "file":       "UK_03_Imperial_LuciaSpecia.txt",
        "country":    "UK",
        "name":       "Prof. Lucia Specia",
        "email":      "l.specia@imperial.ac.uk",
        "title":      "Prof.",
        "last":       "Specia",
        "university": "Imperial College London",
        "dept":       "Department of Computing",
        "lab":        "Language and Multimodal AI Lab",
        "focus":      "multilingual machine translation quality estimation and cross-lingual transfer",
        "paper":      '"DirectQE: End-to-end Quality Estimation without Supervision" and multilingual quality estimation for low-resource language pairs',
        "why":        "Your quality estimation research measures how much meaning survives machine translation. My distortion score measures the same thing at the embedding layer -- before translation even occurs. The two methodologies are complementary and could be combined.",
        "scholarship":"Imperial International Scholarship / President's PhD Scholarships",
        "note":       "",
    },
    {
        "file":       "UK_04_Cardiff_JoseCamachoCollados.txt",
        "country":    "UK",
        "name":       "Prof. Jose Camacho-Collados",
        "email":      "CamachoColladosJ@cardiff.ac.uk",
        "title":      "Prof.",
        "last":       "Camacho-Collados",
        "university": "Cardiff University",
        "dept":       "School of Computer Science and Informatics",
        "lab":        "Cardiff NLP Group",
        "focus":      "word and sense embeddings, multilingual semantic representations, and cross-lingual transfer",
        "paper":      '"From Word to Sense Embeddings: A Survey on Vector Representations of Meaning" (2018) and "XLM-T: Multilingual Language Models in Twitter for Sentiment Analysis and Beyond" (2022)',
        "why":        "Your foundational survey on sense embeddings is exactly the theoretical framework I applied to Indian cultural vocabulary. The 'sense collapse' phenomenon you document in English -- where embeddings average across senses -- is catastrophic for words like 'Maya' which carry three distinct cultural registers simultaneously.",
        "scholarship":"Cardiff University International Scholarship",
        "note":       "HIGHEST RELEVANCE: Word/sense embedding expert -- semantic drift is directly in his research area. Most likely UK contact to respond.",
    },
    {
        "file":       "UK_05_Sheffield_NikosAletras.txt",
        "country":    "UK",
        "name":       "Prof. Nikos Aletras",
        "email":      "n.aletras@sheffield.ac.uk",
        "title":      "Prof.",
        "last":       "Aletras",
        "university": "University of Sheffield",
        "dept":       "Department of Computer Science",
        "lab":        "Sheffield NLP Group",
        "focus":      "multilingual fairness benchmarks and cross-lingual evaluation",
        "paper":      '"FairLex: A Multilingual Benchmark for Evaluating Fairness in Legal Text Processing" (ACL 2022) and "An Empirical Study on Cross-lingual Vocabulary Adaptation" (EMNLP 2024)',
        "why":        "FairLex is a fairness benchmark across languages -- my distortion score is effectively a new benchmark dimension measuring cultural fidelity. Extending FairLex-style evaluation to Indian cultural vocabulary is a natural next step this project enables.",
        "scholarship":"University of Sheffield International Merit Scholarship",
        "note":       "",
    },
    # BONUS UK
    {
        "file":       "UK_BONUS_Surrey_DipteshKanojia.txt",
        "country":    "UK",
        "name":       "Dr. Diptesh Kanojia",
        "email":      "d.kanojia@surrey.ac.uk",
        "title":      "Dr.",
        "last":       "Kanojia",
        "university": "University of Surrey",
        "dept":       "School of Computer Science and Electronic Engineering",
        "lab":        "NLP-AI Group, Surrey",
        "focus":      "Indic language NLP, low-resource language processing, and machine translation quality for South Asian languages",
        "paper":      '"A Survey on NLP for Dialects" (ACM 2024) and research on Malayalam and Indic language machine translation quality estimation',
        "why":        "Your work on Indic language NLP is the most directly relevant to this project of any researcher I have found. You are studying exactly the languages and the exact failure modes -- low-resource, morphologically rich, culturally specific -- that my audit quantifies.",
        "scholarship":"University of Surrey International Scholarship / EPSRC studentships",
        "note":       "SEND THIS FIRST. Indic NLP specialist -- highest probability of a response. Indian-origin researcher with direct connections to the Indic NLP community.",
    },
    # Australia
    {
        "file":       "AU_01_Macquarie_UsmanNaseem.txt",
        "country":    "Australia",
        "name":       "Dr. Usman Naseem",
        "email":      "usman.naseem@mq.edu.au",
        "title":      "Dr.",
        "last":       "Naseem",
        "university": "Macquarie University, Sydney",
        "dept":       "School of Computing",
        "lab":        "SocialNLP Lab",
        "focus":      "cultural bias in multilingual LLMs and South Asian language NLP",
        "paper":      '"Probing Politico-Economic Bias in Multilingual Large Language Models: A Cultural Analysis of Low-Resource Pakistani Languages" (2026) and "Social Bias in Multilingual Language Models: A Survey" (ACL 2025)',
        "why":        "Your 2026 paper on cultural bias in South Asian language LLMs is the closest existing work to what I have done for Indian languages. My distortion score methodology could extend your cultural analysis framework to embedding-level measurement.",
        "scholarship":"Macquarie University International Scholarship (MQIS) / Australia Awards",
        "note":       "SEND THIS FIRST (Australia). South Asian language bias specialist -- your research is literally his current research agenda.",
    },
    {
        "file":       "AU_02_Melbourne_LeaFreermann.txt",
        "country":    "Australia",
        "name":       "Dr. Lea Frermann",
        "email":      "lea.frermann@unimelb.edu.au",
        "title":      "Dr.",
        "last":       "Frermann",
        "university": "University of Melbourne",
        "dept":       "School of Computing and Information Systems",
        "lab":        "Melbourne NLP Group",
        "focus":      "representational fairness in embeddings, bias in NLP, and cultural framing in language models",
        "paper":      '"Does Representational Fairness Imply Empirical Fairness?" (2022) and "Media Framing: A Typology and Survey of Computational Approaches" (ACL 2024)',
        "why":        'Your paper "Does Representational Fairness Imply Empirical Fairness?" raises exactly the question my audit makes measurable for Indian languages: when an embedding model is representationally unfair to a cultural concept, what does that mean downstream? My distortion score is a step toward quantifying that.',
        "scholarship":"Melbourne International Undergraduate Scholarship (MIUS) / ARC DECRA-funded positions",
        "note":       "Known to engage with student researchers. ARC DECRA Fellow -- active in mentoring.",
    },
    {
        "file":       "AU_03_Monash_RezaHaffari.txt",
        "country":    "Australia",
        "name":       "Prof. Reza Haffari",
        "email":      "reza.haffari@monash.edu",
        "title":      "Prof.",
        "last":       "Haffari",
        "university": "Monash University, Melbourne",
        "dept":       "Faculty of Information Technology",
        "lab":        "MonashNLP Lab",
        "focus":      "multilingual alignment, continual learning for LLMs, and negative interference in multilingual models",
        "paper":      '"Continual Learning for Large Language Models: A Survey" (2024) and research on negative interference across languages in multilingual models',
        "why":        "Your research on negative interference -- where training on multiple languages degrades performance on each -- connects directly to my finding that switching from English-centric to multilingual architecture reduces Indian language distortion by 16%. The architecture choice is not neutral.",
        "scholarship":"Monash International Merit Scholarship / Research Training Program (RTP)",
        "note":       "",
    },
    {
        "file":       "AU_04_CharlesDarwin_StevenBird.txt",
        "country":    "Australia",
        "name":       "Prof. Steven Bird",
        "email":      "steven.bird@cdu.edu.au",
        "title":      "Prof.",
        "last":       "Bird",
        "university": "Charles Darwin University",
        "dept":       "Faculty of Science and Technology",
        "lab":        "Top End Language Lab",
        "focus":      "community-centred language technology, oral vernacular languages, and AI for underrepresented communities",
        "paper":      '"Must NLP be Extractive?" (ACL 2024 Outstanding Paper Award) and "Centering the Speech Community" (EACL 2024)',
        "why":        'Your ACL 2024 Outstanding Paper argues for NLP that serves source communities rather than extracting from them. My project is a direct measurement of extraction failure: when AI embeds Indian words for a Western audience, it extracts data and loses culture. Your framework gives my findings their ethical stakes.',
        "scholarship":"Australia Awards Scholarship / CDU International Scholarship",
        "note":       "ACL 2024 Outstanding Paper winner -- deeply values community-centred and non-extractive AI. Unique angle: frame your email around his 'relational NLP' paradigm.",
    },
]

TEMPLATE = """To: {email}
Subject: Independent Research from Rural India on AI Cultural Bias in Indian Language Embeddings -- Seeking Expert Feedback & Scholarship Guidance

---

Dear {title} {last},

My name is {NAME}, and I am a Grade {GRADE} student writing to you from {CITY},
a small town in rural Karnataka, India.

I am reaching out because of your research on {focus} -- specifically {paper}.
I believe the work I have completed independently connects directly to your
lab's interests, and I am hoping for 10 minutes of expert feedback.

=== THE RESEARCH ===

I built an open-source pipeline that quantifies semantic drift in AI embedding
models when processing culturally unique Indian language words. For each word,
I compute cosine distances across a three-way similarity triangle:

    original word  ->  English translation  ->  back-translation

This gives a "Distortion Score" measuring how much cultural meaning is lost
or inverted by an English-centric embedding model.

FINDINGS across 41 words in 9 Indian languages (Hindi, Tamil, Telugu,
Bengali, Marathi, Kannada, Malayalam, Punjabi, Urdu):

  English-centric model (all-MiniLM-L6-v2):
    Average distortion = {AVG_EN}  [all 41 words: CRITICAL severity]

  Multilingual model (paraphrase-multilingual-MiniLM-L12-v2):
    Average distortion = {AVG_ML}  [{REDUCT}% improvement]

  Most severe blind spot: {TOP_WORD}
    Distortion = {TOP_SCR} -- exceeds the theoretical maximum of 1.0
    The model does not just lose the meaning. It inverts it.

  Control words (computer, water): avg distortion = {CONTROL}
  Ratio (Indian cultural vocabulary vs control) = {RATIO}x

WHY I AM WRITING TO YOU SPECIFICALLY:
{why}

Live demo:   {DEMO}
Source code: {GITHUB}
Manuscript:  Under review at the Journal of Emerging Investigators (JEI)

=== MY BACKGROUND ===

{BACKGROUND}

=== A REQUEST REGARDING FUNDING ===

{SCHOLARSHIP_ASK}

I am specifically interested in opportunities at {university}.
[{scholarship}]
If you have a moment to point me toward the right contact or funding page
at your institution, I would be profoundly grateful.

===

Even a single sentence of feedback from someone with your expertise would
mean more than months of self-study. Thank you sincerely for your time.

With great respect,
{NAME}
Grade {GRADE} | {SCHOOL}
{CITY}, {STATE}
GitHub:    {GITHUB}
Live Demo: {DEMO}

---
[BEFORE SENDING -- DELETE THIS SECTION]
{note}
* Verify email at the professor's lab page before sending
* Add one sentence with their EXACT paper title
* Send Tuesday or Wednesday, 9-11am local time
* Follow up once after 14 days if no reply
* Scholarship to apply to: {scholarship}
"""

for p in professors:
    body = TEMPLATE.format(
        email=p["email"], title=p["title"], last=p["last"],
        NAME=NAME, GRADE=GRADE, CITY=CITY, STATE=STATE,
        SCHOOL=SCHOOL, GITHUB=GITHUB, DEMO=DEMO,
        focus=p["focus"], paper=p["paper"], why=p["why"],
        AVG_EN=AVG_EN, AVG_ML=AVG_ML, REDUCT=REDUCT,
        TOP_WORD=TOP_WORD, TOP_SCR=TOP_SCR,
        CONTROL=CONTROL, RATIO=RATIO,
        BACKGROUND=BACKGROUND,
        SCHOLARSHIP_ASK=SCHOLARSHIP_ASK,
        university=p["university"],
        scholarship=p["scholarship"],
        note=p["note"] if p["note"] else "",
    )
    (OUT / p["file"]).write_text(body, encoding="utf-8")
    flag = "[UK]" if p["country"] == "UK" else "[AU]"
    print(f"  {flag}  {p['file']}")

print(f"\nDONE -- 10 email files saved to: {OUT}")
print("\nSEND ORDER (highest response probability first):")
print("  1. Dr.  Diptesh Kanojia      -- Surrey     (Indic NLP specialist, SEND FIRST)")
print("  2. Dr.  Usman Naseem         -- Macquarie  (South Asian bias in LLMs)")
print("  3. Prof. Jose Camacho-Collados -- Cardiff  (word/sense embeddings expert)")
print("  4. Dr.  Lea Frermann         -- Melbourne  (embedding fairness, student-friendly)")
print("  5. Prof. Anna Korhonen       -- Cambridge  (cross-lingual disparities)")
print("  6. Prof. Steven Bird         -- CDU        (community NLP, unique angle)")
print("  7. Prof. Alexandra Birch     -- Edinburgh  (low-resource MT)")
print("  8. Prof. Lucia Specia        -- Imperial   (translation quality)")
print("  9. Prof. Reza Haffari        -- Monash     (multilingual alignment)")
print(" 10. Prof. Nikos Aletras       -- Sheffield  (multilingual fairness)")
