import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from pathlib import Path

OUT = Path("roadmap_outputs/application_emails_ready_to_send")
OUT.mkdir(parents=True, exist_ok=True)

professors = [
    {
        "file":       "01_Surrey_DipteshKanojia.txt",
        "email":      "d.kanojia@surrey.ac.uk",
        "title":      "Dr.",
        "last":       "Kanojia",
        "focus":      "Indic language NLP and low-resource language processing",
        "paper":      "A Survey on NLP for Dialects"
    },
    {
        "file":       "02_Macquarie_UsmanNaseem.txt",
        "email":      "usman.naseem@mq.edu.au",
        "title":      "Dr.",
        "last":       "Naseem",
        "focus":      "cultural bias in multilingual LLMs and South Asian language NLP",
        "paper":      "Probing Politico-Economic Bias in Multilingual Large Language Models"
    },
    {
        "file":       "03_Cardiff_JoseCamachoCollados.txt",
        "email":      "CamachoColladosJ@cardiff.ac.uk",
        "title":      "Prof.",
        "last":       "Camacho-Collados",
        "focus":      "word and sense embeddings and multilingual semantic representations",
        "paper":      "From Word to Sense Embeddings: A Survey on Vector Representations of Meaning"
    },
    {
        "file":       "04_Melbourne_LeaFrermann.txt",
        "email":      "lea.frermann@unimelb.edu.au",
        "title":      "Dr.",
        "last":       "Frermann",
        "focus":      "representational fairness in embeddings and bias in NLP",
        "paper":      "Does Representational Fairness Imply Empirical Fairness?"
    },
    {
        "file":       "05_Cambridge_AnnaKorhonen.txt",
        "email":      "alk23@cam.ac.uk",
        "title":      "Prof.",
        "last":       "Korhonen",
        "focus":      "multilingual fairness in large language models",
        "paper":      "Quantifying Language Disparities in Multilingual Large Language Models"
    },
    {
        "file":       "06_CDU_StevenBird.txt",
        "email":      "steven.bird@cdu.edu.au",
        "title":      "Prof.",
        "last":       "Bird",
        "focus":      "community-centred language technology and AI for underrepresented communities",
        "paper":      "Must NLP be Extractive?"
    },
    {
        "file":       "07_Edinburgh_AlexandraBirch.txt",
        "email":      "a.birch@ed.ac.uk",
        "title":      "Prof.",
        "last":       "Birch",
        "focus":      "low-resource multilingual NLP and machine translation",
        "paper":      "A Survey of Low-Resource Machine Translation"
    },
    {
        "file":       "08_Imperial_LuciaSpecia.txt",
        "email":      "l.specia@imperial.ac.uk",
        "title":      "Prof.",
        "last":       "Specia",
        "focus":      "multilingual machine translation quality estimation",
        "paper":      "DirectQE: End-to-end Quality Estimation without Supervision"
    },
    {
        "file":       "09_Monash_RezaHaffari.txt",
        "email":      "reza.haffari@monash.edu",
        "title":      "Prof.",
        "last":       "Haffari",
        "focus":      "multilingual alignment and continual learning for LLMs",
        "paper":      "Continual Learning for Large Language Models: A Survey"
    },
    {
        "file":       "10_Sheffield_NikosAletras.txt",
        "email":      "n.aletras@sheffield.ac.uk",
        "title":      "Prof.",
        "last":       "Aletras",
        "focus":      "multilingual fairness benchmarks and cross-lingual evaluation",
        "paper":      "FairLex: A Multilingual Benchmark for Evaluating Fairness in Legal Text Processing"
    }
]

TEMPLATE = """To: {email}
Subject: Application for Undergraduate Research / Data Analyst Role — Self-Taught AI Programmer from Rural India

Dear {title} {last},

My name is Somesh Hadimani, and I am a Grade 12 student from Yargatti, a small village of 5,000 people in rural Karnataka, India. I study at a government-funded public college. I am writing to express my strong interest in joining your lab as an undergraduate researcher, data analyst, or programmer, as I look toward my undergraduate and further education in Computer Science and Artificial Intelligence commencing in 2027. 

I have been following your research on {focus}, and I am deeply inspired by your work on "{paper}".

Because I do not have access to a university lab, a research mentor, or institutional computing resources, I have spent the last year entirely self-teaching Computer Science and AI through research papers and open-source documentation. Recently, I successfully built and deployed a complete, end-to-end NLP research project on my personal laptop:

Project: Quantifying Cultural Blind Spots in Multilingual AI Embeddings
I built an open-source pipeline that measures semantic drift in AI embedding models when processing culturally unique Indian language words. Using a three-way cosine similarity triangle (original word -> English translation -> back-translation), I mathematically proved that models like all-MiniLM-L6-v2 experience an average distortion of 0.8379 for Indian cultural vocabulary—effectively inverting their cultural meaning.

* Live Interactive Dashboard: https://cultural-blind09-spots.streamlit.app
* Open-Source GitHub Repository: https://github.com/hawkinggradia-commits/cultural-blind-spots
* Status: The manuscript is currently under review at the Journal of Emerging Investigators (JEI).

I share my background not to seek sympathy, but to demonstrate my work ethic. My research proves that the only thing separating me from students at well-resourced institutions is access to opportunities—not ability, drive, or technical capability.

My Request Regarding Scholarships
I am writing to formally ask if there is any pathway for me to contribute to your research group as a remote research assistant or intern. Furthermore, because I come from a low-income background, I cannot afford an international university education without financial support. I would be profoundly grateful if you could advise me on whether your university offers full scholarships, bursaries, or funded positions for international undergraduate students in my circumstances, and if you might support my application for them.

Thank you sincerely for your time and consideration. I have attached a link to my GitHub and Live Demo for your review, and I would be honored to have a brief interview with you.

With great respect,

Somesh Hadimani
Grade 12 | Government PU College Bailhongal
Yargatti, Karnataka, India
GitHub: https://github.com/hawkinggradia-commits/cultural-blind-spots
Live Demo: https://cultural-blind09-spots.streamlit.app"""

for p in professors:
    body = TEMPLATE.format(
        email=p["email"],
        title=p["title"],
        last=p["last"],
        focus=p["focus"],
        paper=p["paper"]
    )
    # Fix the block format issue by ensuring Windows line breaks
    body = body.replace('\\n', '\\r\\n')
    
    with open(OUT / p["file"], 'w', encoding='utf-8', newline='') as f:
        f.write(body)
    
    print(f"Generated: {p['file']}")

print(f"\\n[DONE] 10 fully completed application emails saved to: {OUT}")
