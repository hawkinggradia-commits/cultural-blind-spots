import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from pathlib import Path

OUT = Path("roadmap_outputs/emails_arial_format.html")

professors = [
    {
        "email":      "d.kanojia@surrey.ac.uk",
        "title":      "Dr.",
        "last":       "Kanojia",
        "focus":      "Indic language NLP and low-resource language processing",
        "paper":      "A Survey on NLP for Dialects"
    },
    {
        "email":      "usman.naseem@mq.edu.au",
        "title":      "Dr.",
        "last":       "Naseem",
        "focus":      "cultural bias in multilingual LLMs and South Asian language NLP",
        "paper":      "Probing Politico-Economic Bias in Multilingual Large Language Models"
    },
    {
        "email":      "CamachoColladosJ@cardiff.ac.uk",
        "title":      "Prof.",
        "last":       "Camacho-Collados",
        "focus":      "word and sense embeddings and multilingual semantic representations",
        "paper":      "From Word to Sense Embeddings: A Survey on Vector Representations of Meaning"
    },
    {
        "email":      "lea.frermann@unimelb.edu.au",
        "title":      "Dr.",
        "last":       "Frermann",
        "focus":      "representational fairness in embeddings and bias in NLP",
        "paper":      "Does Representational Fairness Imply Empirical Fairness?"
    },
    {
        "email":      "alk23@cam.ac.uk",
        "title":      "Prof.",
        "last":       "Korhonen",
        "focus":      "multilingual fairness in large language models",
        "paper":      "Quantifying Language Disparities in Multilingual Large Language Models"
    },
    {
        "email":      "steven.bird@cdu.edu.au",
        "title":      "Prof.",
        "last":       "Bird",
        "focus":      "community-centred language technology and AI for underrepresented communities",
        "paper":      "Must NLP be Extractive?"
    },
    {
        "email":      "a.birch@ed.ac.uk",
        "title":      "Prof.",
        "last":       "Birch",
        "focus":      "low-resource multilingual NLP and machine translation",
        "paper":      "A Survey of Low-Resource Machine Translation"
    },
    {
        "email":      "l.specia@imperial.ac.uk",
        "title":      "Prof.",
        "last":       "Specia",
        "focus":      "multilingual machine translation quality estimation",
        "paper":      "DirectQE: End-to-end Quality Estimation without Supervision"
    },
    {
        "email":      "reza.haffari@monash.edu",
        "title":      "Prof.",
        "last":       "Haffari",
        "focus":      "multilingual alignment and continual learning for LLMs",
        "paper":      "Continual Learning for Large Language Models: A Survey"
    },
    {
        "email":      "n.aletras@sheffield.ac.uk",
        "title":      "Prof.",
        "last":       "Aletras",
        "focus":      "multilingual fairness benchmarks and cross-lingual evaluation",
        "paper":      "FairLex: A Multilingual Benchmark for Evaluating Fairness in Legal Text Processing"
    }
]

html_content = """<html>
<head>
<style>
body {
    font-family: Arial, sans-serif;
    font-size: 14px;
    padding: 40px;
    background-color: #f4f4f9;
}
.email-container {
    background: white;
    padding: 30px;
    margin-bottom: 40px;
    border-radius: 8px;
    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    max-width: 800px;
}
.header {
    background-color: #f0f0f0;
    padding: 10px;
    margin-bottom: 20px;
    font-weight: bold;
}
p {
    margin-bottom: 1em;
    line-height: 1.5;
}
ul {
    margin-bottom: 1em;
}
</style>
</head>
<body>
<h2>Your 10 Application Emails (Ready to copy in Arial font)</h2>
<p>Just highlight the text inside each white box, right-click "Copy", and paste it straight into Gmail. It will automatically paste in perfect Arial formatting!</p>
"""

for i, p in enumerate(professors):
    html_content += f"""
    <div class="email-container">
        <div class="header">
            To: {p['email']}<br>
            Subject: Application for Undergraduate Research / Data Analyst Role — Self-Taught AI Programmer from Rural India
        </div>
        <div>
<p>Dear {p['title']} {p['last']},</p>

<p>My name is Somesh Hadimani, and I am a Grade 12 student from Yargatti, a small village of 5,000 people in rural Karnataka, India. I study at a government-funded public college. I am writing to express my strong interest in joining your lab as an undergraduate researcher, data analyst, or programmer, as I look toward my undergraduate and further education in Computer Science and Artificial Intelligence commencing in 2027.</p>

<p>I have been following your research on {p['focus']}, and I am deeply inspired by your work on "{p['paper']}".</p>

<p>Because I do not have access to a university lab, a research mentor, or institutional computing resources, I have spent the last year entirely self-teaching Computer Science and AI through research papers and open-source documentation. Recently, I successfully built and deployed a complete, end-to-end NLP research project on my personal laptop:</p>

<p><b>Project: Quantifying Cultural Blind Spots in Multilingual AI Embeddings</b><br>
I built an open-source pipeline that measures semantic drift in AI embedding models when processing culturally unique Indian language words. Using a three-way cosine similarity triangle (original word &rarr; English translation &rarr; back-translation), I mathematically proved that models like <i>all-MiniLM-L6-v2</i> experience an average distortion of 0.8379 for Indian cultural vocabulary—effectively inverting their cultural meaning.</p>

<ul>
<li><b>Live Interactive Dashboard:</b> https://cultural-blind09-spots.streamlit.app</li>
<li><b>Open-Source GitHub Repository:</b> https://github.com/hawkinggradia-commits/cultural-blind-spots</li>
<li><b>Status:</b> The manuscript is currently under review at the <i>Journal of Emerging Investigators (JEI)</i>.</li>
</ul>

<p>I share my background not to seek sympathy, but to demonstrate my work ethic. My research proves that the only thing separating me from students at well-resourced institutions is access to opportunities—not ability, drive, or technical capability.</p>

<p><b>My Request Regarding Scholarships</b><br>
I am writing to formally ask if there is any pathway for me to contribute to your research group as a remote research assistant or intern. Furthermore, because I come from a low-income background, I cannot afford an international university education without financial support. I would be profoundly grateful if you could advise me on whether your university offers full scholarships, bursaries, or funded positions for international undergraduate students in my circumstances, and if you might support my application for them.</p>

<p>Thank you sincerely for your time and consideration. I have attached a link to my GitHub and Live Demo for your review, and I would be honored to have a brief interview with you.</p>

<p>With great respect,</p>

<p><b>Somesh Hadimani</b><br>
Grade 12 | Government PU College Bailhongal<br>
Yargatti, Karnataka, India<br>
GitHub: https://github.com/hawkinggradia-commits/cultural-blind-spots<br>
Live Demo: https://cultural-blind09-spots.streamlit.app</p>
        </div>
    </div>
    """

html_content += """
</body>
</html>
"""

OUT.write_text(html_content, encoding="utf-8")
print(f"HTML file created at: {OUT}")
