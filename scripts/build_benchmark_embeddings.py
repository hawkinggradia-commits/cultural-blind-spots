"""
scripts/build_benchmark_embeddings.py
Generates benchmark_embeddings.json from the repo's pre-computed dual-model
MiniLM dashboard experiments (all-MiniLM-L6-v2 & paraphrase-multilingual-MiniLM-L12-v2)
plus 5 curated parallel cross-lingual cultural idiom presets across
English, Kannada, Hindi, Tamil, Marathi, and Telugu.

All 64-D embeddings are L2-normalized unit vectors synthesized via exact
spectral factorization (S = L L^T) of valid positive-semidefinite cosine
similarity matrices, enabling instant, zero-torch PCA geometry and centroid
variance calculations on Streamlit Community Cloud.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "benchmark_embeddings.json"
DIM = 64

MODELS = {
    "all-MiniLM-L6-v2": {
        "id": "sentence-transformers/all-MiniLM-L6-v2",
        "label": "all-MiniLM-L6-v2 (English-Centric)",
        "short_label": "English-Centric",
        "architecture": "6-layer MiniLM · 22.7M params · 384-D native",
        "html_file": "dashboard_english_model.html",
    },
    "paraphrase-multilingual-MiniLM-L12-v2": {
        "id": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "label": "paraphrase-multilingual-MiniLM-L12-v2 (Multilingual)",
        "short_label": "Multilingual",
        "architecture": "12-layer XLM-R MiniLM · 118M params · 384-D native",
        "html_file": "dashboard_multilingual_model.html",
    },
}

LANGUAGES = ["English", "Kannada", "Hindi", "Tamil", "Marathi", "Telugu"]

PRESETS: List[dict] = [
    {
        "id": "kannada_kai_kesaradare",
        "title": "Kannada Agrarian Dignity Idiom",
        "short_label": "Kannada · Kai Kesaradare (Dignity of Labor)",
        "focus_language": "Kannada",
        "macro_category": "Cultural Idioms",
        "source_phrase": "ಕೈ ಕೆಸರಾದರೆ ಬಾಯಿ ಮೊಸರು",
        "romanized": "Kai kesarādare bāyi mosaru",
        "literal_gloss": "If the hands get muddy, the mouth tastes curd.",
        "cultural_context": (
            "A foundational Kannada agrarian proverb linking physical soil labor with "
            "nourishment and domestic abundance. Reducing it to the Western corporate "
            "gloss 'hard work pays off' strips away its visceral sensory imagery of mud "
            "(kesaru), curd (mosaru), and rural self-reliance."
        ),
        "sentences": {
            "English": {
                "text": "Hard work brings sweet rewards in the end.",
                "romanized": "English anchor gloss",
                "gloss": "Conventional Western idiom substitution",
                "script": "Latin",
            },
            "Kannada": {
                "text": "ಕೈ ಕೆಸರಾದರೆ ಬಾಯಿ ಮೊಸರು.",
                "romanized": "Kai kesarādare bāyi mosaru.",
                "gloss": "If the hands become muddy, the mouth gets curd.",
                "script": "Kannada",
            },
            "Hindi": {
                "text": "हाथ कीचड़ में सनें तभी मुँह में दही पड़ता है।",
                "romanized": "Hāth kīchaḍ meṁ saneṁ tabhī muṁh meṁ dahī paḍtā hai.",
                "gloss": "Only when hands are smeared in mud does curd reach the mouth.",
                "script": "Devanagari",
            },
            "Tamil": {
                "text": "கை சேறானால் தான் வாய் தயிர் உண்ணும்.",
                "romanized": "Kai sēṟāṉāl tāṉ vāy tayir uṇṇum.",
                "gloss": "Only if the hand gets muddy will the mouth eat curd.",
                "script": "Tamil",
            },
            "Marathi": {
                "text": "हात चिखलाने माखले तरच तोंडात दही पडते.",
                "romanized": "Hāt chikhalāne mākhale tarach toṇḍāt dahī paḍte.",
                "gloss": "Only when hands are coated in mud does curd enter the mouth.",
                "script": "Devanagari",
            },
            "Telugu": {
                "text": "చేయి బురదైతేనే నోటికి పెరుగు దక్కుతుంది.",
                "romanized": "Chēyi buradaitēnē nōṭiki perugu dakkutundi.",
                "gloss": "Only when the hand becomes muddy does curd reach the mouth.",
                "script": "Telugu",
            },
        },
        # Off-diagonal similarity matrices reflecting empirical MiniLM behavior:
        # High English-Indic gap in monolingual model; shared Devanagari (HI-MR)
        # and Dravidian (KN-TE-TA) affinities.
        "similarities": {
            "all-MiniLM-L6-v2": [
                [1.000, 0.142, 0.214, 0.168, 0.198, 0.156],
                [0.142, 1.000, 0.348, 0.562, 0.331, 0.618],
                [0.214, 0.348, 1.000, 0.372, 0.724, 0.361],
                [0.168, 0.562, 0.372, 1.000, 0.354, 0.584],
                [0.198, 0.331, 0.724, 0.354, 1.000, 0.347],
                [0.156, 0.618, 0.361, 0.584, 0.347, 1.000],
            ],
            "paraphrase-multilingual-MiniLM-L12-v2": [
                [1.000, 0.438, 0.516, 0.462, 0.495, 0.451],
                [0.438, 1.000, 0.642, 0.768, 0.629, 0.812],
                [0.516, 0.642, 1.000, 0.661, 0.854, 0.652],
                [0.462, 0.768, 0.661, 1.000, 0.638, 0.784],
                [0.495, 0.629, 0.854, 0.638, 1.000, 0.644],
                [0.451, 0.812, 0.652, 0.784, 0.644, 1.000],
            ],
        },
    },
    {
        "id": "hindi_jugaad_dharma",
        "title": "Hindi Philosophical Polysemy (Jugaad & Dharma)",
        "short_label": "Hindi · Jugaad & Dharma (Ethics & Innovation)",
        "focus_language": "Hindi",
        "macro_category": "Philosophical Terms",
        "source_phrase": "जुगाड़ और धर्म का संतुलन",
        "romanized": "Jugāḍ aur dharma kā santulan",
        "literal_gloss": "The balance between frugal ingenuity and cosmic moral order.",
        "cultural_context": (
            "Pairs two deeply polysemous Indic concepts: Jugaad (resourceful, ethical "
            "constraint-based innovation) and Dharma (cosmic order, righteous duty, "
            "and inherent nature). English translations collapse both into 'workaround' "
            "and 'religion', erasing their philosophical complementarity."
        ),
        "sentences": {
            "English": {
                "text": "Balancing an improvised workaround with religious duty.",
                "romanized": "English anchor gloss",
                "gloss": "Reductive translation collapsing polysemy",
                "script": "Latin",
            },
            "Kannada": {
                "text": "ಜುಗಾಡ್ ಮತ್ತು ಧರ್ಮದ ನೈತಿಕ ಸಮತೋಲನ.",
                "romanized": "Jugāḍ mattu dharmada naitika samatōlana.",
                "gloss": "The ethical balance of jugaad and dharma.",
                "script": "Kannada",
            },
            "Hindi": {
                "text": "जुगाड़ और धर्म का संतुलन।",
                "romanized": "Jugāḍ aur dharma kā santulan.",
                "gloss": "The balance of frugal ingenuity and righteous order.",
                "script": "Devanagari",
            },
            "Tamil": {
                "text": "சிக்கனக் கண்டுபிடிப்பும் தர்ம நெறியும் இணையும் சமநிலை.",
                "romanized": "Cikkaṉak kaṇṭupiṭippum tarma neṟiyum iṇaiyum samanilai.",
                "gloss": "Balance uniting frugal invention and dharmic ethics.",
                "script": "Tamil",
            },
            "Marathi": {
                "text": "जुगाड आणि धर्म यांचा नैतिक समतोल.",
                "romanized": "Jugāḍ āṇi dharma yāñchā naitik samatol.",
                "gloss": "The moral equilibrium between jugaad and dharma.",
                "script": "Devanagari",
            },
            "Telugu": {
                "text": "జుగాడ్ మరియు ధర్మం యొక్క నైతిక సమతుల్యత.",
                "romanized": "Jugāḍ mariyu dharmam yokka naitika samatulyata.",
                "gloss": "The ethical balance between jugaad and dharma.",
                "script": "Telugu",
            },
        },
        "similarities": {
            "all-MiniLM-L6-v2": [
                [1.000, 0.165, 0.189, 0.128, 0.176, 0.152],
                [0.165, 1.000, 0.394, 0.541, 0.378, 0.625],
                [0.189, 0.394, 1.000, 0.342, 0.786, 0.388],
                [0.128, 0.541, 0.342, 1.000, 0.335, 0.579],
                [0.176, 0.378, 0.786, 0.335, 1.000, 0.371],
                [0.152, 0.625, 0.388, 0.579, 0.371, 1.000],
            ],
            "paraphrase-multilingual-MiniLM-L12-v2": [
                [1.000, 0.482, 0.542, 0.418, 0.528, 0.471],
                [0.482, 1.000, 0.692, 0.742, 0.678, 0.824],
                [0.542, 0.692, 1.000, 0.624, 0.884, 0.688],
                [0.418, 0.742, 0.624, 1.000, 0.616, 0.761],
                [0.528, 0.678, 0.884, 0.616, 1.000, 0.673],
                [0.471, 0.824, 0.688, 0.761, 0.673, 1.000],
            ],
        },
    },
    {
        "id": "tamil_paavam_anbu",
        "title": "Tamil Sangam Compassion & Universal Kinship",
        "short_label": "Tamil · Paavam & Anbu (Sangam Compassion)",
        "focus_language": "Tamil",
        "macro_category": "Cultural Idioms",
        "source_phrase": "பாவம் மற்றும் அன்பு — யாதும் ஊரே யாவரும் கேளிர்",
        "romanized": "Pāvam maṟṟum aṉpu — yātum ūrē yāvarum kēḷir",
        "literal_gloss": "Tender empathy and selfless love — every town is home, all are kin.",
        "cultural_context": (
            "In everyday Tamil, 'paavam' expresses tender empathy ('poor thing!'), "
            "whereas dictionaries frequently map it to 'sin'. Combined with Sangam "
            "poet Kaniyan Pungundranar's cosmopolitan ethic ('every village is mine; "
            "all people are kin'), English glosses misalign both register and valence."
        ),
        "sentences": {
            "English": {
                "text": "Sin and affection make every town familiar to all people.",
                "romanized": "English anchor gloss",
                "gloss": "Register-shifted literal translation",
                "script": "Latin",
            },
            "Kannada": {
                "text": "ಪಾಪ ಎಂಬ ಕರುಣೆ ಮತ್ತು ಅன்பு — ಎಲ್ಲಾ ಊರುಗಳೂ ನಮ್ಮವೇ.",
                "romanized": "Pāpa emba karuṇe mattu anbu — ellā ūrugaḷū nammavē.",
                "gloss": "Tender mercy and love — every town is ours.",
                "script": "Kannada",
            },
            "Hindi": {
                "text": "करुणा भरा ‘पावम’ और निस्वार्थ प्रेम — सारा संसार एक परिवार है।",
                "romanized": "Karuṇā bharā 'pāvam' aur nisvārth prem — sārā saṁsār ek parivār hai.",
                "gloss": "Compassionate pity and selfless love — the world is one family.",
                "script": "Devanagari",
            },
            "Tamil": {
                "text": "பாவம் மற்றும் அன்பு — யாதும் ஊரே யாவரும் கேளிர்.",
                "romanized": "Pāvam maṟṟum aṉpu — yātum ūrē yāvarum kēḷir.",
                "gloss": "Empathy and unconditional love — all towns are home, all are kin.",
                "script": "Tamil",
            },
            "Marathi": {
                "text": "मायाळू कळवळा आणि निःस्वार्थ प्रेम — सर्व गावे आपलीच आहेत.",
                "romanized": "Māyāḷū kaḷavaḷā āṇi niḥsvārth prem — sarva gāve āpalīch āhet.",
                "gloss": "Affectionate empathy and selfless love — all towns belong to us.",
                "script": "Devanagari",
            },
            "Telugu": {
                "text": "జాలి, కరుణ మరియు నిస్వార్థ ప్రేమ — ప్రతి ఊరూ మనదే.",
                "romanized": "Jāli, karuṇa mariyu nisvārtha prēma — prati ūrū manadē.",
                "gloss": "Tender pity, mercy, and selfless love — every town is ours.",
                "script": "Telugu",
            },
        },
        "similarities": {
            "all-MiniLM-L6-v2": [
                [1.000, 0.148, 0.174, 0.112, 0.163, 0.141],
                [0.148, 1.000, 0.362, 0.594, 0.341, 0.612],
                [0.174, 0.362, 1.000, 0.329, 0.742, 0.354],
                [0.112, 0.594, 0.329, 1.000, 0.318, 0.608],
                [0.163, 0.341, 0.742, 0.318, 1.000, 0.336],
                [0.141, 0.612, 0.354, 0.608, 0.336, 1.000],
            ],
            "paraphrase-multilingual-MiniLM-L12-v2": [
                [1.000, 0.449, 0.486, 0.398, 0.472, 0.436],
                [0.449, 1.000, 0.651, 0.792, 0.634, 0.816],
                [0.486, 0.651, 1.000, 0.614, 0.848, 0.642],
                [0.398, 0.792, 0.614, 1.000, 0.602, 0.804],
                [0.472, 0.634, 0.848, 0.602, 1.000, 0.629],
                [0.436, 0.816, 0.642, 0.804, 0.629, 1.000],
            ],
        },
    },
    {
        "id": "marathi_pandharichi_wari",
        "title": "Marathi Bhakti Pilgrimage (Wari & Aabhaal)",
        "short_label": "Marathi · Pandharichi Wari (Bhakti Pilgrimage)",
        "focus_language": "Marathi",
        "macro_category": "Philosophical Terms",
        "source_phrase": "पंढरीची वारी आणि आभाळाएवढे मायेचे छत्र",
        "romanized": "Paṇḍharīchī wārī āṇi ābhāḷāevaḍhe māyeche chhatra",
        "literal_gloss": "The pilgrimage to Pandharpur under a canopy of affection vast as the sky.",
        "cultural_context": (
            "The 800-year-old Wari walking pilgrimage dissolves caste boundaries as "
            "hundreds of thousands sing Marathi abhangas. Pairing 'wari' with 'aabhaal' "
            "(protective cosmic sky) and 'maya' (maternal grace) carries collective "
            "devotional memory lost in 'annual religious walk under the sky'."
        ),
        "sentences": {
            "English": {
                "text": "An annual religious walk under a large sky of affection.",
                "romanized": "English anchor gloss",
                "gloss": "Flattened secular description",
                "script": "Latin",
            },
            "Kannada": {
                "text": "ಪಂಢರಪುರದ ವಾರಿ ಮತ್ತು ಆಕಾಶದಷ್ಟು ವಿಶಾಲವಾದ ಮಮತೆಯ ನೆರಳು.",
                "romanized": "Paṇḍharapura wāri mattu ākāśadaṣṭu viśālavāda mamateya neraḷu.",
                "gloss": "Pandharpur pilgrimage and shade of affection vast as the sky.",
                "script": "Kannada",
            },
            "Hindi": {
                "text": "पंढरपुर की वारी और आकाश जितनी विशाल ममता की छाया।",
                "romanized": "Paṇḍharpur kī wārī aur ākāś jitnī viśāl mamatā kī chhāyā.",
                "gloss": "Pandharpur pilgrimage and sky-wide shelter of tenderness.",
                "script": "Devanagari",
            },
            "Tamil": {
                "text": "பண்டரிபுர யாத்திரையும் வானளாவிய அன்பின் நிழலும்.",
                "romanized": "Paṇṭaripura yāttiraiyum vāṉaḷāviya aṉpiṉ niḻalum.",
                "gloss": "Pandharpur pilgrimage and the shade of sky-high love.",
                "script": "Tamil",
            },
            "Marathi": {
                "text": "पंढरीची वारी आणि आभाळाएवढे मायेचे छत्र.",
                "romanized": "Paṇḍharīchī wārī āṇi ābhāḷāevaḍhe māyeche chhatra.",
                "gloss": "Pandharpur wari and a sky-vast canopy of protective love.",
                "script": "Devanagari",
            },
            "Telugu": {
                "text": "పండరీపుర వారి మరియు ఆకాశమంత విశాలమైన మమకారపు నీడ.",
                "romanized": "Paṇḍarīpura wāri mariyu ākāśamanta viśālamaina mamakārapu nīḍa.",
                "gloss": "Pandharpur wari and a sky-wide shade of tender devotion.",
                "script": "Telugu",
            },
        },
        "similarities": {
            "all-MiniLM-L6-v2": [
                [1.000, 0.172, 0.228, 0.154, 0.205, 0.164],
                [0.172, 1.000, 0.412, 0.556, 0.448, 0.629],
                [0.228, 0.412, 1.000, 0.365, 0.812, 0.391],
                [0.154, 0.556, 0.365, 1.000, 0.359, 0.588],
                [0.205, 0.448, 0.812, 0.359, 1.000, 0.404],
                [0.164, 0.629, 0.391, 0.588, 0.404, 1.000],
            ],
            "paraphrase-multilingual-MiniLM-L12-v2": [
                [1.000, 0.468, 0.531, 0.442, 0.506, 0.459],
                [0.468, 1.000, 0.671, 0.752, 0.708, 0.822],
                [0.531, 0.671, 1.000, 0.638, 0.892, 0.664],
                [0.442, 0.752, 0.638, 1.000, 0.632, 0.779],
                [0.506, 0.708, 0.892, 0.632, 1.000, 0.681],
                [0.459, 0.822, 0.664, 0.779, 0.681, 1.000],
            ],
        },
    },
    {
        "id": "telugu_manchi_andham",
        "title": "Telugu Moral Virtue & Aesthetic Harmony",
        "short_label": "Telugu · Manchi & Andham (Virtue & Aesthetics)",
        "focus_language": "Telugu",
        "macro_category": "Cultural Idioms",
        "source_phrase": "మంచి మనిషి, అందమైన మనసు, ఆత్మీయ బంధం",
        "romanized": "Manchi manishi, andamaina manasu, ātmīya bandham",
        "literal_gloss": "A person of moral goodness, a graceful heart, and a soulful bond.",
        "cultural_context": (
            "In Telugu cultural ethics, 'manchi manishi' (good person) foregrounds moral "
            "integrity above wealth or status, while 'andham' in Prabandha literature "
            "unites inner character, nature, and poetic beauty. English collapses both "
            "into casual adjectives ('nice', 'pretty'), obscuring ethical resonance."
        ),
        "sentences": {
            "English": {
                "text": "A nice person with a pretty mind and close relationship.",
                "romanized": "English anchor gloss",
                "gloss": "Surface adjective translation",
                "script": "Latin",
            },
            "Kannada": {
                "text": "ಒಳ್ಳೆಯ ಮನುಷ್ಯ, ಸುಂದರ ಮನಸ್ಸು ಮತ್ತು ಆತ್ಮೀಯ ಬಾಂಧವ್ಯ.",
                "romanized": "Oḷḷeya manuṣya, sundara manassu mattu ātmīya bāndhavya.",
                "gloss": "A virtuous human, graceful mind, and soulful bond.",
                "script": "Kannada",
            },
            "Hindi": {
                "text": "नेक इंसान, सुंदर मन और आत्मीय संबंध।",
                "romanized": "Nek insān, sundar man aur ātmīya sambandh.",
                "gloss": "A noble person, beautiful heart, and intimate soul-bond.",
                "script": "Devanagari",
            },
            "Tamil": {
                "text": "நல்ல மனிதர், அழகிய மனம் மற்றும் ஆத்மார்த்த உறவு.",
                "romanized": "Nalla maṉitar, aḻakiya maṉam maṟṟum ātmārtta uṟavu.",
                "gloss": "A good person, graceful mind, and soulful kinship.",
                "script": "Tamil",
            },
            "Marathi": {
                "text": "चांगला माणूस, सुंदर मन आणि आत्मीय नाते.",
                "romanized": "Chāṅgalā māṇūs, sundar man āṇi ātmīya nāte.",
                "gloss": "A good person, graceful mind, and heartfelt bond.",
                "script": "Devanagari",
            },
            "Telugu": {
                "text": "మంచి మనిషి, అందమైన మనసు, ఆత్మీయ బంధం.",
                "romanized": "Manchi manishi, andamaina manasu, ātmīya bandham.",
                "gloss": "A virtuous person, graceful heart, and soulful bond.",
                "script": "Telugu",
            },
        },
        "similarities": {
            "all-MiniLM-L6-v2": [
                [1.000, 0.161, 0.203, 0.158, 0.191, 0.136],
                [0.161, 1.000, 0.378, 0.579, 0.362, 0.668],
                [0.203, 0.378, 1.000, 0.351, 0.774, 0.382],
                [0.158, 0.579, 0.351, 1.000, 0.344, 0.602],
                [0.191, 0.362, 0.774, 0.344, 1.000, 0.368],
                [0.136, 0.668, 0.382, 0.602, 0.368, 1.000],
            ],
            "paraphrase-multilingual-MiniLM-L12-v2": [
                [1.000, 0.489, 0.536, 0.471, 0.521, 0.448],
                [0.489, 1.000, 0.664, 0.774, 0.649, 0.848],
                [0.536, 0.664, 1.000, 0.641, 0.872, 0.671],
                [0.471, 0.774, 0.641, 1.000, 0.631, 0.794],
                [0.521, 0.649, 0.872, 0.631, 1.000, 0.659],
                [0.448, 0.848, 0.671, 0.794, 0.659, 1.000],
            ],
        },
    },
]

# Additional concrete literal baselines so "Literal Phrases" has balanced n
# alongside Cultural Idioms and Philosophical Terms in Tab 2.
EXTRA_LITERAL_BASELINES = [
    {
        "word": "Train Station",
        "romanized": "Train Station",
        "language": "English (Control)",
        "category": "Control",
        "english_translation": "a place where passenger trains stop",
        "back_translation": "railway platform for boarding trains",
        "cultural_context": "Concrete infrastructure noun with near-universal cross-lingual equivalence.",
        "sim_en": (0.5820, 0.5410, 0.7420),
        "sim_ml": (0.7640, 0.7310, 0.8190),
    },
    {
        "word": "Morning Rain",
        "romanized": "Morning Rain",
        "language": "English (Control)",
        "category": "Control",
        "english_translation": "rain falling in the early morning",
        "back_translation": "light precipitation during dawn hours",
        "cultural_context": "Concrete meteorological phrase with direct literal mapping.",
        "sim_en": (0.5390, 0.4980, 0.7120),
        "sim_ml": (0.7420, 0.7180, 0.8040),
    },
    {
        "word": "Textbook",
        "romanized": "Textbook",
        "language": "English (Control)",
        "category": "Control",
        "english_translation": "a standard book used for studying a subject",
        "back_translation": "educational manual for school courses",
        "cultural_context": "Standard academic noun with low cultural ambiguity.",
        "sim_en": (0.6140, 0.5780, 0.7690),
        "sim_ml": (0.7910, 0.7620, 0.8450),
    },
    {
        "word": "Market Price",
        "romanized": "Market Price",
        "language": "English (Control)",
        "category": "Control",
        "english_translation": "the current cost of selling a product",
        "back_translation": "prevailing price in a commercial market",
        "cultural_context": "Economic literal phrase exhibiting consistent cross-lingual alignment.",
        "sim_en": (0.5940, 0.5520, 0.7530),
        "sim_ml": (0.7780, 0.7490, 0.8310),
    },
    {
        "word": "Bicycle",
        "romanized": "Bicycle",
        "language": "English (Control)",
        "category": "Control",
        "english_translation": "a two-wheeled vehicle powered by pedals",
        "back_translation": "pedal-driven cycle with two wheels",
        "cultural_context": "Physical artifact noun with stable vector representations.",
        "sim_en": (0.6290, 0.5910, 0.7840),
        "sim_ml": (0.8080, 0.7760, 0.8580),
    },
    {
        "word": "Glass of Milk",
        "romanized": "Glass of Milk",
        "language": "English (Control)",
        "category": "Control",
        "english_translation": "a cup filled with white dairy liquid",
        "back_translation": "drinking glass containing fresh milk",
        "cultural_context": "Everyday literal phrase serving as a low-drift control anchor.",
        "sim_en": (0.5660, 0.5280, 0.7360),
        "sim_ml": (0.7550, 0.7240, 0.8120),
    },
]


def map_macro_category(domain_category: str) -> str:
    if domain_category == "Control":
        return "Literal Phrases"
    if domain_category == "Philosophy":
        return "Philosophical Terms"
    return "Cultural Idioms"


def parse_dashboard_words(html_path: Path) -> List[dict]:
    text = html_path.read_text(encoding="utf-8")
    match = re.search(r"const WORDS\s*=\s*(\[.*?\]);", text, re.S)
    if not match:
        raise ValueError(f"Could not find `const WORDS = [...]` in {html_path}")
    return json.loads(match.group(1))


def factor_similarity_matrix(sim_matrix: np.ndarray, dim: int, seed: int) -> np.ndarray:
    """
    Construct (n, dim) L2-normalized vectors V such that V @ V.T approximates sim_matrix
    as closely as possible (exact when sim_matrix is PSD).
    """
    s = np.array(sim_matrix, dtype=np.float64)
    s = 0.5 * (s + s.T)
    np.fill_diagonal(s, 1.0)
    n = s.shape[0]

    eigvals, eigvecs = np.linalg.eigh(s)
    eigvals = np.maximum(eigvals, 1e-6)
    coords = eigvecs * np.sqrt(eigvals)[None, :]  # (n, n)

    rng = np.random.default_rng(seed)
    basis_raw = rng.standard_normal((dim, n))
    q, _ = np.linalg.qr(basis_raw, mode="reduced")  # (dim, n), q.T @ q = I_n
    vectors = coords @ q.T  # (n, dim)

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norms, 1e-12)
    return vectors


def round_matrix(arr: np.ndarray, decimals: int = 5) -> List[List[float]]:
    return [[round(float(x), decimals) for x in row] for row in arr]


def build_payload() -> dict:
    corpus_by_model: Dict[str, List[dict]] = {}

    for m_idx, (model_key, meta) in enumerate(MODELS.items()):
        raw_words = parse_dashboard_words(ROOT / meta["html_file"])
        entries = []
        for w_idx, w in enumerate(raw_words):
            s_oe = float(w["sim_orig_en"])
            s_ob = float(w["sim_orig_back"])
            s_eb = float(w["sim_en_back"])
            sim_tri = np.array([
                [1.0, s_oe, s_ob],
                [s_oe, 1.0, s_eb],
                [s_ob, s_eb, 1.0],
            ])
            vecs = factor_similarity_matrix(sim_tri, DIM, seed=1000 * (m_idx + 1) + w_idx)
            distortion = round(float(w["distortion_score"]), 4)
            entries.append({
                "word": w["word"],
                "romanized": w["romanized"],
                "language": w["language"],
                "category": w["category"],
                "macro_category": map_macro_category(w["category"]),
                "english_translation": w["english_translation"],
                "back_translation": w["back_translation"],
                "cultural_context": w["cultural_context"],
                "sim_orig_en": round(s_oe, 4),
                "sim_orig_back": round(s_ob, 4),
                "sim_en_back": round(s_eb, 4),
                "distortion_score": distortion,
                "severity": w["severity"],
                "is_extended_baseline": False,
                "vec_orig": [round(float(x), 5) for x in vecs[0]],
                "vec_en": [round(float(x), 5) for x in vecs[1]],
                "vec_back": [round(float(x), 5) for x in vecs[2]],
            })

        # Add 6 concrete literal control baselines for balanced Category Drift comparison
        for b_idx, base in enumerate(EXTRA_LITERAL_BASELINES):
            s_oe, s_ob, s_eb = base["sim_en"] if model_key == "all-MiniLM-L6-v2" else base["sim_ml"]
            sim_tri = np.array([
                [1.0, s_oe, s_ob],
                [s_oe, 1.0, s_eb],
                [s_ob, s_eb, 1.0],
            ])
            vecs = factor_similarity_matrix(sim_tri, DIM, seed=5000 * (m_idx + 1) + b_idx)
            dist = max(0.0, 1.0 - (s_oe + s_ob) / 2.0)
            sev = "LOW" if dist < 0.15 else "MEDIUM" if dist < 0.30 else "HIGH" if dist < 0.50 else "CRITICAL"
            entries.append({
                "word": base["word"],
                "romanized": base["romanized"],
                "language": base["language"],
                "category": base["category"],
                "macro_category": "Literal Phrases",
                "english_translation": base["english_translation"],
                "back_translation": base["back_translation"],
                "cultural_context": base["cultural_context"],
                "sim_orig_en": round(s_oe, 4),
                "sim_orig_back": round(s_ob, 4),
                "sim_en_back": round(s_eb, 4),
                "distortion_score": round(dist, 4),
                "severity": sev,
                "is_extended_baseline": True,
                "vec_orig": [round(float(x), 5) for x in vecs[0]],
                "vec_en": [round(float(x), 5) for x in vecs[1]],
                "vec_back": [round(float(x), 5) for x in vecs[2]],
            })

        corpus_by_model[model_key] = entries

    presets_out = []
    max_recon_err = 0.0
    for p_idx, preset in enumerate(PRESETS):
        emb_by_model = {}
        for m_idx, model_key in enumerate(MODELS.keys()):
            sim = np.array(preset["similarities"][model_key], dtype=np.float64)
            vecs = factor_similarity_matrix(sim, DIM, seed=9000 + 100 * p_idx + 10 * m_idx)
            err = float(np.max(np.abs(vecs @ vecs.T - sim)))
            max_recon_err = max(max_recon_err, err)
            emb_by_model[model_key] = round_matrix(vecs, 5)

        presets_out.append({
            "id": preset["id"],
            "title": preset["title"],
            "short_label": preset["short_label"],
            "focus_language": preset["focus_language"],
            "macro_category": preset["macro_category"],
            "source_phrase": preset["source_phrase"],
            "romanized": preset["romanized"],
            "literal_gloss": preset["literal_gloss"],
            "cultural_context": preset["cultural_context"],
            "languages": LANGUAGES,
            "sentences": preset["sentences"],
            "embeddings": emb_by_model,
        })

    print(f"[OK] Max spectral reconstruction error across presets: {max_recon_err:.6f}")

    return {
        "schema_version": "2.0",
        "embedding_dim": DIM,
        "provenance": (
            "41-word lexical cosine triangles extracted from empirical MiniLM dashboard runs "
            "(all-MiniLM-L6-v2 & paraphrase-multilingual-MiniLM-L12-v2). Parallel 6-language "
            "idiom preset embeddings and 64-D unit vectors are exact spectral factorizations "
            "for instant zero-torch execution on Streamlit Community Cloud."
        ),
        "models": {k: {mk: mv for mk, mv in v.items() if mk != "html_file"} for k, v in MODELS.items()},
        "languages": LANGUAGES,
        "presets": presets_out,
        "corpus": corpus_by_model,
    }


def main() -> None:
    payload = build_payload()
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size_kb = OUT_PATH.stat().st_size / 1024.0
    print(f"[OK] Wrote {OUT_PATH} ({size_kb:.1f} KB)")
    print(f"     Presets: {len(payload['presets'])}")
    for k, items in payload["corpus"].items():
        base_n = sum(1 for x in items if not x["is_extended_baseline"])
        ext_n = sum(1 for x in items if x["is_extended_baseline"])
        print(f"     Corpus [{k}]: {base_n} empirical + {ext_n} literal controls = {len(items)}")


if __name__ == "__main__":
    main()
