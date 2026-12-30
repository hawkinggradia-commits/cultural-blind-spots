"""
ui_translations.py
Dignified, natural 4-language UI dictionary for the Cross-Lingual Semantic Drift Lab:
  - English (en)
  - ಕನ್ನಡ / Kannada (kn)
  - हिन्दी / Hindi (hi)
  - தமிழ் / Tamil (ta)

Zero external dependencies. Keeps the research lab accessible to non-English readers.
"""

from __future__ import annotations

UI_LANGUAGES = {
    "en": "English",
    "kn": "ಕನ್ನಡ (Kannada)",
    "hi": "हिन्दी (Hindi)",
    "ta": "தமிழ் (Tamil)",
}

STRINGS = {
    "lang_label": {
        "en": "Display Language",
        "kn": "ಪ್ರದರ್ಶನ ಭಾಷೆ",
        "hi": "प्रदर्शन भाषा",
        "ta": "மொழித் தேர்வு",
    },
    "low_bw_toggle": {
        "en": "Low-Bandwidth / Rural Connection Mode",
        "kn": "ಕಡಿಮೆ-ಬ್ಯಾಂಡ್‌ವಿಡ್ತ್ / ಗ್ರಾಮೀಣ ಸಂಪರ್ಕ ಮೋಡ್",
        "hi": "लो-बैंडविड्थ / ग्रामीण कनेक्शन मोड",
        "ta": "குறைந்த இணைய வேக / கிராமப்புற பயன்முறை",
    },
    "low_bw_note": {
        "en": "Rural Connection Mode is active — interactive Plotly charts are replaced with compact tables and inline SVGs so students on slow village mobile data can still read the entire research.",
        "kn": "ಗ್ರಾಮೀಣ ಸಂಪರ್ಕ ಮೋಡ್ ಸಕ್ರಿಯವಾಗಿದೆ — ನಿಧಾನಗತಿಯ ಹಳ್ಳಿ ಮೊಬೈಲ್ ಡೇಟಾದಲ್ಲಿರುವ ವಿದ್ಯಾರ್ಥಿಗಳೂ ಈ ಸಂಪೂರ್ಣ ಸಂಶೋಧನೆಯನ್ನು ಸುಲಭವಾಗಿ ಓದಲು ಭಾರವಾದ Plotly ಚಾರ್ಟ್‌ಗಳನ್ನು ಹಗುರವಾದ ಕೋಷ್ಟಕಗಳು ಮತ್ತು SVG ಚಿತ್ರಗಳಿಂದ ಬದಲಾಯಿಸಲಾಗಿದೆ.",
        "hi": "ग्रामीण कनेक्शन मोड सक्रिय है — धीमे गाँव के मोबाइल डेटा पर पढ़ने वाले विद्यार्थी भी यह पूरा शोध पढ़ सकें, इसलिए भारी Plotly चार्ट की जगह हल्की तालिकाएँ और कॉम्पैक्ट SVG दिखाए जा रहे हैं।",
        "ta": "கிராமப்புற இணைப்பு பயன்முறை இயக்கப்பட்டுள்ளது — மெதுவான கிராம மொபைல் இணையத்தைப் பயன்படுத்தும் மாணவர்களும் இந்த ஆய்வை முழுமையாகப் படிக்க, கனமான Plotly வரைபடங்களுக்குப் பதில் இலகுவான அட்டவணைகளும் சிறிய SVG படங்களும் காட்டப்படுகின்றன.",
    },
    "ribbon_title": {
        "en": "Cultural Blind Spots · Interactive NLP Monograph",
        "kn": "ಸಾಂಸ್ಕೃತಿಕ ಅಂಧಬಿಂದುಗಳು · ಸಂವಾದಾತ್ಮಕ NLP ಸಂಶೋಧನಾ ಪ್ರಯೋಗಾಲಯ",
        "hi": "सांस्कृतिक अंधबिंदु · संवादात्मक NLP शोध प्रयोगशाला",
        "ta": "கலாச்சார குருட்டுப் புள்ளிகள் · ஊடாடும் NLP ஆராய்ச்சி ஆய்வகம்",
    },
    "ribbon_status": {
        "en": "● Public Precomputed Lab · Zero API Key Required · <2s Boot",
        "kn": "● ಸಾರ್ವಜನಿಕ ಪ್ರಯೋಗಾಲಯ · API ಕೀ ಅಗತ್ಯವಿಲ್ಲ · <2ಸೆ ಲೋಡ್",
        "hi": "● सार्वजनिक प्रयोगशाला · कोई API कुंजी आवश्यक नहीं · <2से लोड",
        "ta": "● பொது ஆய்வகம் · API விசை தேவையில்லை · <2வி தொடக்கம்",
    },
    "hero_title": {
        "en": "When Language Loses Its Home",
        "kn": "ಭಾಷೆ ತನ್ನ ಮನೆಯನ್ನು ಕಳೆದುಕೊಂಡಾಗ",
        "hi": "जब भाषा अपना घर खो देती है",
        "ta": "மொழி தன் வீட்டை இழக்கும்போது",
    },
    "hero_deck": {
        "en": "An interactive audit of cross-lingual semantic drift, multi-hop translation decay, and tokenization bias across <b>9 Indian languages</b> — built to show what English-centric embeddings erase, and how a single sentence of cultural context can bring it back.",
        "kn": "<b>9 ಭಾರತೀಯ ಭಾಷೆಗಳಲ್ಲಿ</b> ಅಂತರಭಾಷಾ ಅರ್ಥ-ಪಲ್ಲಟ (semantic drift), ಬಹು-ಹಂತದ ಅನುವಾದ ಕ್ಷಯ ಮತ್ತು ಟೋಕನೈಸೇಶನ್ ಪಕ್ಷಪಾತಗಳ ಸಂವಾದಾತ್ಮಕ ಪರಿಶೀಲನೆ — ಇಂಗ್ಲಿಷ್-ಕೇಂದ್ರಿತ AI ಮಾದರಿಗಳು ಏನನ್ನು ಅಳಿಸುತ್ತವೆ ಮತ್ತು ಒಂದೇ ಒಂದು ಸಾಂಸ್ಕೃತಿಕ ಸಂದರ್ಭದ ವಾಕ್ಯ ಅದನ್ನು ಹೇಗೆ ಮರಳಿ ತರುತ್ತದೆ ಎಂಬುದರ ಪ್ರಾತ್ಯಕ್ಷಿಕೆ.",
        "hi": "<b>9 भारतीय भाषाओं</b> में क्रॉस-लिंगुअल अर्थ-भटकाव (semantic drift), बहु-चरणीय अनुवाद क्षरण और टोकनाइज़ेशन पक्षपात का संवादात्मक ऑडिट — यह दिखाने के लिए कि अंग्रेज़ी-केंद्रित मॉडल क्या मिटा देते हैं और सांस्कृतिक संदर्भ का एक वाक्य उसे कैसे वापस ला सकता है।",
        "ta": "<b>9 இந்திய மொழிகளில்</b> மொழி கடந்த பொருள் சிதைவு (semantic drift), பல-நிலை மொழிபெயர்ப்புத் தேய்மானம் மற்றும் டோக்கனைசேஷன் சார்பு குறித்த ஊடாடும் தணிக்கை — ஆங்கில-மைய மாதிரிகள் எதை அழிக்கின்றன, ஒரே ஒரு கலாச்சாரப் பின்னணி வாக்கியம் அதை எவ்வாறு மீட்டெடுக்கிறது என்பதைக் காட்டும் ஆய்வு.",
    },
    "author_note_label": {
        "en": "Author’s Note:",
        "kn": "ಲೇಖಕರ ಟಿಪ್ಪಣಿ:",
        "hi": "लेखक का नोट:",
        "ta": "ஆசிரியர் குறிப்பு:",
    },
    "author_note_body": {
        "en": "When a model reduces Kannada <i>abhimana</i> (quiet protective affection) to “pride,” or Tamil <i>paavam</i> (tender empathy) to “sin,” it does more than misclassify a token. It flattens the kinship, ethics, and humor through which hundreds of millions of people understand love and duty. This lab preserves our baseline finding of <b>{drift:.4f} mean distortion</b> under <code>all-MiniLM-L6-v2</code> and demonstrates a lightweight, human-centered mitigation.",
        "kn": "ಒಂದು AI ಮಾದರಿ ಕನ್ನಡದ <i>ಅಭಿಮಾನ</i> (ಮೌನ ರಕ್ಷಣಾತ್ಮಕ ಪ್ರೀತಿ) ಎಂಬ ಪದವನ್ನು ಕೇವಲ ‘ಹೆಮ್ಮೆ’ (pride) ಎಂದೋ, ತಮಿಳಿನ <i>பாவம்</i> (ಮೃದುವಾದ ಕರುಣೆ) ಎಂಬ ಪದವನ್ನು ‘ಪಾಪ’ (sin) ಎಂದೋ ಕುಗ್ಗಿಸಿದಾಗ, ಅದು ಕೇವಲ ಪದದ ತಪ್ಪಲ್ಲ; ಕೋಟ್ಯಂತರ ಜನರು ಪ್ರೀತಿ, ನೈತಿಕತೆ ಮತ್ತು ಬಾಂಧವ್ಯವನ್ನು ಅರ್ಥಮಾಡಿಕೊಳ್ಳುವ ದಾರಿಯನ್ನೇ ಚಪ್ಪಟೆಗೊಳಿಸುತ್ತದೆ. ಈ ಪ್ರಯೋಗಾಲಯವು <code>all-MiniLM-L6-v2</code> ಅಡಿಯಲ್ಲಿ <b>{drift:.4f} ಸರಾಸರಿ ಅರ್ಥ-ವಿಕೃತಿ</b>ಯನ್ನು ದಾಖಲಿಸಿ, ಸರಳ ಮಾನವ-ಕೇಂದ್ರಿತ ಪರಿಹಾರವನ್ನು ತೋರಿಸುತ್ತದೆ.",
        "hi": "जब कोई AI मॉडल कन्नड़ <i>अभिमान</i> (शांत, रक्षक स्नेह) को केवल ‘गर्व’ (pride) या तमिल <i>பாவம்</i> (कोमल करुणा) को ‘पाप’ (sin) में समेट देता है, तो वह सिर्फ़ एक शब्द की ग़लती नहीं करता — वह उस आत्मीयता, नैतिकता और हास्य को सपाट कर देता है जिससे करोड़ों लोग प्रेम और कर्तव्य को समझते हैं। यह लैब <code>all-MiniLM-L6-v2</code> में <b>{drift:.4f} औसत विरूपण</b> के हमारे मुख्य निष्कर्ष को सुरक्षित रखती है और एक सरल मानवीय समाधान प्रस्तुत करती है।",
        "ta": "ஒரு AI மாதிரி கன்னட <i>அபிமானம்</i> (அமைதியான, பாதுகாக்கும் அன்பு) என்பதை ‘பெருமை’ (pride) என்றோ, தமிழ் <i>பாவம்</i> (கனிவான இரக்கம்) என்பதை ‘குற்றம்/பாவம்’ (sin) என்றோ சுருக்கும்போது, அது ஒரு சொல்லின் பிழை மட்டுமல்ல — கோடிக்கணக்கான மக்கள் அன்பையும் கடமையையும் உணரும் பண்பாட்டு ஆழத்தையே தட்டையாக்குகிறது. இந்த ஆய்வகம் <code>all-MiniLM-L6-v2</code>-இன் <b>{drift:.4f} சராசரி சிதைவு</b> முடிவைப் பாதுகாத்து, எளிய மனித-மையத் தீர்வைக் காட்டுகிறது.",
    },
    "author_sig": {
        "en": "— Somesh Santosh Hadimani · Independent Undergraduate NLP Research · Karnataka, India",
        "kn": "— ಸೋಮೇಶ್ ಸಂತೋಷ್ ಹಾದಿಮನಿ · ಸ್ವತಂತ್ರ ಪದವಿಪೂರ್ವ NLP ಸಂಶೋಧನೆ · ಕರ್ನಾಟಕ, ಭಾರತ",
        "hi": "— सोमेश संतोष हादिमनी · स्वतंत्र स्नातक NLP शोध · कर्नाटक, भारत",
        "ta": "— சோமேஷ் சந்தோஷ் ஹாடிமனி · சுயாதீன இளங்கலை NLP ஆராய்ச்சி · கர்நாடகா, இந்தியா",
    },
    # 8 Tab Labels
    "tab_1": {"en": "1 · Telephone Lab", "kn": "1 · ದೂರವಾಣಿ ಲ್ಯಾಬ್", "hi": "1 · टेलीफोन लैब", "ta": "1 · தொடர்பு ஆய்வகம்"},
    "tab_2": {"en": "2 · Token X-Ray", "kn": "2 · ಟೋಕನ್ ಎಕ್ಸ್-ರೇ", "hi": "2 · टोकन एक्स-रे", "ta": "2 · டோக்கன் எக்ஸ்-ரே"},
    "tab_3": {"en": "3 · Cultural Bridges", "kn": "3 · ಸಾಂಸ್ಕೃತಿಕ ಸೇತುವೆ", "hi": "3 · सांस्कृतिक सेतु", "ta": "3 · கலாச்சாரப் பாலம்"},
    "tab_4": {"en": "4 · Harm Auditor", "kn": "4 · ಹಾನಿ ಪರಿಶೀಲಕ", "hi": "4 · हानि परीक्षक", "ta": "4 · பாதிப்புத் தணிக்கை"},
    "tab_5": {"en": "5 · Preserve a Word", "kn": "5 · ಪದ ಉಳಿಸಿ", "hi": "5 · एक शब्द सहेजें", "ta": "5 · ஒரு சொல்லைக் காக்கவும்"},
    "tab_6": {"en": "6 · Fix Your AI (Kit)", "kn": "6 · ನಿಮ್ಮ AI ಸರಿಪಡಿಸಿ", "hi": "6 · अपना AI सुधारें", "ta": "6 · உங்கள் AI-ஐச் சீராக்குக"},
    "tab_7": {"en": "7 · Kinship & Atlas", "kn": "7 · ಬಾಂಧವ್ಯ & ನಕ್ಷೆ", "hi": "7 · नातेदारी & मानचित्र", "ta": "7 · உறவு & வரைபடம்"},
    "tab_8": {"en": "8 · Math & Export", "kn": "8 · ಗಣಿತ ಮತ್ತು ರಫ್ತು", "hi": "8 · गणित और निर्यात", "ta": "8 · கணிதம் & ஏற்றுமதி"},
    # KPI labels
    "kpi_baseline": {"en": "Baseline Mean Drift", "kn": "ಮೂಲ ಸರಾಸರಿ ಪಲ್ಲಟ", "hi": "मूल औसत विचलन", "ta": "அடிப்படை சராசரி சிதைவு"},
    "kpi_angle": {"en": "Angular Meaning Shift (θ)", "kn": "ಕೋನೀಯ ಅರ್ಥ ಬದಲಾವಣೆ (θ)", "hi": "कोणीय अर्थ विचलन (θ)", "ta": "கோணப் பொருள் மாற்றம் (θ)"},
    "kpi_tax": {"en": "Mean Tokenization Tax", "kn": "ಸರಾಸರಿ ಟೋಕನ್ ತೆರಿಗೆ", "hi": "औसत टोकनाइज़ेशन कर", "ta": "சராசரி டோக்கன் வரி"},
    "kpi_repair": {"en": "Anchor Repair Gain", "kn": "ಆ್ಯಂಕರ್ ದುರಸ್ತಿ ಲಾಭ", "hi": "एंकर सुधार लाभ", "ta": "நங்கூர மீட்பு ஆதாயம்"},
    # Section headings across tabs
    "t1_anim_h": {"en": "5-Hop “Semantic Telephone” Decay Animator", "kn": "5-ಹಂತದ “ಅರ್ಥ ದೂರವಾಣಿ” ಕ್ಷಯ ವಿಶ್ಲೇಷಕ", "hi": "5-चरणीय “अर्थ टेलीफ़ोन” क्षरण एनीमेटर", "ta": "5-நிலை “பொருள் தொலைபேசி” தேய்மானக் காட்சி"},
    "t1_anim_sub": {"en": "Press <b>▶ Play Hops 0→5</b> or drag the slider to watch meaning spiral across <i>Native → English → Native</i> round-trips.", "kn": "<i>ಮಾತೃಭಾಷೆ → ಇಂಗ್ಲಿಷ್ → ಮಾತೃಭಾಷೆ</i> ಸುತ್ತುಗಳಲ್ಲಿ ಅರ್ಥವು ಹೇಗೆ ಬದಲಾಗುತ್ತದೆ ಎಂಬುದನ್ನು ವೀಕ್ಷಿಸಿ.", "hi": "देखें कि <i>मातृभाषा → अंग्रेज़ी → मातृभाषा</i> चक्रों में अर्थ कैसे बदलता और बिखरता है।", "ta": "<i>தாய்மொழி → ஆங்கிலம் → தாய்மொழி</i> சுற்றுகளில் பொருள் எவ்வாறு சிதைகிறது என்பதைப் பாருங்கள்."},
    "t1_ent_h": {"en": "Entropy Retention Curve", "kn": "ಅರ್ಥ ಉಳಿಕೆ ರೇಖೆ", "hi": "अर्थ प्रतिधारण वक्र", "ta": "பொருள் தக்கவைப்பு வளைவு"},
    "t1_tri_h": {"en": "3-Vertex Semantic Triangle", "kn": "3-ಶೃಂಗ ಅರ್ಥ ತ್ರಿಕೋನ", "hi": "3-शीर्ष अर्थ त्रिभुज", "ta": "3-முனை பொருள் முக்கோணம்"},
    "t1_radar_h": {"en": "5-Axis Cultural Fidelity Radar & Preservation Grades", "kn": "5-ಅಕ್ಷ ಸಾಂಸ್ಕೃತಿಕ ನಿಖರತೆ ಮತ್ತು ಶ್ರೇಣಿಗಳು", "hi": "5-अक्ष सांस्कृतिक निष्ठा राडार और ग्रेड", "ta": "5-அச்சு கலாச்சார நம்பகத்தன்மை மற்றும் தரங்கள்"},
    "t2_h": {"en": "Subword “Tokenization Tax” X-Ray", "kn": "ಉಪ-ಪದ “ಟೋಕನೈಸೇಶನ್ ತೆರಿಗೆ” ಎಕ್ಸ್-ರೇ", "hi": "सब-वर्ड “टोकनाइज़ेशन कर” एक्स-रे", "ta": "துணைச் சொல் “டோக்கனைசேஷன் வரி” எக்ஸ்-ரே"},
    "t2_live_h": {"en": "Live Custom Sentence Analyzer (Offline · Zero API Key)", "kn": "ನೇರ ಸ್ವಂತ ವಾಕ್ಯ ವಿಶ್ಲೇಷಕ (ಆಫ್‌ಲೈನ್ · API ಕೀ ಇಲ್ಲದೆ)", "hi": "लाइव कस्टम वाक्य विश्लेषक (ऑफ़लाइन · बिना API कुंजी)", "ta": "நேரடி சொந்த வாக்கியப் பகுப்பாய்வி (ஆஃப்லைன் · API விசை தேவையில்லை)"},
    "t3_h": {"en": "The Universal Cultural Bridge", "kn": "ಸಾರ್ವತ್ರಿಕ ಸಾಂಸ್ಕೃತಿಕ ಸೇತುವೆ", "hi": "सार्वभौमिक सांस्कृतिक सेतु", "ta": "உலகளாவிய கலாச்சாரப் பாலம்"},
    "t3_lead": {
        "en": "When an Indian word fails to translate cleanly into English, it is rarely because the feeling is foreign to humanity. More often, English simply lacks a vessel for it — while cultures from <b>Japan, Wales, Germany, Portugal, Greece, Korea, Sweden, Spain, Finland, and South Africa</b> hold an exact emotional twin.",
        "kn": "ಒಂದು ಭಾರತೀಯ ಪದ ಇಂಗ್ಲಿಷ್‌ಗೆ ನೇರವಾಗಿ ಅನುವಾದವಾಗದಿದ್ದರೆ, ಆ ಭಾವನೆ ಮನುಷ್ಯರಿಗೆ ಅಪರಿಚಿತ ಎಂದರ್ಥವಲ್ಲ. ಹೆಚ್ಚಾಗಿ ಇಂಗ್ಲಿಷ್‌ನಲ್ಲಿ ಅದಕ್ಕೆ ತಕ್ಕ ಪದವಿರುವುದಿಲ್ಲ — ಆದರೆ <b>ಜಪಾನ್, ವೇಲ್ಸ್, ಜರ್ಮನಿ, ಪೋರ್ಚುಗಲ್, ಗ್ರೀಸ್, ಕೊರಿಯಾ, ಸ್ವೀಡನ್, ಸ್ಪೇನ್ ಮತ್ತು ದಕ್ಷಿಣ ಆಫ್ರಿಕಾ</b> ಸಂಸ್ಕೃತಿಗಳಲ್ಲಿ ಅದೇ ಭಾವನೆಯ ಸಹೋದರ ಪದಗಳಿವೆ.",
        "hi": "जब कोई भारतीय शब्द अंग्रेज़ी में सीधे अनुवाद नहीं होता, तो इसका अर्थ यह नहीं कि वह भावना मानवता के लिए अनजानी है। अक्सर अंग्रेज़ी में उसके लिए उपयुक्त शब्द नहीं होता — जबकि <b>जापान, वेल्स, जर्मनी, पुर्तगाल, ग्रीस, कोरिया, स्वीडन, स्पेन और दक्षिण अफ़्रीका</b> की संस्कृतियों में उसके सगे भावनात्मक जुड़वाँ मौजूद हैं।",
        "ta": "ஒரு இந்தியச் சொல் ஆங்கிலத்தில் துல்லியமாக மொழிபெயர்க்கப்படாவிட்டால், அந்த உணர்வு மனிதகுலத்திற்குப் புதியது என்று பொருளல்ல. ஆங்கிலத்தில் அதற்குரிய சொல் இல்லாமல் இருக்கலாம் — ஆனால் <b>ஜப்பான், வேல்ஸ், ஜெர்மனி, போர்ச்சுகல், கிரீஸ், கொரியா, ஸ்வீடன், ஸ்பெயின் மற்றும் தென்னாப்பிரிக்கா</b> பண்பாடுகளில் அதே உணர்வின் இணைச் சொற்கள் உள்ளன.",
    },
    "t3_prov_h": {
        "en": "Proverb-to-Proverb Matcher (10 Indian Proverbs ↔ 4 World Traditions)",
        "kn": "ಗಾದೆ-ಗಾದೆ ಜೋಡಣೆ (10 ಭಾರತೀಯ ಗಾದೆಗಳು ↔ 4 ವಿಶ್ವ ಸಂಪ್ರದಾಯಗಳು)",
        "hi": "कहावत-से-कहावत मिलान (10 भारतीय कहावतें ↔ 4 विश्व परंपराएँ)",
        "ta": "பழமொழி-இணைப்பி (10 இந்திய பழமொழிகள் ↔ 4 உலக மரபுகள்)",
    },
    "t3_prov_sub": {
        "en": "Literal word-for-word AI translation mangles rich metaphors into absurd phrases. Cultural-intent matching pairs <b>Kannada, Tamil, Hindi, Marathi, and Bengali</b> proverbs with their exact wisdom twins in <b>Japanese, African, Latin American, and European</b> traditions.",
        "kn": "ನೇರ ಪದ-ಅನುವಾದವು ಗಾದೆಗಳ ಸೌಂದರ್ಯವನ್ನು ಹಾಳುಮಾಡುತ್ತದೆ. ಸಾಂಸ್ಕೃತಿಕ ಆಶಯ ಜೋಡಣೆಯು <b>ಕನ್ನಡ, ತಮಿಳು, ಹಿಂದಿ, ಮರಾಠಿ ಮತ್ತು ಬಂಗಾಳಿ</b> ಗಾದೆಗಳನ್ನು <b>ಜಪಾನೀಸ್, ಆಫ್ರಿಕನ್, ಲ್ಯಾಟಿನ್ ಅಮೆರಿಕನ್ ಮತ್ತು ಯುರೋಪಿಯನ್</b> ಜಾಣ್ಮೆಯೊಂದಿಗೆ ಬೆಸೆಯುತ್ತದೆ.",
        "hi": "शाब्दिक AI अनुवाद कहावतों के रूपक को बिगाड़ देता है। सांस्कृतिक-आशय मिलान <b>कन्नड़, तमिल, हिंदी, मराठी और बंगाली</b> कहावतों को <b>जापानी, अफ़्रीकी, लैटिन अमेरिकी और यूरोपीय</b> कहावतों से जोड़ता है।",
        "ta": "சொல்லுக்குச் சொல் AI மொழிபெயர்ப்பு பழமொழிகளின் உவமையைச் சிதைக்கிறது. கலாச்சார-நோக்க இணைப்பு <b>கன்னட, தமிழ், இந்தி, மராத்தி, வங்காள</b> பழமொழிகளை <b>ஜப்பானிய, ஆப்பிரிக்க, லத்தீன் அமெரிக்க, ஐரோப்பிய</b> மரபுகளுடன் இணைக்கிறது.",
    },
    "t4_h": {"en": "High-Stakes Translation Harm Auditor", "kn": "ಅತಿ-ಸೂಕ್ಷ್ಮ ಅನುವಾದ ಹಾನಿ ಪರಿಶೀಲಕ", "hi": "उच्च-जोखिम अनुवाद हानि परीक्षक", "ta": "அதி-முக்கியத்துவ மொழிபெயர்ப்பு பாதிப்புத் தணிக்கை"},
    "t4_lead": {
        "en": "Semantic drift is not an abstract benchmark curiosity. When naive English-centric AI translates a villager’s medical idiom, a farmer’s land record, or a student’s mother-tongue metaphor, <b>vulnerable non-English speakers pay the real-world price</b>. Use the domain toggles below to inspect authentic failure modes and copy free, culturally-safe prompts.",
        "kn": "ಅರ್ಥ-ಪಲ್ಲಟವು ಕೇವಲ ಶೈಕ್ಷಣಿಕ ಚರ್ಚೆಯಲ್ಲ. ಇಂಗ್ಲಿಷ್-ಕೇಂದ್ರಿತ AI ಗ್ರಾಮಸ್ಥರ ಆರೋಗ್ಯ ನುಡಿಗಟ್ಟು, ರೈತರ ಭೂ ದಾಖಲೆ ಅಥವಾ ವಿದ್ಯಾರ್ಥಿಯ ಮಾತೃಭಾಷಾ ಉಪಮೆಯನ್ನು ತಪ್ಪಾಗಿ ಅನುವಾದಿಸಿದಾಗ, <b>ಸಾಮಾನ್ಯ ಜನರು ನಿಜಜೀವನದಲ್ಲಿ ಬೆಲೆ ತೆರುತ್ತಾರೆ</b>. ಸುರಕ್ಷಿತ ಪ್ರಾಂಪ್ಟ್‌ಗಳನ್ನು ಪಡೆಯಲು ಕೆಳಗಿನ ಕ್ಷೇತ್ರಗಳನ್ನು ಆಯ್ಕೆಮಾಡಿ.",
        "hi": "अर्थ-भटकाव केवल एक अकादमिक प्रश्न नहीं है। जब अंग्रेज़ी-केंद्रित AI किसी ग्रामीण रोगी के मुहावरे, किसान के भूमि अभिलेख या विद्यार्थी के रूपक का ग़लत अनुवाद करता है, तो <b>आम नागरिक वास्तविक जीवन में उसकी क़ीमत चुकाते हैं</b>। सुरक्षित प्रॉम्प्ट कॉपी करने के लिए नीचे दिए गए क्षेत्र चुनें।",
        "ta": "பொருள் சிதைவு வெறும் ஆய்வுக்கூடக் கேள்வி அல்ல. ஆங்கில-மைய AI ஒரு கிராமத்து நோயாளியின் கூற்றையோ, விவசாயியின் நில ஆவணத்தையோ, மாணவரின் தாய்மொழி உவமையையோ தவறாக மொழிபெயர்க்கும்போது, <b>சாமானிய மக்கள் நிஜ வாழ்க்கையில் பாதிப்படைகிறார்கள்</b>. பாதுகாப்பான தூண்டுதல்களைப் (prompts) பெற கீழே உள்ள துறைகளைத் தேர்ந்தெடுக்கவும்.",
    },
    "t5_h": {"en": "Preserve a Word From Your Culture", "kn": "ನಿಮ್ಮ ಸಂಸ್ಕೃತಿಯ ಒಂದು ಪದವನ್ನು ಉಳಿಸಿ", "hi": "अपनी संस्कृति का एक शब्द सहेजें", "ta": "உங்கள் பண்பாட்டின் ஒரு சொல்லைக் காக்கவும்"},
    "t5_lead": {
        "en": "Every family carries at least one word that refuses to fit inside an English dictionary. Type a word from your home below to preview its <b>Tokenization Tax</b>, generate a keepsake <b>Cultural Preservation Card</b>, and contribute it to the open archive via GitHub (free, zero backend database needed).",
        "kn": "ಪ್ರತಿಯೊಂದು ಕುಟುಂಬದಲ್ಲೂ ಇಂಗ್ಲಿಷ್ ನಿಘಂಟಿಗೆ ಸಿಲುಕದ ಕನಿಷ್ಠ ಒಂದು ಸುಂದರ ಪದವಿರುತ್ತದೆ. ನಿಮ್ಮ ಮನೆಯ ಪದವನ್ನು ಕೆಳಗೆ ಬರೆಯಿರಿ — <b>ಸಾಂಸ್ಕೃತಿಕ ಸಂರಕ್ಷಣಾ ಕಾರ್ಡ್</b> ರಚಿಸಿ ಮತ್ತು ಅದನ್ನು GitHub ಮೂಲಕ ಮುಕ್ತ ಸಂಗ್ರಹಕ್ಕೆ ಸೇರಿಸಿ.",
        "hi": "हर परिवार के पास कम से कम एक ऐसा शब्द होता है जो अंग्रेज़ी शब्दकोश में समा नहीं पाता। नीचे अपने घर का शब्द लिखें — <b>सांस्कृतिक संरक्षण कार्ड</b> पाएँ और इसे GitHub के माध्यम से मुक्त संग्रह में जोड़ें।",
        "ta": "ஒவ்வொரு குடும்பத்திடமும் ஆங்கில அகராதிக்குள் அடங்காத ஒரு அழகிய சொல் இருக்கும். உங்கள் வீட்டின் சொல்லைக் கீழே எழுதுங்கள் — <b>கலாச்சாரப் பாதுகாப்பு அட்டையைப்</b> பெற்று GitHub வழியே திறந்த களஞ்சியத்தில் சேர்க்கவும்.",
    },
    "t6_h": {"en": "Fix Your Own AI — Free Open-Source Cultural Guardrail Kit", "kn": "ನಿಮ್ಮ AI ಅನ್ನು ಸರಿಪಡಿಸಿ — ಉಚಿತ ಓಪನ್-ಸೋರ್ಸ್ ಸಾಂಸ್ಕೃತಿಕ ಗಾರ್ಡ್‌ರೇಲ್ ಕಿಟ್", "hi": "अपना AI सुधारें — मुफ़्त ओपन-सोर्स सांस्कृतिक गार्डरेल किट", "ta": "உங்கள் AI-ஐச் சீராக்குக — இலவச திறந்த-மூல கலாச்சாரப் பாதுகாப்புத் தொகுப்பு"},
    "t6_mit_sub": {
        "en": "<b>Free forever for educators, rural clinics, and open-source builders.</b> Pick your target Indian languages and domain to generate a zero-dependency System Prompt, Python <code>cultural_anchor()</code> helper, and RAG/evaluation JSON glossary.",
        "kn": "<b>ಶಿಕ್ಷಕರು, ಗ್ರಾಮೀಣ ಕ್ಲಿನಿಕ್‌ಗಳು ಮತ್ತು ಓಪನ್-ಸೋರ್ಸ್ ನಿರ್ಮಾತೃಗಳಿಗೆ ಎಂದೆಂದಿಗೂ ಉಚಿತ.</b> ನಿಮ್ಮ ಭಾಷೆ ಮತ್ತು ಕ್ಷೇತ್ರವನ್ನು ಆಯ್ಕೆಮಾಡಿ System Prompt, Python <code>cultural_anchor()</code> ಸಹಾಯಕ ಮತ್ತು JSON ಪದಕೋಶವನ್ನು ಪಡೆಯಿರಿ.",
        "hi": "<b>शिक्षकों, ग्रामीण क्लिनिकों और ओपन-सोर्स निर्माताओं के लिए सदा मुफ़्त।</b> अपनी भाषाएँ और क्षेत्र चुनकर System Prompt, Python <code>cultural_anchor()</code> हेल्पर और JSON शब्दावली प्राप्त करें।",
        "ta": "<b>ஆசிரியர்கள், கிராமப்புற மருத்துவமனைகள் மற்றும் திறந்த-மூல உருவாக்குநர்களுக்கு என்றும் இலவசம்.</b> மொழிகளையும் துறையையும் தேர்ந்தெடுத்து System Prompt, Python <code>cultural_anchor()</code> மற்றும் JSON சொற்களஞ்சியத்தைப் பெறுங்கள்.",
    },
    "t7_kin_h": {
        "en": "Kinship & Respect Nuance Inspector",
        "kn": "ಬಾಂಧವ್ಯ ಮತ್ತು ಗೌರವ ಸೂಕ್ಷ್ಮತೆ ಪರಿಶೀಲಕ",
        "hi": "नातेदारी एवं सम्मान सूक्ष्मता परीक्षक",
        "ta": "உறவுமுறை & மரியாதை நுணுக்க ஆய்வகம்",
    },
    "t7_kin_sub": {
        "en": "Indian languages encode precise family lineage, warmth, and social respect inside words like <i>Anna, Akka, Bhaiya, Didi, Aji, Mama,</i> and <i>Chacha</i> — which English flattens into “brother / sister / uncle.” Compare Western embedding drift before and after Cultural Anchoring.",
        "kn": "<i>ಅಣ್ಣ, ಅಕ್ಕ, ಭೈಯಾ, ದೀದಿ, ಆಜಿ, ಮಾಮಾ, ಚಾಚಾ</i> ಮುಂತಾದ ಪದಗಳು ಕುಟುಂಬದ ಆತ್ಮೀಯತೆ ಮತ್ತು ಗೌರವವನ್ನು ಒಳಗೊಂಡಿವೆ; ಇಂಗ್ಲಿಷ್ ಇವುಗಳನ್ನು ಕೇವಲ “brother/sister/uncle” ಎಂದು ಕುಗ್ಗಿಸುತ್ತದೆ. ಸಾಂಸ್ಕೃತಿಕ ಆ್ಯಂಕರ್ ದುರಸ್ತಿಗೂ ಮುನ್ನ ಮತ್ತು ನಂತರದ ವ್ಯತ್ಯಾಸವನ್ನು ನೋಡಿ.",
        "hi": "<i>अन्ना, अक्का, भैया, दीदी, आजी, मामा, चाचा</i> जैसे शब्दों में पारिवारिक स्नेह और सामाजिक सम्मान जुड़ा होता है — जिन्हें अंग्रेज़ी “brother / sister / uncle” में समेट देती है। सांस्कृतिक एंकरिंग से पहले और बाद का विचलन देखें।",
        "ta": "<i>அண்ணா, அக்கா, பையா, தீதி, ஆஜி, மாமா, சாச்சா</i> போன்ற சொற்கள் குடும்ப அன்பையும் சமூக மரியாதையையும் தாங்குகின்றன — ஆங்கிலம் அவற்றை “brother / sister / uncle” எனச் சுருக்குகிறது. கலாச்சார நங்கூர மீட்பிற்கு முன்/பின் சிதைவை ஒப்பிடுக.",
    },
    "t7_pca_h": {"en": "2D PCA Vector Space Map — 9 Indian Languages vs. English Anchors", "kn": "2D PCA ವೆಕ್ಟರ್ ನಕ್ಷೆ — 9 ಭಾರತೀಯ ಭಾಷೆಗಳು ಮತ್ತು ಇಂಗ್ಲಿಷ್ ಆಧಾರಬಿಂದುಗಳು", "hi": "2D PCA वेक्टर स्पेस मानचित्र — 9 भारतीय भाषाएँ बनाम अंग्रेज़ी केंद्र", "ta": "2D PCA வெக்டர் வரைபடம் — 9 இந்திய மொழிகள் vs ஆங்கில மையங்கள்"},
    "t7_heat_h": {"en": "9-Language × Category Drift Heatmap", "kn": "9-ಭಾಷೆ × ವರ್ಗ ಅರ್ಥ-ಪಲ್ಲಟ ಕೋಷ್ಟಕ", "hi": "9-भाषा × श्रेणी विचलन हीटमैप", "ta": "9-மொழி × பிரிவு சிதைவு அட்டவணை"},
    "t7_lit_h": {"en": "2025–2026 Research Context & Positioning", "kn": "2025–2026 ಸಂಶೋಧನಾ ಹಿನ್ನೆಲೆ ಮತ್ತು ಸ್ಥಾನ", "hi": "2025–2026 शोध संदर्भ एवं स्थिति", "ta": "2025–2026 ஆராய்ச்சிப் பின்னணி"},
    "t8_math_h": {"en": "Formal Mathematical Definitions", "kn": "ಗಣಿತೀಯ ಸೂತ್ರಗಳು ಮತ್ತು ವ್ಯಾಖ್ಯಾನಗಳು", "hi": "औपचारिक गणितीय परिभाषाएँ", "ta": "முறையான கணித வரையறைகள்"},
    "t8_meth_h": {"en": "Methodology & Reproducibility Note", "kn": "ವಿಧಾನ ಮತ್ತು ಪುನರುತ್ಪಾದನೆ ಟಿಪ್ಪಣಿ", "hi": "पद्धति एवं पुनरुत्पादन नोट", "ta": "வழிமுறை & மறுஉருவாக்கக் குறிப்பு"},
    "t8_exp_h": {"en": "1-Click Audit Report Export", "kn": "1-ಕ್ಲಿಕ್ ವರದಿ ಡೌನ್‌ಲೋಡ್", "hi": "1-क्लिक ऑडिट रिपोर्ट निर्यात", "ta": "1-கிளிக் அறிக்கை பதிவிறக்கம்"},
    "footer_text": {
        "en": "Cultural Blind Spots Research Lab · <b>Somesh Santosh Hadimani</b> · Built for open, human-centered multilingual NLP evaluation.",
        "kn": "ಸಾಂಸ್ಕೃತಿಕ ಅಂಧಬಿಂದುಗಳ ಸಂಶೋಧನಾ ಪ್ರಯೋಗಾಲಯ · <b>ಸೋಮೇಶ್ ಸಂತೋಷ್ ಹಾದಿಮನಿ</b> · ಮಾನವ-ಕೇಂದ್ರಿತ ಬಹುಭಾಷಾ NLP ಮೌಲ್ಯಮಾಪನಕ್ಕಾಗಿ ನಿರ್ಮಿಸಲಾಗಿದೆ.",
        "hi": "सांस्कृतिक अंधबिंदु शोध प्रयोगशाला · <b>सोमेश संतोष हादिमनी</b> · खुले, मानव-केंद्रित बहुभाषी NLP मूल्यांकन के लिए निर्मित।",
        "ta": "கலாச்சார குருட்டுப் புள்ளிகள் ஆராய்ச்சி ஆய்வகம் · <b>சோமேஷ் சந்தோஷ் ஹாடிமனி</b> · மனித-மைய பன்மொழி NLP மதிப்பீட்டிற்காக உருவாக்கப்பட்டது.",
    },
    # 60-Second Guided Tour Banner
    "tour_prompt": {
        "en": "New here? Take the 60-Second Research Tour",
        "kn": "ಹೊಸಬರೇ? 60-ಸೆಕೆಂಡ್ ಸಂಶೋಧನಾ ಮಾರ್ಗದರ್ಶಿ",
        "hi": "नए हैं? 60-सेकंड शोध यात्रा देखें",
        "ta": "புதியவரா? 60-வினாடி ஆராய்ச்சிச் சுற்றுலா",
    },
    "tour_btn_1": {
        "en": "1 · See a word break",
        "kn": "1 · ಪದ ಮುರಿಯುವುದನ್ನು ನೋಡಿ",
        "hi": "1 · शब्द कैसे टूटता है",
        "ta": "1 · சொல் சிதைவதைக் காண்க",
    },
    "tour_btn_2": {
        "en": "2 · See why it breaks",
        "kn": "2 · ಏಕೆ ಮುರಿಯುತ್ತದೆ",
        "hi": "2 · क्यों टूटता है",
        "ta": "2 · ஏன் சிதைகிறது",
    },
    "tour_btn_3": {
        "en": "3 · Bridge & repair it",
        "kn": "3 · ಸೇತುವೆ ಮತ್ತು ದುರಸ್ತಿ",
        "hi": "3 · सेतु और सुधार",
        "ta": "3 · பாலம் & மீட்பு",
    },
    "tour_note_1": {
        "en": "<b>Step 1 of 3 (0–20s):</b> Watch Kannada <i>Abhimana</i> (quiet protective affection) spiral across 5 translation hops into “egoistical superiority” under English-centric <code>all-MiniLM-L6-v2</code> (baseline drift: 0.8379).",
        "kn": "<b>ಹಂತ 1 / 3:</b> ಕನ್ನಡದ <i>ಅಭಿಮಾನ</i> (ಮೌನ ರಕ್ಷಣಾತ್ಮಕ ಪ್ರೀತಿ) 5 ಅನುವಾದ ಹಂತಗಳಲ್ಲಿ <code>all-MiniLM-L6-v2</code> ಅಡಿಯಲ್ಲಿ ಹೇಗೆ ‘ಅಹಂಕಾರ’ವಾಗಿ ಬದಲಾಗುತ್ತದೆ ಎಂಬುದನ್ನು ನೋಡಿ.",
        "hi": "<b>चरण 1 / 3:</b> देखें कि कन्नड़ <i>अभिमान</i> (शांत रक्षक स्नेह) 5 अनुवाद चरणों में <code>all-MiniLM-L6-v2</code> के अंतर्गत कैसे ‘अहंकार’ में बदल जाता है।",
        "ta": "<b>படி 1 / 3:</b> கன்னட <i>அபிமானம்</i> (அமைதியான பாதுகாக்கும் அன்பு) 5 மொழிபெயர்ப்பு நிலைகளில் எவ்வாறு ‘அகந்தை’ எனச் சிதைகிறது என்பதைப் பாருங்கள்.",
    },
    "tour_note_2": {
        "en": "<b>Step 2 of 3 (20–40s):</b> English-centric WordPiece assigns 1 clean token to English while shattering Kannada <code>ಅಭಿಮಾನ</code> into multiple fragments (<b>5.38× Tokenization Tax</b>) before attention layers even run.",
        "kn": "<b>ಹಂತ 2 / 3:</b> ಇಂಗ್ಲಿಷ್‌ಗೆ 1 ಟೋಕನ್ ನೀಡುವ WordPiece, ಕನ್ನಡದ <code>ಅಭಿಮಾನ</code> ಪದವನ್ನು ಹಲವು ತುಂಡುಗಳಾಗಿ (<b>5.38× ಟೋಕನ್ ತೆರಿಗೆ</b>) ಒಡೆಯುತ್ತದೆ.",
        "hi": "<b>चरण 2 / 3:</b> WordPiece अंग्रेज़ी को 1 साफ़ टोकन देता है जबकि कन्नड़ <code>ಅಭಿಮಾನ</code> को अनेक टुकड़ों में (<b>5.38× टोकनाइज़ेशन कर</b>) तोड़ देता है।",
        "ta": "<b>படி 2 / 3:</b> WordPiece ஆங்கிலத்திற்கு 1 முழு டோக்கனைத் தரும்போது, கன்னட <code>ಅಭಿಮಾನ</code> சொல்லைப் பல துண்டுகளாக (<b>5.38× டோக்கன் வரி</b>) உடைக்கிறது.",
    },
    "tour_note_3": {
        "en": "<b>Step 3 of 3 (40–60s):</b> Untranslatable words aren’t isolated — <i>Ooru</i> resonates with Japanese <i>Furusato</i>, Welsh <i>Hiraeth</i>, and German <i>Heimat</i>. <b>Cultural Context Anchor Repair is now ON</b> for <i>Abhimana</i> in Tab 1.",
        "kn": "<b>ಹಂತ 3 / 3:</b> <i>ಊರು</i> ಪದವು ಜಪಾನಿನ <i>Furusato</i>, ವೆಲ್ಷ್ <i>Hiraeth</i> ಮತ್ತು ಜರ್ಮನ್ <i>Heimat</i> ಜೊತೆ ಆಳವಾದ ಸಂಬಂಧ ಹೊಂದಿದೆ. ಟ್ಯಾಬ್ 1 ರಲ್ಲಿ <b>ಸಾಂಸ್ಕೃತಿಕ ಆ್ಯಂಕರ್ ದುರಸ್ತಿ ಸಕ್ರಿಯವಾಗಿದೆ</b>.",
        "hi": "<b>चरण 3 / 3:</b> <i>ऊरु</i> जापानी <i>Furusato</i>, वेल्श <i>Hiraeth</i> और जर्मन <i>Heimat</i> से जुड़ता है। टैब 1 में <b>सांस्कृतिक एंकर सुधार सक्रिय</b> कर दिया गया है।",
        "ta": "<b>படி 3 / 3:</b> <i>ஊரு</i> சொல் ஜப்பானிய <i>Furusato</i>, வெல்ஷ் <i>Hiraeth</i>, ஜெர்மன் <i>Heimat</i> உடன் இணைகிறது. தாவல் 1-இல் <b>கலாச்சார நங்கூர மீட்பு இயக்கப்பட்டுள்ளது</b>.",
    },
    "tour_view_repaired": {
        "en": "View Repaired Abhimana in Tab 1 →",
        "kn": "ಟ್ಯಾಬ್ 1 ರಲ್ಲಿ ದುರಸ್ತಿಯಾದ ಅಭಿಮಾನ ನೋಡಿ →",
        "hi": "टैब 1 में सुधरा हुआ अभिमान देखें →",
        "ta": "தாவல் 1-இல் மீட்டெடுக்கப்பட்ட அபிமானத்தைக் காண்க →",
    },
}


def t(key: str, lang: str = "en", **kwargs) -> str:
    """Return localized string for `key` in `lang` (falling back safely to English)."""
    entry = STRINGS.get(key)
    if not entry:
        return key
    raw = entry.get(lang) or entry.get("en") or key
    if kwargs:
        try:
            return raw.format(**kwargs)
        except Exception:
            return raw
    return raw
