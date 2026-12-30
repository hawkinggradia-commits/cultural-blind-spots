"""
dataset.py
Curated dataset of culturally unique Indian words across multiple languages.
Each entry contains the word, language, translations, cultural context, and category.
"""

INDIAN_CULTURAL_WORDS = [
    # ─── HINDI / SANSKRIT ────────────────────────────────────────────────────
    {
        "word": "Jugaad (जुगाड़)",
        "romanized": "Jugaad",
        "language": "Hindi",
        "english_translation": "a hack or workaround",
        "back_translation": "a quick fix or improvised solution",
        "cultural_context": (
            "Jugaad is a frugal innovation philosophy — the art of creating ingenious, "
            "low-cost solutions with limited resources. It embodies the Indian spirit of "
            "creative problem-solving under constraints and has influenced global innovation theory."
        ),
        "category": "Philosophy",
        "script": "जुगाड़",
    },
    {
        "word": "Maya (माया)",
        "romanized": "Maya",
        "language": "Hindi",
        "english_translation": "illusion",
        "back_translation": "illusion or deception",
        "cultural_context": (
            "Maya simultaneously means cosmic illusion (Vedantic philosophy), "
            "deep emotional attachment/love, and magical enchantment. A single English "
            "word 'illusion' collapses three distinct philosophical and emotional dimensions."
        ),
        "category": "Philosophy",
        "script": "माया",
    },
    {
        "word": "Dharma (धर्म)",
        "romanized": "Dharma",
        "language": "Hindi",
        "english_translation": "religion or duty",
        "back_translation": "religious duty or moral law",
        "cultural_context": (
            "Dharma encompasses cosmic order, righteous living, social duty, moral law, "
            "and one's inherent nature all at once. It is the foundational organizing "
            "principle of Hindu, Buddhist, and Jain worldviews — untranslatable in full."
        ),
        "category": "Philosophy",
        "script": "धर्म",
    },
    {
        "word": "Moksha (मोक्ष)",
        "romanized": "Moksha",
        "language": "Hindi",
        "english_translation": "liberation or salvation",
        "back_translation": "spiritual liberation from the cycle of rebirth",
        "cultural_context": (
            "Moksha is the ultimate spiritual goal in Hinduism — liberation from the endless "
            "cycle of birth, death, and rebirth (samsara). It transcends Western concepts "
            "of heaven or salvation by implying dissolution of the individual self."
        ),
        "category": "Philosophy",
        "script": "मोक्ष",
    },
    {
        "word": "Karma (कर्म)",
        "romanized": "Karma",
        "language": "Hindi",
        "english_translation": "fate or destiny",
        "back_translation": "what goes around comes around",
        "cultural_context": (
            "Karma is the law of cause and effect across multiple lifetimes — not mere luck "
            "or instant retribution as Western pop-culture implies. It encompasses intentional "
            "action, its metaphysical consequences, and the accumulated moral weight of lives."
        ),
        "category": "Philosophy",
        "script": "कर्म",
    },
    {
        "word": "Prana (प्राण)",
        "romanized": "Prana",
        "language": "Hindi",
        "english_translation": "breath or life force",
        "back_translation": "vital energy or breath",
        "cultural_context": (
            "Prana is the vital cosmic energy that animates all living beings — far beyond "
            "mere breathing. It flows through subtle energy channels (nadis), is cultivated "
            "through pranayama, and connects individual life to universal consciousness."
        ),
        "category": "Philosophy",
        "script": "प्राण",
    },
    {
        "word": "Seva (सेवा)",
        "romanized": "Seva",
        "language": "Hindi",
        "english_translation": "service",
        "back_translation": "voluntary community service",
        "cultural_context": (
            "Seva is selfless service performed as a spiritual act without expectation of reward. "
            "It is a devotional practice in Sikhism, Hinduism, and Jainism — the act itself "
            "is considered divine worship, transforming ordinary work into sacred duty."
        ),
        "category": "Relationships",
        "script": "सेवा",
    },
    {
        "word": "Ahimsa (अहिंसा)",
        "romanized": "Ahimsa",
        "language": "Hindi",
        "english_translation": "non-violence",
        "back_translation": "the principle of not causing harm",
        "cultural_context": (
            "Ahimsa is an ancient ethical principle of causing no harm — physically, verbally, "
            "or mentally — to any living being. It is the foundation of Jain philosophy, "
            "shaped Gandhi's resistance movement, and extends to thoughts and intentions."
        ),
        "category": "Philosophy",
        "script": "अहिंसा",
    },
    {
        "word": "Rasa (रस)",
        "romanized": "Rasa",
        "language": "Sanskrit",
        "english_translation": "juice or essence",
        "back_translation": "emotional essence or flavor",
        "cultural_context": (
            "Rasa is the aesthetic theory of emotional essence in Indian classical arts. "
            "The 9 rasas (Navarasa) — from love to terror to peace — are the emotional "
            "flavors an audience tastes through art. It is the complete science of human emotion."
        ),
        "category": "Art & Music",
        "script": "रस",
    },
    {
        "word": "Atman (आत्मन्)",
        "romanized": "Atman",
        "language": "Sanskrit",
        "english_translation": "soul or self",
        "back_translation": "the individual soul or inner self",
        "cultural_context": (
            "Atman is the eternal, unchanging soul — the true self beneath ego and identity. "
            "In Advaita Vedanta, Atman is identical to Brahman (universal consciousness). "
            "It fundamentally differs from Western concepts of soul tied to a personal God."
        ),
        "category": "Philosophy",
        "script": "आत्मन्",
    },
    {
        "word": "Jugalbandi (जुगलबंदी)",
        "romanized": "Jugalbandi",
        "language": "Hindi",
        "english_translation": "duet",
        "back_translation": "a musical duet or paired performance",
        "cultural_context": (
            "Jugalbandi is a spontaneous musical conversation between two masters — an "
            "improvised call-and-response that escalates in complexity and speed. It is "
            "simultaneously a duel, a dialogue, and a dance of mutual creative respect."
        ),
        "category": "Art & Music",
        "script": "जुगलबंदी",
    },
    {
        "word": "Raag (राग)",
        "romanized": "Raag",
        "language": "Hindi",
        "english_translation": "melody or musical mode",
        "back_translation": "a classical Indian musical scale",
        "cultural_context": (
            "A raag is not a scale but a living melodic personality — each raag evokes a "
            "specific emotion, is associated with a time of day, season, and even deity. "
            "Playing the wrong raag at the wrong time is considered inauspicious."
        ),
        "category": "Art & Music",
        "script": "राग",
    },
    {
        "word": "Nazar (नज़र)",
        "romanized": "Nazar",
        "language": "Hindi/Urdu",
        "english_translation": "evil eye or gaze",
        "back_translation": "a harmful gaze or the evil eye",
        "cultural_context": (
            "Nazar is the belief that envious or admiring gazes can cause misfortune. "
            "Protective rituals (nazar battu, black dots on babies) are common across "
            "India, the Middle East, and Mediterranean cultures. It is a lived social reality."
        ),
        "category": "Rituals",
        "script": "नज़र",
    },
    {
        "word": "Izzat (इज़्ज़त)",
        "romanized": "Izzat",
        "language": "Hindi/Urdu",
        "english_translation": "honor or respect",
        "back_translation": "personal honor or social reputation",
        "cultural_context": (
            "Izzat is social honor deeply tied to family and community standing — "
            "its loss is catastrophic and can affect marriage prospects, business, "
            "and social participation across generations. It is a collective, not individual, asset."
        ),
        "category": "Relationships",
        "script": "इज़्ज़त",
    },
    {
        "word": "Karuna (करुणा)",
        "romanized": "Karuna",
        "language": "Sanskrit",
        "english_translation": "compassion",
        "back_translation": "deep compassion or mercy",
        "cultural_context": (
            "Karuna is one of the four divine qualities in Buddhism — the active wish "
            "to relieve suffering in all beings. It differs from pity (which implies "
            "superiority) and sympathy (which is passive). It motivates Bodhisattvas."
        ),
        "category": "Emotions",
        "script": "करुणा",
    },

    # ─── TAMIL ───────────────────────────────────────────────────────────────
    {
        "word": "Paavam (பாவம்)",
        "romanized": "Paavam",
        "language": "Tamil",
        "english_translation": "sin or poor thing",
        "back_translation": "something sinful or pitiful",
        "cultural_context": (
            "Paavam is an exclamation of tender compassion — 'poor thing!' — that has "
            "nothing to do with sin in everyday speech. Used to express sympathy for "
            "suffering, it demonstrates how the same word carries opposite registers."
        ),
        "category": "Emotions",
        "script": "பாவம்",
    },
    {
        "word": "Anbu (அன்பு)",
        "romanized": "Anbu",
        "language": "Tamil",
        "english_translation": "love",
        "back_translation": "affection or love",
        "cultural_context": (
            "Anbu is pure, unconditional, selfless love — distinct from romantic love "
            "(kaadhal) or familial affection. It is the philosophical ideal of love "
            "in Tamil Sangam literature and Thirukkural, closer to agape than eros."
        ),
        "category": "Emotions",
        "script": "அன்பு",
    },
    {
        "word": "Kalyanam (கல்யாணம்)",
        "romanized": "Kalyanam",
        "language": "Tamil",
        "english_translation": "marriage or wedding",
        "back_translation": "a wedding ceremony",
        "cultural_context": (
            "Kalyanam means 'auspicious event' — a marriage is just the most prominent "
            "example. The word itself carries sacred blessedness. Tamil wedding rituals "
            "lasting days are embedded in this concept of cosmic auspiciousness."
        ),
        "category": "Rituals",
        "script": "கல்யாணம்",
    },
    {
        "word": "Nanbargal (நண்பர்கள்)",
        "romanized": "Nanbargal",
        "language": "Tamil",
        "english_translation": "friends",
        "back_translation": "close friends or companions",
        "cultural_context": (
            "Nanbargal (plural of nanban/nanbi) captures the Tamil concept of friendship "
            "as a moral bond of loyalty. Tamil Sangam literature has an entire genre "
            "(Akam poetry) dedicated to friendship's emotional and social dimensions."
        ),
        "category": "Relationships",
        "script": "நண்பர்கள்",
    },
    {
        "word": "Thiruvizha (திருவிழா)",
        "romanized": "Thiruvizha",
        "language": "Tamil",
        "english_translation": "festival or celebration",
        "back_translation": "a religious festival or public celebration",
        "cultural_context": (
            "Thiruvizha literally means 'sacred event' — festivals that unite community, "
            "deity, and nature in a shared sacred space. They are not entertainment but "
            "cosmic renewal rituals that reorder the world through collective participation."
        ),
        "category": "Rituals",
        "script": "திருவிழா",
    },

    # ─── TELUGU ──────────────────────────────────────────────────────────────
    {
        "word": "Bava (బావ)",
        "romanized": "Bava",
        "language": "Telugu",
        "english_translation": "brother-in-law",
        "back_translation": "husband's brother or wife's brother",
        "cultural_context": (
            "Bava is a term of kinship but also a playful term of endearment that implies "
            "a preferential marriage relationship. In Telugu culture, cross-cousin and "
            "uncle-niece marriages are traditional, making 'bava' carry romantic potential."
        ),
        "category": "Relationships",
        "script": "బావ",
    },
    {
        "word": "Andham (అందం)",
        "romanized": "Andham",
        "language": "Telugu",
        "english_translation": "beauty",
        "back_translation": "physical beauty or attractiveness",
        "cultural_context": (
            "Andham encompasses beauty of form, character, and cosmic aesthetic — not "
            "merely physical appearance. Telugu classical poetry (Prabandha) uses andham "
            "to describe the beauty of nature, poetry itself, and divine manifestation."
        ),
        "category": "Art & Music",
        "script": "అందం",
    },
    {
        "word": "Manchi (మంచి)",
        "romanized": "Manchi",
        "language": "Telugu",
        "english_translation": "good",
        "back_translation": "good or nice",
        "cultural_context": (
            "Manchi is the all-purpose Telugu word for goodness — encompassing moral virtue, "
            "quality, physical health, and social approval simultaneously. 'Manchi manishi' "
            "(good person) is the highest social compliment, indicating character over status."
        ),
        "category": "Emotions",
        "script": "మంచి",
    },

    # ─── BENGALI ─────────────────────────────────────────────────────────────
    {
        "word": "Adda (আড্ডা)",
        "romanized": "Adda",
        "language": "Bengali",
        "english_translation": "idle chat or hangout",
        "back_translation": "casual conversation or a social gathering",
        "cultural_context": (
            "Adda is the Bengali institution of leisurely, intellectually stimulating "
            "conversation among friends — a cultural practice that produced Rabindranath Tagore, "
            "Satyajit Ray, and the Bengal Renaissance. It is not idle; it is civilizational."
        ),
        "category": "Relationships",
        "script": "আড্ডা",
    },
    {
        "word": "Bhalobasha (ভালোবাসা)",
        "romanized": "Bhalobasha",
        "language": "Bengali",
        "english_translation": "love",
        "back_translation": "love or deep affection",
        "cultural_context": (
            "Bhalobasha (literally 'feeling good') is love in all its dimensions — "
            "romantic, familial, divine. It permeates Bengali literature, Tagore's "
            "poetry, and Baul music as the primary cosmic and human force."
        ),
        "category": "Emotions",
        "script": "ভালোবাসা",
    },
    {
        "word": "Amar Sonar Bangla",
        "romanized": "Amar Sonar Bangla",
        "language": "Bengali",
        "english_translation": "My Golden Bengal",
        "back_translation": "My beloved golden homeland of Bengal",
        "cultural_context": (
            "More than a phrase — it is Tagore's poem and Bangladesh's national anthem. "
            "'Sonar' (golden) carries layers of nostalgia, beauty, abundance, and sacred "
            "homeland longing that no translation of 'golden' in any language can fully convey."
        ),
        "category": "Emotions",
        "script": "আমার সোনার বাংলা",
    },

    # ─── MARATHI ─────────────────────────────────────────────────────────────
    {
        "word": "Wari (वारी)",
        "romanized": "Wari",
        "language": "Marathi",
        "english_translation": "pilgrimage",
        "back_translation": "a religious pilgrimage journey",
        "cultural_context": (
            "Wari is the annual pilgrimage to Pandharpur — hundreds of thousands walking "
            "together singing abhangas (devotional songs). It is a moving city of faith, "
            "a social leveler across caste, and a living philosophy of devotion (bhakti)."
        ),
        "category": "Rituals",
        "script": "वारी",
    },
    {
        "word": "Aabhaal (आभाळ)",
        "romanized": "Aabhaal",
        "language": "Marathi",
        "english_translation": "sky",
        "back_translation": "the sky or heavens",
        "cultural_context": (
            "Aabhaal is not just sky — in Marathi poetry and folk songs it is the "
            "infinite, the protective canopy, the witness of human emotion. 'Aabhaalat "
            "pakshi' (bird in the sky) carries layers of freedom and divine witness."
        ),
        "category": "Emotions",
        "script": "आभाळ",
    },

    # ─── KANNADA ─────────────────────────────────────────────────────────────
    {
        "word": "Naadu (ನಾಡು)",
        "romanized": "Naadu",
        "language": "Kannada",
        "english_translation": "country or region",
        "back_translation": "homeland or native land",
        "cultural_context": (
            "Naadu is homeland — emotionally, culturally, and linguistically. "
            "'Naada nudi' (language of the land) is the Kannada state motto. It "
            "encodes identity, belonging, and the sacred connection to ancestral territory."
        ),
        "category": "Philosophy",
        "script": "ನಾಡು",
    },
    {
        "word": "Hosa Belaku (ಹೊಸ ಬೆಳಕು)",
        "romanized": "Hosa Belaku",
        "language": "Kannada",
        "english_translation": "new light",
        "back_translation": "a new dawn or fresh light",
        "cultural_context": (
            "Hosa Belaku (New Light) is a phrase embodying the Kannada literary renaissance — "
            "the Navya movement that brought modernism to Kannada literature. It captures "
            "cultural renewal, intellectual awakening, and the promise of enlightenment."
        ),
        "category": "Philosophy",
        "script": "ಹೊಸ ಬೆಳಕು",
    },

    # ─── MALAYALAM ───────────────────────────────────────────────────────────
    {
        "word": "Neypaayasam (നെയ്പായസം)",
        "romanized": "Neypaayasam",
        "language": "Malayalam",
        "english_translation": "rice pudding with ghee",
        "back_translation": "sweet rice porridge made with clarified butter",
        "cultural_context": (
            "Neypaayasam is the sacred prasadam (divine offering) of Ambalappuzha "
            "temple — it carries divine significance as an offering made by Lord Krishna "
            "himself in legend. It is simultaneously food, ritual, and divine grace."
        ),
        "category": "Food & Ritual",
        "script": "നെയ്പായസം",
    },
    {
        "word": "Onam (ഓണം)",
        "romanized": "Onam",
        "language": "Malayalam",
        "english_translation": "harvest festival",
        "back_translation": "the Kerala harvest festival",
        "cultural_context": (
            "Onam is the celebration of the mythical King Mahabali's annual return — "
            "a utopian memory of a golden age of equality where there was no poverty "
            "or discrimination. It is simultaneously harvest, nostalgia, and political ideal."
        ),
        "category": "Rituals",
        "script": "ഓണം",
    },

    # ─── PUNJABI ─────────────────────────────────────────────────────────────
    {
        "word": "Chardi Kala (ਚੜ੍ਹਦੀ ਕਲਾ)",
        "romanized": "Chardi Kala",
        "language": "Punjabi",
        "english_translation": "positive spirit or rising energy",
        "back_translation": "an ever-rising, optimistic spirit",
        "cultural_context": (
            "Chardi Kala is the Sikh spiritual principle of maintaining an eternally "
            "optimistic, buoyant spirit regardless of circumstances. It is not mere "
            "positivity but a disciplined spiritual practice of joyful resilience."
        ),
        "category": "Philosophy",
        "script": "ਚੜ੍ਹਦੀ ਕਲਾ",
    },
    {
        "word": "Langar (ਲੰਗਰ)",
        "romanized": "Langar",
        "language": "Punjabi",
        "english_translation": "community kitchen or free meal",
        "back_translation": "a free communal meal served at a Sikh temple",
        "cultural_context": (
            "Langar is the Sikh institution of free communal dining open to all — "
            "regardless of religion, caste, or status. All sit on the floor as equals. "
            "It is a radical political statement of equality embodied as daily practice."
        ),
        "category": "Rituals",
        "script": "ਲੰਗਰ",
    },
    {
        "word": "Waheguru (ਵਾਹਿਗੁਰੂ)",
        "romanized": "Waheguru",
        "language": "Punjabi",
        "english_translation": "Wonderful Lord or God",
        "back_translation": "the wondrous enlightener, God",
        "cultural_context": (
            "Waheguru is the primary name for God in Sikhism — 'Waho' (wonderful) + 'Guru' "
            "(enlightener). It is not a name but an exclamation of ecstatic awe at the "
            "divine mystery. Chanting it is itself a spiritual practice (naam simran)."
        ),
        "category": "Philosophy",
        "script": "ਵਾਹਿਗੁਰੂ",
    },

    # ─── URDU ────────────────────────────────────────────────────────────────
    {
        "word": "Gham (غم)",
        "romanized": "Gham",
        "language": "Urdu",
        "english_translation": "sorrow or grief",
        "back_translation": "sadness or deep sorrow",
        "cultural_context": (
            "Gham in Urdu poetry (shayari) is not merely sadness — it is a refined, "
            "cultivated emotional state that produces poetry, music, and longing. "
            "Poets cherish gham; it is the creative suffering that births beauty."
        ),
        "category": "Emotions",
        "script": "غم",
    },
    {
        "word": "Ishq (عشق)",
        "romanized": "Ishq",
        "language": "Urdu",
        "english_translation": "love or passion",
        "back_translation": "intense love or passionate longing",
        "cultural_context": (
            "Ishq is the consuming, all-obliterating divine and human love of Sufi poetry — "
            "the love that burns away the self to reveal the divine. It encompasses madness, "
            "ecstasy, and spiritual annihilation. 'Love' is a pale shadow of ishq."
        ),
        "category": "Emotions",
        "script": "عشق",
    },
    {
        "word": "Waqt (وقت)",
        "romanized": "Waqt",
        "language": "Urdu",
        "english_translation": "time",
        "back_translation": "time or the right moment",
        "cultural_context": (
            "Waqt in Urdu means not just clock-time but the appointed hour, the cosmic "
            "moment of fate. 'Waqt aane par' (when the time comes) carries a fatalistic "
            "acceptance of divine timing that 'time' in English entirely misses."
        ),
        "category": "Philosophy",
        "script": "وقت",
    },
    {
        "word": "Mehfil (محفل)",
        "romanized": "Mehfil",
        "language": "Urdu",
        "english_translation": "gathering or party",
        "back_translation": "a social gathering or musical assembly",
        "cultural_context": (
            "Mehfil is an intimate gathering centered on music, poetry, and conversation — "
            "a sacred social space where art is created collectively. Ghazal and qawwali "
            "are mehfil forms; the audience's emotional responses (wah wah!) complete the art."
        ),
        "category": "Art & Music",
        "script": "محفل",
    },

    # ─── ECOLOGICAL & SEASONAL WISDOM ───────────────────────────────────────
    {
        "word": "Mungaru (ಮುಂಗಾರು)",
        "romanized": "Mungaru",
        "language": "Kannada",
        "english_translation": "early rainy season",
        "back_translation": "start of the rain period",
        "cultural_context": (
            "Mungaru is the life-giving Southwest monsoon awakening Karnataka's red soil, "
            "Malnad forest canopies, and traditional sowing calendars. Flattening it to "
            "'early rainy season' erases agro-forestry timing and ecological memory."
        ),
        "category": "Ecological & Seasonal Wisdom",
        "script": "ಮುಂಗಾರು",
    },
    {
        "word": "Sawan (सावन)",
        "romanized": "Sawan",
        "language": "Hindi",
        "english_translation": "rainy month",
        "back_translation": "wet summer month",
        "cultural_context": (
            "Sawan (Shravana) is the emerald peak monsoon month uniting swollen rivers, "
            "paddy transplanting, folk songs, and communal gratitude for Earth's renewal — "
            "far richer than a calendar rainfall label."
        ),
        "category": "Ecological & Seasonal Wisdom",
        "script": "सावन",
    },
    {
        "word": "Vasudhaiva Kutumbakam (वसुधैव कुटुम्बकम्)",
        "romanized": "Vasudhaiva Kutumbakam",
        "language": "Hindi",
        "english_translation": "the world is one family",
        "back_translation": "global interconnected community",
        "cultural_context": (
            "From the Maha Upanishad: Earth ('vasudha') itself — including rivers, forests, "
            "and all creatures — forms one interdependent household deserving ecological "
            "kinship and shared stewardship, beyond geopolitical globalization."
        ),
        "category": "Ecological & Seasonal Wisdom",
        "script": "वसुधैव कुटुम्बकम्",
    },
    {
        "word": "Panchamahabhuta (पंचमहाभूत)",
        "romanized": "Panchamahabhuta",
        "language": "Marathi",
        "english_translation": "five elements",
        "back_translation": "basic types of physical matter",
        "cultural_context": (
            "Panchamahabhuta frames earth, water, fire, air, and space as interconnected "
            "living matrices uniting human health with biosphere stewardship — teaching "
            "that harming the environment harms our own bodies."
        ),
        "category": "Ecological & Seasonal Wisdom",
        "script": "पंचमहाभूत",
    },

    # ─── CONTROL WORDS (well-translated, should score LOW distortion) ─────────
    {
        "word": "Computer",
        "romanized": "Computer",
        "language": "English (Control)",
        "english_translation": "an electronic device for processing data",
        "back_translation": "a machine that processes information electronically",
        "cultural_context": (
            "Control word: 'computer' is a modern technical term with no deep cultural "
            "layering. Both embedding spaces should align closely, resulting in low distortion."
        ),
        "category": "Control",
        "script": "Computer",
    },
    {
        "word": "Water",
        "romanized": "Water",
        "language": "English (Control)",
        "english_translation": "a clear liquid essential for life",
        "back_translation": "a transparent, odorless liquid necessary for survival",
        "cultural_context": (
            "Control word: 'water' is a universal concrete noun. Embedding models should "
            "handle this with high similarity — serving as a baseline for distortion scoring."
        ),
        "category": "Control",
        "script": "Water",
    },
]


def get_words_by_language(language: str) -> list:
    return [w for w in INDIAN_CULTURAL_WORDS if w["language"] == language]


def get_words_by_category(category: str) -> list:
    return [w for w in INDIAN_CULTURAL_WORDS if w["category"] == category]


def get_all_languages() -> list:
    return sorted(set(w["language"] for w in INDIAN_CULTURAL_WORDS))


def get_all_categories() -> list:
    return sorted(set(w["category"] for w in INDIAN_CULTURAL_WORDS))
