"""
Deterministic Chaldean Numerology Engine.

All letter values, compound numbers, Psychic (Moolank) and Destiny (Bhagyank)
calculations, planetary compatibility, and name-tuning candidate math happen here
in plain Python so the LLM never guesses arithmetic.
"""

from __future__ import annotations

from datetime import datetime
import re
from typing import Any

# Authentic Chaldean alphabet mapping (1-8 only; 9 is sacred and unassigned to letters).
CHALDEAN_MAP: dict[str, int] = {
    "A": 1, "I": 1, "J": 1, "Q": 1, "Y": 1,
    "B": 2, "K": 2, "R": 2,
    "C": 3, "G": 3, "L": 3, "S": 3,
    "D": 4, "M": 4, "T": 4,
    "E": 5, "H": 5, "N": 5, "X": 5,
    "U": 6, "V": 6, "W": 6,
    "O": 7, "Z": 7,
    "F": 8, "P": 8,
}

VOWELS = set("AEIOU")

PLANETARY_RULERS: dict[int, dict[str, Any]] = {
    1: {
        "planet": "Sun (Surya)",
        "archetype": "The Sovereign Pioneer",
        "traits": "Leadership, originality, willpower, visibility, self-reliance",
        "lucky_days": "Sunday, Monday",
        "colors": "Gold, Warm Yellow, Saffron, Copper",
        "friends": [1, 2, 3, 5, 9],
        "neutral": [4, 7],
        "challenging": [6, 8],
    },
    2: {
        "planet": "Moon (Chandra)",
        "archetype": "The Intuitive Diplomat",
        "traits": "Empathy, imagination, adaptability, public rapport, emotional depth",
        "lucky_days": "Monday, Friday",
        "colors": "Pearl White, Cream, Pale Green, Silver",
        "friends": [1, 2, 3, 5],
        "neutral": [6, 7, 9],
        "challenging": [4, 8],
    },
    3: {
        "planet": "Jupiter (Guru)",
        "archetype": "The Wise Teacher",
        "traits": "Expansion, wisdom, counsel, optimism, structured growth, ethics",
        "lucky_days": "Thursday, Tuesday",
        "colors": "Saffron Yellow, Violet, Royal Purple",
        "friends": [1, 2, 3, 5, 9],
        "neutral": [4, 7, 8],
        "challenging": [6],
    },
    4: {
        "planet": "Rahu / Uranus",
        "archetype": "The Unconventional Architect",
        "traits": "Innovation, disruption, systems thinking, sudden breakthroughs, grit",
        "lucky_days": "Saturday, Sunday",
        "colors": "Electric Blue, Smoky Grey, Teal",
        "friends": [1, 5, 6, 7, 8],
        "neutral": [3],
        "challenging": [2, 4, 9],
    },
    5: {
        "planet": "Mercury (Budha)",
        "archetype": "The Versatile Communicator",
        "traits": "Commerce, wit, media, networking, speed, travel, adaptability",
        "lucky_days": "Wednesday, Friday",
        "colors": "Emerald Green, Light Grey, Crisp White",
        "friends": [1, 3, 5, 6],
        "neutral": [4, 7, 8, 9],
        "challenging": [2],
    },
    6: {
        "planet": "Venus (Shukra)",
        "archetype": "The Magnetic Harmonizer",
        "traits": "Beauty, luxury, hospitality, devotion, artistic attraction, comfort",
        "lucky_days": "Friday, Wednesday",
        "colors": "Sky Blue, Rose Pink, Ivory White",
        "friends": [4, 5, 6, 7, 8],
        "neutral": [3, 9],
        "challenging": [1, 2],
    },
    7: {
        "planet": "Ketu / Neptune",
        "archetype": "The Mystic Seeker",
        "traits": "Research, spirituality, depth, analytical intuition, niche mastery",
        "lucky_days": "Monday, Thursday",
        "colors": "Seafoam Green, Pale Yellow, Indigo",
        "friends": [1, 2, 4, 5, 6],
        "neutral": [3, 7, 8, 9],
        "challenging": [],
    },
    8: {
        "planet": "Saturn (Shani)",
        "archetype": "The Karmic Builder",
        "traits": "Endurance, justice, authority, large-scale enterprise, delayed mastery",
        "lucky_days": "Saturday, Wednesday",
        "colors": "Deep Navy, Charcoal, Dark Violet",
        "friends": [4, 5, 6, 7],
        "neutral": [3, 8],
        "challenging": [1, 2, 9],
    },
    9: {
        "planet": "Mars (Mangal)",
        "archetype": "The Courageous Humanitarian",
        "traits": "Courage, protection, completion, passion, philanthropy, decisive action",
        "lucky_days": "Tuesday, Thursday",
        "colors": "Crimson, Coral Red, Terracotta",
        "friends": [1, 2, 3, 5, 9],
        "neutral": [6, 7],
        "challenging": [4, 8],
    },
}

# Traditional Chaldean compound meanings (key double-digit vibrations).
COMPOUND_MEANINGS: dict[int, tuple[str, str, str]] = {
    10: ("Wheel of Fortune", "favorable", "Honor, self-confidence, cyclical rise and public recognition."),
    11: ("The Lion Muzzled", "cautionary", "Hidden tests and inner tension; requires patience and discerning alliances."),
    12: ("The Sacrifice", "cautionary", "Carrying others' burdens or anxiety; calls for clear personal boundaries."),
    13: ("Transformation & Power", "mixed", "Sudden shifts and rebirth; immense creative power when grounded ethically."),
    14: ("Movement & Media", "favorable", "Magnetism with crowds, travel, commerce, and communication; guard against haste."),
    15: ("The Magician", "favorable", "Charisma, eloquence, persuasive gifts, and material attraction."),
    16: ("The Shattered Citadel", "cautionary", "Ego tests and sudden reversals; humility and steady planning protect success."),
    17: ("Star of the Magi", "favorable", "Spiritual protection, lasting reputation, and rising above early obstacles."),
    18: ("Spiritual-Material Conflict", "cautionary", "Friction between ambition and inner peace; avoid bitter rivalries."),
    19: ("Prince of Heaven", "favorable", "Triumph, radiance, honor, and support from influential people."),
    20: ("The Awakening", "mixed", "Calling to a higher purpose; delays clear once intention aligns with service."),
    21: ("Crown of the Magi", "favorable", "Victory after effort, elevation, broad influence, and auspicious advancement."),
    22: ("Illusion & Blindness", "cautionary", "Over-idealism or misjudging motives; verify contracts and details carefully."),
    23: ("Royal Star of the Lion", "favorable", "Protection, brilliance, aid from superiors, and strong creative/career luck."),
    24: ("Love, Money & Harmony", "favorable", "Warmth, loyal support, financial ease, and creative/relational grace."),
    25: ("Strength Through Experience", "favorable", "Wisdom forged by observation; thriving especially in the second half of life."),
    26: ("Partnerships Caution", "cautionary", "Financial or partnership pitfalls if trusting blindly; keep independent control."),
    27: ("The Sceptre", "favorable", "Authority, commanding intellect, and creative rewards through discipline."),
    28: ("Trusting Contradictions", "cautionary", "Repeated restarts through misplaced trust; pair optimism with due diligence."),
    29: ("Grace Under Test", "cautionary", "Emotional/spiritual trials that build deep resilience once illusions fall away."),
    30: ("The Contemplative Mind", "mixed", "Deep focus and mental independence; thrive in specialized or advisory work."),
    31: ("The Scholar", "mixed", "Original, solitary intellect; cultivate warmth and collaboration to avoid isolation."),
    32: ("Magical Communication", "favorable", "Mass appeal, persuasive voice, travel, and harmony when sticking to conviction."),
    33: ("Compassionate Fortune", "favorable", "Nurturing abundance, creative magnetism, and uplifting influence (same root as 24)."),
    35: ("Karmic Responsibility", "cautionary", "Heavy workload or partnership friction; clarity in agreements is essential."),
    36: ("Expansive Ideals", "favorable", "Broad vision, humanitarian drive, and success through bold creative action."),
    37: ("Royal Partnerships", "favorable", "Good friendships, fortunate alliances, romance, and dignified magnetism."),
    38: ("Hidden Resistance", "cautionary", "Sensitive intuition facing external tests; avoid unclear commitments."),
    41: ("Dynamic Influence", "favorable", "Active leadership, sharp wit, and commercial agility."),
    42: ("Harmonious Service", "favorable", "Balanced domestic and financial rhythm with steady goodwill."),
    43: ("Revolutionary Insight", "cautionary", "Intense upheavals before mastery; channel restless energy into research."),
    44: ("Double Saturn Test", "cautionary", "Heavy material burdens; requires patient structure and transparent dealings."),
    45: ("The Humanitarian Leader", "favorable", "Strong willpower, social impact, and decisive execution."),
    46: ("Crown of Victory", "favorable", "Steady climb to recognition, wisdom, and leadership."),
    50: ("Magnetic Expression", "favorable", "High adaptability, media reach, and versatile intellect."),
    51: ("The Warrior Star", "favorable", "Rapid rise, fearless initiative, and commanding presence."),
    52: ("Philosophical Insight", "mixed", "Sharp intuition paired with sudden change; stay anchored in routine."),
}

FAVORABLE_COMPOUNDS = {
    10, 14, 15, 17, 19, 21, 23, 24, 25, 27, 32, 33, 36, 37, 41, 42, 45, 46, 50, 51,
    55, 59, 60, 64, 65, 69, 73,
}
CAUTIONARY_COMPOUNDS = {11, 12, 16, 18, 22, 26, 28, 29, 35, 38, 43, 44, 48}


def reduce_number(n: int) -> int:
    """Reduce any positive integer to a single Chaldean root digit (1-9)."""
    n = abs(int(n))
    if n == 0:
        return 0
    while n > 9:
        n = sum(int(d) for d in str(n))
    return n


def describe_compound(compound: int, root: int) -> dict[str, str]:
    """Return title, tone, and meaning for a compound number."""
    if compound in COMPOUND_MEANINGS:
        title, tone, meaning = COMPOUND_MEANINGS[compound]
    elif compound in FAVORABLE_COMPOUNDS:
        title = f"Harmonic Compound {compound}/{root}"
        tone = "favorable"
        meaning = (
            f"Combines its higher octave digits into root {root} "
            f"({PLANETARY_RULERS[root]['planet']}), supporting constructive momentum."
        )
    elif compound in CAUTIONARY_COMPOUNDS:
        title = f"Karmic Test {compound}/{root}"
        tone = "cautionary"
        meaning = (
            f"Carries heightened sensitivity around root {root} "
            f"({PLANETARY_RULERS[root]['planet']}); mindfulness and clear structure help."
        )
    else:
        if root in PLANETARY_RULERS:
            ruler = PLANETARY_RULERS[root]
            title = f"Compound {compound}/{root} ({ruler['planet'].split(' ')[0]})"
            tone = "neutral"
            meaning = f"Channels the qualities of {ruler['planet']}: {ruler['traits']}."
        else:
            title = f"Compound {compound}"
            tone = "neutral"
            meaning = "Zero/unassigned vibration."
    return {"title": title, "tone": tone, "meaning": meaning}


def calculate_name_vibration(text: str) -> dict[str, Any]:
    """Calculate Chaldean compound, root, vowel soul, consonant persona, and breakdown."""
    cleaned = re.sub(r"[^A-Za-z0-9\s]", "", text or "").strip()
    words = [w for w in cleaned.split() if w]

    total = 0
    vowel_total = 0
    consonant_total = 0
    word_breakdowns: list[dict[str, Any]] = []

    for word in words:
        letters_info = []
        word_sum = 0
        for ch in word.upper():
            if ch in CHALDEAN_MAP:
                val = CHALDEAN_MAP[ch]
                word_sum += val
                total += val
                if ch in VOWELS:
                    vowel_total += val
                else:
                    consonant_total += val
                letters_info.append(f"{ch}({val})")
            elif ch.isdigit():
                val = int(ch)
                word_sum += val
                total += val
                letters_info.append(f"{ch}({val})")
        word_root = reduce_number(word_sum)
        word_breakdowns.append({
            "word": word,
            "letters": " + ".join(letters_info),
            "compound": word_sum,
            "root": word_root,
            "compound_info": describe_compound(word_sum, word_root),
        })

    root = reduce_number(total)
    vowel_root = reduce_number(vowel_total)
    consonant_root = reduce_number(consonant_total)
    compound_info = describe_compound(total, root)

    first_word = word_breakdowns[0] if word_breakdowns else None

    return {
        "input": cleaned,
        "compound": total,
        "root": root,
        "planet": PLANETARY_RULERS.get(root, {}).get("planet", "Unassigned"),
        "compound_title": compound_info["title"],
        "compound_tone": compound_info["tone"],
        "compound_meaning": compound_info["meaning"],
        "soul_vowel_compound": vowel_total,
        "soul_vowel_root": vowel_root,
        "outer_consonant_compound": consonant_total,
        "outer_consonant_root": consonant_root,
        "first_name": first_word,
        "words": word_breakdowns,
    }


def parse_dob(dob_str: str) -> datetime | None:
    """Parse common date formats into a datetime object."""
    if not dob_str:
        return None
    raw = dob_str.strip()
    # Normalize ordinal suffixes like 14th -> 14
    raw = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", raw, flags=re.IGNORECASE)
    formats = [
        "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y",
        "%Y-%m-%d", "%Y/%m/%d",
        "%d %b %Y", "%d %B %Y",
        "%b %d %Y", "%B %d %Y",
        "%b %d, %Y", "%B %d, %Y",
        "%m/%d/%Y", "%m-%d-%Y",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return None


def calculate_birth_numbers(dob_str: str, target_year: int = 2026) -> dict[str, Any] | None:
    """Compute Psychic (Moolank), Destiny (Bhagyank), and Personal Year from DOB."""
    dt = parse_dob(dob_str)
    if dt is None:
        return None

    day = dt.day
    month = dt.month
    year = dt.year

    psychic_root = reduce_number(day)
    destiny_compound = sum(int(d) for d in f"{day:02d}{month:02d}{year:04d}")
    destiny_root = reduce_number(destiny_compound)

    personal_year_compound = sum(int(d) for d in f"{day:02d}{month:02d}{target_year:04d}")
    personal_year_root = reduce_number(personal_year_compound)

    return {
        "dob_formatted": dt.strftime("%d %b %Y"),
        "dob_iso": dt.strftime("%Y-%m-%d"),
        "day": day,
        "psychic_compound": day if day >= 10 else None,
        "psychic_root": psychic_root,
        "psychic_ruler": PLANETARY_RULERS[psychic_root],
        "destiny_compound": destiny_compound,
        "destiny_root": destiny_root,
        "destiny_ruler": PLANETARY_RULERS[destiny_root],
        "target_year": target_year,
        "personal_year_compound": personal_year_compound,
        "personal_year_root": personal_year_root,
        "personal_year_ruler": PLANETARY_RULERS[personal_year_root],
    }


def planetary_relation(num_a: int, num_b: int) -> str:
    """Return Friendly, Neutral, or Challenging relation between two root numbers (1-9)."""
    if num_a not in PLANETARY_RULERS or num_b not in PLANETARY_RULERS:
        return "Neutral"
    info = PLANETARY_RULERS[num_a]
    if num_b in info["friends"]:
        return "Friendly"
    if num_b in info["challenging"]:
        return "Challenging"
    return "Neutral"


def build_full_profile(name: str, dob_str: str = "", target_year: int = 2026) -> dict[str, Any]:
    """Assemble complete Chaldean chart for a person or entity."""
    name_data = calculate_name_vibration(name) if name.strip() else None
    birth_data = calculate_birth_numbers(dob_str, target_year=target_year) if dob_str.strip() else None

    harmonies: dict[str, str] = {}
    if name_data and birth_data and name_data["root"] > 0:
        nr = name_data["root"]
        pr = birth_data["psychic_root"]
        dr = birth_data["destiny_root"]
        harmonies["full_name_vs_psychic"] = planetary_relation(pr, nr)
        harmonies["full_name_vs_destiny"] = planetary_relation(dr, nr)
        if name_data["first_name"]:
            fnr = name_data["first_name"]["root"]
            harmonies["first_name_vs_psychic"] = planetary_relation(pr, fnr)
            harmonies["first_name_vs_destiny"] = planetary_relation(dr, fnr)
        harmonies["psychic_vs_destiny"] = planetary_relation(pr, dr)

    return {
        "name": name_data,
        "birth": birth_data,
        "harmonies": harmonies,
    }


def evaluate_synastry(profile_a: dict[str, Any], profile_b: dict[str, Any]) -> dict[str, Any]:
    """Compare two Chaldean charts (two people, or a founder + brand/company)."""
    checks: list[dict[str, str]] = []
    score_map = {"Friendly": 2, "Neutral": 1, "Challenging": 0}
    total_pts = 0
    max_pts = 0

    b_a = profile_a.get("birth")
    b_b = profile_b.get("birth")
    n_a = profile_a.get("name")
    n_b = profile_b.get("name")

    if b_a and b_b:
        rel_p = planetary_relation(b_a["psychic_root"], b_b["psychic_root"])
        rel_d = planetary_relation(b_a["destiny_root"], b_b["destiny_root"])
        checks.append({
            "pair": f"Psychic ({b_a['psychic_root']}) vs Psychic ({b_b['psychic_root']})",
            "relation": rel_p,
        })
        checks.append({
            "pair": f"Destiny ({b_a['destiny_root']}) vs Destiny ({b_b['destiny_root']})",
            "relation": rel_d,
        })
        total_pts += score_map[rel_p] + score_map[rel_d]
        max_pts += 4

    if b_a and n_b and n_b["root"] > 0:
        rel_np = planetary_relation(b_a["psychic_root"], n_b["root"])
        rel_nd = planetary_relation(b_a["destiny_root"], n_b["root"])
        checks.append({
            "pair": f"Person Psychic ({b_a['psychic_root']}) vs Partner/Brand Name ({n_b['compound']}/{n_b['root']})",
            "relation": rel_np,
        })
        checks.append({
            "pair": f"Person Destiny ({b_a['destiny_root']}) vs Partner/Brand Name ({n_b['compound']}/{n_b['root']})",
            "relation": rel_nd,
        })
        total_pts += score_map[rel_np] + score_map[rel_nd]
        max_pts += 4

    if n_a and n_b and n_a["root"] > 0 and n_b["root"] > 0:
        rel_nn = planetary_relation(n_a["root"], n_b["root"])
        checks.append({
            "pair": f"Name ({n_a['compound']}/{n_a['root']}) vs Name ({n_b['compound']}/{n_b['root']})",
            "relation": rel_nn,
        })
        total_pts += score_map[rel_nn]
        max_pts += 2

    pct = round((total_pts / max_pts) * 100) if max_pts > 0 else 50
    return {"checks": checks, "compatibility_percent": pct}


def _generate_spelling_variants(word: str) -> list[str]:
    """Generate realistic, pronounceable spelling tweaks for Chaldean name tuning."""
    variants: set[str] = set()
    w = word.strip()
    if len(w) < 2:
        return []

    lower = w.lower()

    # 1. Double an existing single letter (e.g., Shridhar -> Shriidhar, Shridharr, Shridhaar)
    for i, ch in enumerate(lower):
        if ch.isalpha():
            cand = lower[:i] + ch + lower[i:]
            variants.add(cand.title())

    # 2. Collapse a doubled letter (e.g., Siddharth -> Sidharth)
    for i in range(len(lower) - 1):
        if lower[i] == lower[i + 1]:
            cand = lower[:i] + lower[i + 1:]
            if len(cand) >= 2:
                variants.add(cand.title())

    # 3. Common phonetic / silent-letter Chaldean adjustments
    subs = [
        ("i", "ee"), ("ee", "i"), ("i", "y"), ("y", "i"),
        ("k", "c"), ("c", "k"), ("ph", "f"), ("f", "ph"),
        ("s", "z"), ("v", "w"), ("w", "v"), ("a", "aa"),
        ("u", "oo"), ("e", "a"), ("t", "th"), ("d", "dh"),
    ]
    for old, new in subs:
        idx = lower.find(old)
        if idx != -1:
            cand = lower[:idx] + new + lower[idx + len(old):]
            variants.add(cand.title())

    # 4. Append soft terminal letter ('a', 'h', 'e', 'y')
    for suffix in ("a", "h", "e", "y"):
        if not lower.endswith(suffix):
            variants.add((lower + suffix).title())

    variants.discard(w.title())
    variants.discard(w)
    return sorted(variants)


def generate_name_candidates(
    full_name: str,
    psychic_root: int | None = None,
    destiny_root: int | None = None,
    max_results: int = 4,
) -> list[dict[str, Any]]:
    """
    Produce deterministically verified Chaldean spelling candidates.

    Tunes the first name (or full single-word brand) while keeping any surname intact,
    and ranks candidates by planetary harmony + auspicious compound vibration.
    """
    parts = [p for p in (full_name or "").strip().split() if p]
    if not parts:
        return []

    first = parts[0]
    rest = " ".join(parts[1:])

    # Determine target roots
    if psychic_root and destiny_root:
        p_friends = set(PLANETARY_RULERS[psychic_root]["friends"])
        d_friends = set(PLANETARY_RULERS[destiny_root]["friends"])
        ideal_roots = p_friends & d_friends
        if not ideal_roots:
            ideal_roots = p_friends | d_friends
    elif psychic_root:
        ideal_roots = set(PLANETARY_RULERS[psychic_root]["friends"])
    elif destiny_root:
        ideal_roots = set(PLANETARY_RULERS[destiny_root]["friends"])
    else:
        ideal_roots = {1, 3, 5, 6}

    raw_variants = _generate_spelling_variants(first)
    scored: list[tuple[int, dict[str, Any]]] = []
    seen_compounds: set[tuple[int, int]] = set()

    candidate_strings = [f"{var_first} {rest}".strip() for var_first in raw_variants]
    if rest:
        for init in ("A.", "K.", "R.", "S.", "V.", "N."):
            candidate_strings.append(f"{first.title()} {init} {rest}")

    for candidate_full in candidate_strings:
        vib = calculate_name_vibration(candidate_full)
        comp = vib["compound"]
        root = vib["root"]
        first_vib = vib["first_name"]
        first_comp = first_vib["compound"] if first_vib else comp
        first_root = first_vib["root"] if first_vib else root

        if comp in CAUTIONARY_COMPOUNDS or first_comp in CAUTIONARY_COMPOUNDS:
            continue

        psychic_rel = planetary_relation(psychic_root, root) if psychic_root else "Harmonic"
        destiny_rel = planetary_relation(destiny_root, root) if destiny_root else "Harmonic"
        if psychic_rel == "Challenging" or destiny_rel == "Challenging":
            continue

        score = 0
        if root in ideal_roots:
            score += 40
        if first_root in ideal_roots:
            score += 20
        if comp in FAVORABLE_COMPOUNDS:
            score += 35
        if first_comp in FAVORABLE_COMPOUNDS:
            score += 15
        if psychic_rel == "Friendly":
            score += 15
        if destiny_rel == "Friendly":
            score += 15
        # Prefer minimal edit distance (closer to original length)
        score -= abs(len(candidate_full) - len(full_name.strip())) * 3

        if score < 35:
            continue

        key = (comp, first_comp)
        if key in seen_compounds and len(scored) >= max_results:
            continue
        seen_compounds.add(key)

        scored.append((
            score,
            {
                "candidate_name": candidate_full,
                "full_compound": comp,
                "full_root": root,
                "full_title": vib["compound_title"],
                "first_compound": first_comp,
                "first_root": first_root,
                "planet": vib["planet"],
                "psychic_match": psychic_rel,
                "destiny_match": destiny_rel,
                "score": score,
            },
        ))

    scored.sort(key=lambda item: (-item[0], len(item[1]["candidate_name"])))
    # Deduplicate while preserving diversity of compound numbers
    results: list[dict[str, Any]] = []
    used_names: set[str] = set()
    for _, item in scored:
        if item["candidate_name"] not in used_names:
            used_names.add(item["candidate_name"])
            results.append(item)
        if len(results) >= max_results:
            break
    return results
