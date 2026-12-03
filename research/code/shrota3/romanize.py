"""Devanagari -> natural Romanized Nepali (rule-based, context-free per word, ~1 µs/char, streaming-safe).

Not IAST: it writes Nepali the way Nepali speakers read/type it (``नेपाली`` -> ``nepali``, ``राम्रो`` -> ``ramro``,
``गर्छ`` -> ``garchha`` / ``garxa``).  Handles
  * word-final schwa deletion (``घर`` -> ``ghar``) while keeping it after conjuncts (``हुन्छ`` -> ``hunchha``) and in
    monosyllables (``म`` -> ``ma``, ``छ`` -> ``chha``),
  * halanta / conjuncts (``क्ष``, ``ज्ञ``, ``त्र``, ``श्र``, nasal+stop clusters ``पञ्च`` -> ``pancha``),
  * anusvara / chandrabindu nasalisation (``संसार`` -> ``sansar``, ``सम्बन्ध`` -> ``sambandha``, ``हुँ`` -> ``hun``),
  * Devanagari digits -> ASCII digits, danda -> ``.``,
  * English loan-words written in Devanagari (``कम्प्युटरमा`` -> ``computerma``) through a suffix-aware lexicon,
  * Latin tokens (code-switching) pass through unchanged.

Two styles:
  ``standard`` - readable: ``chh`` for छ, ``sh`` for श/ष, initial आ -> ``aa``.
  ``casual``   - how people type chat Nepali: छ -> ``x`` (``hunxa``, ``manxe``), फ -> ``f`` (``afno``), श/ष -> ``s``, आ -> ``a``, क्ष -> ``ksh``.

``Romanizer.word`` is context-free so a streaming decoder can romanise each *finalised* word the moment it is emitted.
"""
from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------- tables
_CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "w", "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "ळ": "l", "क़": "k", "ख़": "kh", "ग़": "g", "ज़": "j", "ड़": "r", "ढ़": "rh", "फ़": "f",
}
_INDEP = {"अ": "a", "आ": "aa", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri", "ए": "e", "ऐ": "ai",
          "ओ": "o", "औ": "au", "ऑ": "o"}
_MATRA = {"ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
          "ॉ": "o"}
_VIRAMA, _ANUSVARA, _CANDRA, _VISARGA, _NUKTA = "्", "ं", "ँ", "ः", "़"
_DIGIT = {chr(0x966 + i): str(i) for i in range(10)}
_PUNCT = {"।": ".", "॥": ".", "॰": "."}
_LABIAL, _VELAR, _PALATAL = set("पफबभम"), set("कखगघ"), set("चछजझ")

# English / other loan-words commonly written in Devanagari (lexicon -> Latin spelling).  Suffix-aware.
_LOAN = {
    "कम्प्युटर": "computer", "कम्प्यूटर": "computer", "मोबाइल": "mobile", "मोबाईल": "mobile", "फोन": "phone",
    "इन्टरनेट": "internet", "इन्टरनेट": "internet", "इन्टरनेट": "internet", "इमेल": "email", "इमेल": "email",
    "स्कुल": "school", "स्कूल": "school", "कलेज": "college", "क्याम्पस": "campus", "युनिभर्सिटी": "university",
    "अस्पताल": "hospital", "डाक्टर": "doctor", "नर्स": "nurse", "बस": "bus", "ट्याक्सी": "taxi", "कार": "car",
    "बाइक": "bike", "मोटरसाइकल": "motorcycle", "ट्रक": "truck", "रेडियो": "radio", "टेलिभिजन": "television",
    "टिभी": "tv", "टीभी": "tv", "भिडियो": "video", "भिडियो": "video", "अडियो": "audio", "फोटो": "photo",
    "क्यामेरा": "camera", "ल्यापटप": "laptop", "ट्याबलेट": "tablet", "सफ्टवेयर": "software", "हार्डवेयर": "hardware",
    "वेबसाइट": "website", "एप": "app", "एप्लिकेशन": "application", "फेसबुक": "facebook", "युट्युब": "youtube",
    "गुगल": "google", "ह्वाट्सएप": "whatsapp", "भाइबर": "viber", "ट्विटर": "twitter", "इन्स्टाग्राम": "instagram",
    "बैंक": "bank", "बैङ्क": "bank", "एटीएम": "atm", "कार्ड": "card", "चेक": "check", "लोन": "loan",
    "अफिस": "office", "अफिसर": "officer", "म्यानेजर": "manager", "कम्पनी": "company", "बिजनेस": "business",
    "प्रोजेक्ट": "project", "मिटिङ": "meeting", "मिटिङ": "meeting", "रिपोर्ट": "report", "फाइल": "file",
    "टिकट": "ticket", "होटल": "hotel", "रेस्टुरेन्ट": "restaurant", "रेष्टुरेन्ट": "restaurant", "पार्क": "park",
    "सिनेमा": "cinema", "म्याच": "match", "फुटबल": "football", "क्रिकेट": "cricket", "टिम": "team", "प्लेयर": "player",
    "गेम": "game", "पासवर्ड": "password", "लगइन": "login", "अनलाइन": "online", "अफलाइन": "offline", "सिस्टम": "system",
    "डिजिटल": "digital", "डाटा": "data", "डेटा": "data", "नम्बर": "number", "ट्रेन": "train", "प्लेन": "plane",
    "पुलिस": "police", "लाइन": "line", "टाइम": "time", "प्लान": "plan", "पोस्ट": "post", "सर": "sir", "म्याम": "madam",
    "ओके": "ok", "हेलो": "hello", "हाइ": "hi", "सरी": "sorry", "थ्यांक्स": "thanks", "प्लिज": "please",
    "इन्जिनियर": "engineer", "इन्जिनीयर": "engineer", "टेक्नोलोजी": "technology", "साइन्स": "science",
    "इङ्गलिस": "english", "अंग्रेजी": "english", "चक्लेट": "chocolate", "चकलेट": "chocolate", "पिज्जा": "pizza",
    "कफी": "coffee", "कोफी": "coffee", "चिया": "chiya", "बिस्कुट": "biscuit", "आइसक्रिम": "ice cream",
    "पेन": "pen", "कपी": "copy", "किताब": "kitab", "ब्याट्री": "battery", "चार्जर": "charger", "स्क्रिन": "screen",
    "स्मार्टफोन": "smartphone", "सोसल": "social", "मिडिया": "media", "न्युज": "news", "न्यूज": "news",
    "भोट": "vote", "इलेक्सन": "election", "मन्त्री": "mantri", "प्रधानमन्त्री": "pradhanmantri",
    "काठमाडौं": "kathmandu", "काठमाण्डौ": "kathmandu", "पोखरा": "pokhara", "नेपाल": "nepal", "नेपाली": "nepali",
    "भारत": "bharat", "चीन": "china", "अमेरिका": "america", "जापान": "japan", "इन्डिया": "india", "लण्डन": "london",
}
# very common words whose natural spelling differs from the rule output
_COMMON = {
    "तपाईं": "tapai", "तपाई": "tapai", "हामी": "hami", "म": "ma", "तिमी": "timi", "ऊ": "u", "उनी": "uni",
    "हुन्छ": "huncha", "छ": "chha", "छैन": "chhaina", "हो": "ho", "होइन": "hoina", "थियो": "thiyo",
    "नमस्ते": "namaste", "धन्यवाद": "dhanyabad", "राम्रो": "ramro", "नराम्रो": "naramro",
    "भन्दा": "bhanda", "भने": "bhane", "भनेर": "bhaner", "के": "ke", "कसरी": "kasari", "किन": "kina",
    "कहाँ": "kahan", "कहिले": "kahile", "कति": "kati", "यहाँ": "yahan", "त्यहाँ": "tyahan", "अहिले": "ahile",
    "अहिले": "ahile", "आज": "aaj", "भोलि": "bholi", "हिजो": "hijo", "हजुर": "hajur", "हजुर": "hajur",
}
_SUFFIXES = sorted(["हरू", "हरु", "हरूको", "हरुको", "हरूले", "हरुले", "हरूलाई", "हरुलाई", "मा", "को", "का", "की", "ले", "लाई",
                    "बाट", "सँग", "संग", "देखि", "सम्म", "भन्दा", "द्वारा", "प्रति", "तिर", "जस्तो", "जस्ता", "वाला",
                    "पनि", "नै", "त", "चाहिँ"], key=len, reverse=True)
_NUM_RE = re.compile(r"[\u0966-\u096f0-9]+(?:[.,][\u0966-\u096f0-9]+)*")
_TOKEN_RE = re.compile(r"\s+|[^\s]+")


def _split_clusters(w: str):
    """Parse a Devanagari word into units: ('V', roman_vowel) or ('C', [consonant chars], vowel) with vowel in
    {None (inherent), '', roman}.  '' means virama (no vowel)."""
    out, i, n = [], 0, len(w)
    while i < n:
        ch = w[i]
        if ch in _INDEP:
            out.append(["V", _INDEP[ch], False]); i += 1
        elif ch in _CONS:
            base = ch
            i += 1
            if i < n and w[i] == _NUKTA:
                nk = base + _NUKTA
                if nk in _CONS:
                    base = nk
                i += 1
            vowel = None
            if i < n and w[i] in _MATRA:
                vowel = _MATRA[w[i]]; i += 1
            elif i < n and w[i] == _VIRAMA:
                vowel = ""; i += 1
            out.append(["C", base, vowel])
        elif ch in (_ANUSVARA, _CANDRA):
            out.append(["N", ch]); i += 1
        elif ch == _VISARGA:
            out.append(["H", "h"]); i += 1
        elif ch in _MATRA:     # stray matra
            out.append(["V", _MATRA[ch], False]); i += 1
        else:
            out.append(["O", ch]); i += 1
    return out


class Romanizer:
    def __init__(self, style: str = "standard", loanwords: bool = True):
        assert style in ("standard", "casual")
        self.style, self.loanwords = style, loanwords
        self._cons = dict(_CONS)
        if style == "casual":
            self._cons.update({"छ": "x", "श": "s", "ष": "s", "ङ": "ng", "फ": "f"})
        self._cache: dict[str, str] = {}

    # ---- core rule engine ---------------------------------------------------
    def _rules(self, w: str) -> str:
        w = w.replace("ीं", "ी").replace("ईं", "ई").replace("ीँ", "ी")   # तपाईं -> tapai (nasal not typed after long ii)
        units = _split_clusters(w)
        if not units:
            return ""
        # locate the last consonant unit to apply schwa deletion
        n_syll = sum(1 for u in units if (u[0] == "C" and u[2] != "") or u[0] == "V")
        out: list[str] = []
        for k, u in enumerate(units):
            kind = u[0]
            if kind == "V":
                v = u[1]
                if v == "aa" and (k > 0 or self.style == "casual"):
                    v = "a"
                out.append(v)
            elif kind == "N":
                nxt = next((x for x in units[k + 1:] if x[0] == "C"), None)
                nxt_c = nxt[1][0] if nxt else ""
                out.append("m" if nxt_c in _LABIAL and units[k][1] == _ANUSVARA else "n")
            elif kind == "H":
                out.append("h")
            elif kind == "O":
                c = u[1]
                out.append(_DIGIT.get(c, _PUNCT.get(c, c)))
            else:  # consonant
                c, vowel = u[1], u[2]
                nxt = units[k + 1] if k + 1 < len(units) else None
                r = self._cons.get(c, "")
                prev = units[k - 1] if k else None
                prev_virama = prev is not None and prev[0] == "C" and prev[2] == ""
                if c == "व":
                    r = "b" if (k == 0 and vowel is not None and vowel != "") else "w"
                # special conjuncts
                if vowel == "" and nxt and nxt[0] == "C":
                    nc = nxt[1]
                    if c == "क" and nc == "ष":
                        r = "ksh"
                        nxt[1] = "\0"        # consumed
                    elif c == "ज" and nc == "ञ":
                        r = "gy"; nxt[1] = "\0"
                    elif c in "ङञण" and nc in (_VELAR | _PALATAL | set("टठडढतथदधनपफबभ")):
                        r = "n" if c != "ङ" else "n"
                if c == "\0":
                    out.append("")
                    if vowel is not None and vowel != "":
                        out.append(vowel)
                    elif vowel is None:
                        out.append("a")
                    continue
                out.append(r)
                if vowel is None:           # inherent 'a'
                    is_last_unit = k == len(units) - 1
                    if is_last_unit and n_syll > 1 and not prev_virama:
                        pass                 # final schwa deletion (घर -> ghar)
                    else:
                        out.append("a")
                elif vowel:
                    out.append(vowel)
        s = "".join(out)
        # post-fixes
        s = s.replace("\0", "")
        return s

    # ---- word level -----------------------------------------------------------
    def word(self, w: str) -> str:
        if not w:
            return w
        if w in self._cache:
            return self._cache[w]
        if not any("\u0900" <= c <= "\u097f" for c in w):
            return w                                      # Latin / digits / punctuation: pass through
        w0 = unicodedata.normalize("NFC", w).replace("\u200d", "").replace("\u200c", "")
        r = self._lex(w0)
        self._cache[w] = r
        return r

    def _lex(self, w: str) -> str:
        pre, core, post = "", w, ""
        m = re.match(r"^([^\u0900-\u097f\w]*)(.*?)([^\u0900-\u097f\w]*)$", w)
        if m:
            pre, core, post = m.group(1), m.group(2), m.group(3)
        if _NUM_RE.fullmatch(core):
            return pre + "".join(_DIGIT.get(c, c) for c in core) + self._punct(post)
        if core.endswith("।"):
            core, post = core[:-1], "." + post
        return pre + self._core(core) + self._punct(post)

    @staticmethod
    def _punct(p: str) -> str:
        return "".join(_PUNCT.get(c, c) for c in p)

    def _core(self, core: str) -> str:
        if self.loanwords and core in _LOAN:
            return _LOAN[core]
        if core in _COMMON:
            r = _COMMON[core]
            return self._style_common(core, r)
        if self.loanwords:
            for suf in _SUFFIXES:
                if core.endswith(suf) and len(core) > len(suf):
                    stem = core[: -len(suf)]
                    if (self.loanwords and stem in _LOAN):
                        return _LOAN[stem] + self._suffix(suf)
        return self._rules(core)

    def _style_common(self, core: str, r: str) -> str:
        if self.style == "casual":
            return {"chha": "xa", "chhaina": "xaina", "huncha": "hunxa", "aaj": "aja"}.get(r, r)
        return {"huncha": "hunchha"}.get(r, r)

    def _suffix(self, suf: str) -> str:
        return self._rules(suf)

    # ---- sentence level -------------------------------------------------------
    def __call__(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text)
        return "".join(t if t.isspace() else self.word(t) for t in _TOKEN_RE.findall(text))


_DEFAULT = {"standard": Romanizer("standard"), "casual": Romanizer("casual")}


def romanize(text: str, style: str = "standard") -> str:
    return _DEFAULT[style](text)


class StreamingRomanizer:
    """Incremental wrapper: feed the *current full Devanagari hypothesis*; get back the romanisation plus the
    number of words that are stable (all but the last, still-growing word).  O(words) per call, no state needed
    beyond a cache, so latency overhead is negligible next to the acoustic model."""

    def __init__(self, style: str = "standard"):
        self.r = Romanizer(style)

    def update(self, devanagari_hyp: str, final: bool = False):
        words = devanagari_hyp.split()
        rom = [self.r.word(w) for w in words]
        stable = len(words) if final else max(0, len(words) - 1)
        return {"devanagari": " ".join(words), "romanized": " ".join(rom), "stable_words": stable,
                "pairs": list(zip(words, rom))}
