import re

_LANGUAGE_MARKERS = {
    "DE": {
        "aber", "auch", "bitte", "das", "der", "die", "ein", "heute",
        "ist", "mit", "und", "wetter", "zeit",
    },
    "ES": {
        "como", "cómo", "dónde", "donde", "está", "esta", "hace", "hola",
        "hoy", "para", "pedido", "por", "qué", "que", "tiempo",
    },
    "FR": {
        "aujourd", "avec", "bonjour", "comment", "dans", "est", "je",
        "le", "les", "météo", "où", "pour", "quelle", "quel", "que",
        "temps",
    },
    "IT": {
        "che", "ciao", "come", "del", "della", "oggi", "il", "la", "per",
        "sono", "tempo", "una",
    },
    "NL": {
        "als", "dat", "de", "een", "het", "hoe", "is", "met", "van",
        "vandaag", "voor", "weer",
    },
    "PT-BR": {
        "como", "com", "das", "de", "está", "fica", "hoje", "mais",
        "não", "onde", "para", "pedido", "por", "qual", "que", "tempo",
        "uma", "voce", "você", "é",
    },
    "EN": {
        "and", "are", "for", "hello", "how", "is", "of", "please", "the",
        "what", "where", "you",
    },
}


def detect_language(text: str) -> str:
    """Detect common user languages locally from Unicode scripts and word cues."""
    if not text.strip():
        return "EN"

    if re.search(r"[\u3040-\u30ff]", text):
        return "JA"
    if re.search(r"[\uac00-\ud7af]", text):
        return "KO"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "ZH"
    if re.search(r"[\u0900-\u097f]", text):
        return "HI"
    if re.search(r"[\u0600-\u06ff]", text):
        return "AR"
    if re.search(r"[\u0400-\u04ff]", text):
        return "RU"
    if re.search(r"[\u0e00-\u0e7f]", text):
        return "TH"

    words = set(re.findall(r"[^\W\d_]+", text.casefold(), flags=re.UNICODE))
    scores = {
        language: len(words.intersection(markers))
        for language, markers in _LANGUAGE_MARKERS.items()
    }
    if not any(scores.values()):
        return "EN"
    return max(scores, key=scores.get)
