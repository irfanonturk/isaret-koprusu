"""The scoped vocabulary is explicit; unsupported signs are never remapped."""

from .communication import Phrase

WORDS = {
    "ben": "Ben",
    "sen": "Sen",
    "biz": "Biz",
    "anne": "Anne",
    "baba": "Baba",
    "aile": "Aile",
    "arkadas": "Arkadaş",
    "okul": "Okul",
    "ev": "Ev",
    "kitap": "Kitap",
    "kalem": "Kalem",
    "doktor": "Doktor",
    "hastane": "Hastane",
    "yardim": "Yardım",
    "tesekkur": "Teşekkür",
    "hayir": "Hayır",
    "iyi": "İyi",
    "yemek": "Yemek",
    "icmek": "İçmek",
    "tuvalet": "Tuvalet",
    "abla": "Abla",
    "agabey": "Ağabey",
    "kardes": "Kardeş",
    "dede": "Dede",
    "cocuk": "Çocuk",
    "bebek": "Bebek",
    "ogretmen": "Öğretmen",
    "polis": "Polis",
    "eczane": "Eczane",
    "telefon": "Telefon",
    "anahtar": "Anahtar",
    "kapi": "Kapı",
    "pencere": "Pencere",
    "oda": "Oda",
    "yatak": "Yatak",
    "sut": "Süt",
    "cay": "Çay",
    "corba": "Çorba",
    "yumurta": "Yumurta",
    "acikmak": "Acıkmak",
    "calismak": "Çalışmak",
    "beklemek": "Beklemek",
    "gormek": "Görmek",
    "sevmek": "Sevmek",
    "yavas": "Yavaş",
    "yarin": "Yarın",
    "dun": "Dün",
    "nerede": "Nerede",
    "nasil": "Nasıl",
    "yok": "Yok",
}


def normalize_text(text: str) -> str:
    # Some Turkish ASR engines emit lowercase i + combining dot (U+0307).
    text = text.replace("\u0307", "")
    text = text.translate(str.maketrans("İIÇĞÖŞÜıçğöşü", "iicgosuicgosu")).lower()
    return " ".join("".join(char if char.isalnum() else " " for char in text).split())


# Fifty source-motion words plus four existing authored greetings/expressions.
# Neither source retargeting nor authored sketches are linguistically validated.
NATIVE_ALIASES = {
    "agabey": ("abi",),
    "tesekkur": ("teşekkürler", "teşekkür ederim"),
    "yardim": ("yardım edin", "yardım eder misiniz"),
    "iyi": ("iyiyim",),
    "merhaba": ("selam",),
    "hoscakal": ("hoşça kalın", "hoşçakal", "görüşürüz"),
    "ozur": ("özür", "pardon"),
}
ALIASES = {
    identifier: tuple(normalize_text(text) for text in values)
    for identifier, values in NATIVE_ALIASES.items()
}
PHRASES = tuple(
    Phrase(
        identifier, word, (normalize_text(word), *ALIASES.get(identifier, ())), f"tid_{identifier}"
    )
    for identifier, word in WORDS.items()
) + (
    Phrase("merhaba", "Merhaba", ("merhaba", *ALIASES["merhaba"]), "wave"),
    Phrase("evet", "Evet", ("evet",), "yes"),
    Phrase("hoscakal", "Hoşça kal", ("hosca kal", *ALIASES["hoscakal"]), "bye"),
    Phrase("ozur", "Özür dilerim", ("ozur dilerim", *ALIASES["ozur"]), "sorry"),
)

# Preserve Turkish spellings for the acoustic model; normalized aliases above
# are for text matching, not a replacement pronunciation vocabulary.
SPEECH_VOCABULARY = tuple(
    dict.fromkeys(
        text.lower().replace("\u0307", "")
        for phrase in PHRASES
        for text in (phrase.text, *NATIVE_ALIASES.get(phrase.id, ()))
    )
)


def find_phrase(text: str) -> Phrase | None:
    query = normalize_text(text)
    return next((phrase for phrase in PHRASES if query in phrase.aliases), None)
