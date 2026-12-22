"""Source-referenced study catalog; model agreement is not language certification."""

from dataclasses import dataclass

from .vocabulary import WORDS


@dataclass(frozen=True)
class Lesson:
    id: str
    word: str
    category: str
    pdf_page: int
    printed_page: int
    reference_heading: str
    expert_verified: bool = False


REFERENCE = {
    "title": "MEB Türk İşaret Dili Sözlüğü (2015)",
    "url": "https://orgm.meb.gov.tr/icdep/content/upload/catalogs/turk-isaret-dili-sozlugu-20211219170540.pdf",
    "catalog_url": "https://orgm.meb.gov.tr/icdep/z-kitaplar",
    "rights": "Kaynak MEB'e aittir. Yerel başvuru belgesi; açık lisanslı eğitim veri seti değildir.",
    "pdf_url": "/reference/dictionary.pdf",
    "expert_verified": False,
}

LESSONS = (
    Lesson("ben", WORDS["ben"], "Kişiler ve aile", 99, 84, "BEN"),
    Lesson("sen", WORDS["sen"], "Kişiler ve aile", 543, 528, "SEN"),
    Lesson("biz", WORDS["biz"], "Kişiler ve aile", 112, 97, "BİZ"),
    Lesson("anne", WORDS["anne"], "Kişiler ve aile", 48, 33, "ANNE"),
    Lesson("baba", WORDS["baba"], "Kişiler ve aile", 72, 57, "BABA"),
    Lesson("aile", WORDS["aile"], "Kişiler ve aile", 30, 15, "AİLE"),
    Lesson("arkadas", WORDS["arkadas"], "Kişiler ve aile", 53, 38, "ARKADAŞ"),
    Lesson("okul", WORDS["okul"], "Okul ve meslekler", 461, 446, "OKUL"),
    Lesson("ev", WORDS["ev"], "Ev ve eşyalar", 216, 201, "EV"),
    Lesson("kitap", WORDS["kitap"], "Okul ve meslekler", 364, 349, "KİTAP"),
    Lesson("kalem", WORDS["kalem"], "Okul ve meslekler", 323, 308, "KALEM"),
    Lesson("doktor", WORDS["doktor"], "Sağlık ve ihtiyaçlar", 184, 169, "DOKTOR"),
    Lesson("hastane", WORDS["hastane"], "Sağlık ve ihtiyaçlar", 266, 251, "HASTANE"),
    Lesson("yardim", WORDS["yardim"], "Sağlık ve ihtiyaçlar", 666, 651, "YARDIM"),
    Lesson("tesekkur", WORDS["tesekkur"], "Günlük iletişim", 613, 598, "TEŞEKKÜR ETMEK"),
    Lesson("hayir", WORDS["hayir"], "Günlük iletişim", 269, 254, "HAYIR"),
    Lesson("iyi", WORDS["iyi"], "Günlük iletişim", 311, 296, "İYİ"),
    Lesson("yemek", WORDS["yemek"], "Yiyecek ve içecekler", 674, 659, "YEMEK"),
    Lesson("icmek", WORDS["icmek"], "Yiyecek ve içecekler", 287, 272, "İÇMEK"),
    Lesson("tuvalet", WORDS["tuvalet"], "Sağlık ve ihtiyaçlar", 627, 612, "TUVALET"),
    Lesson("abla", WORDS["abla"], "Kişiler ve aile", 17, 2, "ABLA"),
    Lesson("agabey", WORDS["agabey"], "Kişiler ve aile", 17, 2, "ABİ"),
    Lesson("kardes", WORDS["kardes"], "Kişiler ve aile", 334, 319, "KARDEŞ"),
    Lesson("dede", WORDS["dede"], "Kişiler ve aile", 166, 151, "DEDE"),
    Lesson("cocuk", WORDS["cocuk"], "Kişiler ve aile", 154, 139, "ÇOCUK"),
    Lesson("bebek", WORDS["bebek"], "Kişiler ve aile", 94, 79, "BEBEK"),
    Lesson("ogretmen", WORDS["ogretmen"], "Okul ve meslekler", 479, 464, "ÖĞRETMEN"),
    Lesson("polis", WORDS["polis"], "Okul ve meslekler", 504, 489, "POLİS"),
    Lesson("eczane", WORDS["eczane"], "Sağlık ve ihtiyaçlar", 198, 183, "ECZANE"),
    Lesson("telefon", WORDS["telefon"], "Ev ve eşyalar", 605, 590, "TELEFON"),
    Lesson("anahtar", WORDS["anahtar"], "Ev ve eşyalar", 45, 30, "ANAHTAR"),
    Lesson("kapi", WORDS["kapi"], "Ev ve eşyalar", 329, 314, "KAPI"),
    Lesson("pencere", WORDS["pencere"], "Ev ve eşyalar", 496, 481, "PENCERE"),
    Lesson("oda", WORDS["oda"], "Ev ve eşyalar", 459, 444, "ODA"),
    Lesson("yatak", WORDS["yatak"], "Ev ve eşyalar", 669, 654, "YATAK"),
    Lesson("sut", WORDS["sut"], "Yiyecek ve içecekler", 571, 556, "SÜT"),
    Lesson("cay", WORDS["cay"], "Yiyecek ve içecekler", 142, 127, "ÇAY"),
    Lesson("corba", WORDS["corba"], "Yiyecek ve içecekler", 155, 140, "ÇORBA"),
    Lesson("yumurta", WORDS["yumurta"], "Yiyecek ve içecekler", 684, 669, "YUMURTA"),
    Lesson("acikmak", WORDS["acikmak"], "Yiyecek ve içecekler", 19, 4, "ACIKMAK"),
    Lesson("calismak", WORDS["calismak"], "Okul ve meslekler", 137, 122, "ÇALIŞMAK"),
    Lesson("beklemek", WORDS["beklemek"], "Günlük iletişim", 96, 81, "BEKLEMEK"),
    Lesson("gormek", WORDS["gormek"], "Günlük iletişim", 246, 231, "GÖRMEK"),
    Lesson("sevmek", WORDS["sevmek"], "Günlük iletişim", 548, 533, "SEVMEK"),
    Lesson("yavas", WORDS["yavas"], "Günlük iletişim", 669, 654, "YAVAŞ"),
    Lesson("yarin", WORDS["yarin"], "Günlük iletişim", 666, 651, "YARIN"),
    Lesson("dun", WORDS["dun"], "Günlük iletişim", 194, 179, "DÜN"),
    Lesson("nerede", WORDS["nerede"], "Günlük iletişim", 451, 436, "NEREDE"),
    Lesson("nasil", WORDS["nasil"], "Günlük iletişim", 448, 433, "NASIL"),
    Lesson("yok", WORDS["yok"], "Günlük iletişim", 680, 665, "YOK"),
)


def get_lesson(identifier: str) -> Lesson:
    lesson = next((item for item in LESSONS if item.id == identifier), None)
    if lesson is None:
        raise ValueError("Bu kelime öğrenme kapsamında bulunmuyor.")
    return lesson
