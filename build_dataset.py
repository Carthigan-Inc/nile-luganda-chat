#!/usr/bin/env python3
"""
Nile-Luganda-Chat v1.0 — Deterministic Generator & Strict Validator
Carthigan Research (carthigan.com/research) · Apache License 2.0

Generates 6,000+ deduplicated, zero-leakage conversational examples in natural
Luganda (lg) and Kampala Luglish across 8 categories:
  1. kampala_dialogue     — Multi-turn everyday Kampala dialogues & greetings
  2. proverbs_culture     — Luganda proverbs (engero), cultural etiquette & Ugandan geography
  3. ugx_business_math    — Verified UGX market totals, change, VAT/discounts, margins & splits
  4. ea_clock_time        — Verified East African Luganda clock conversions & duration math
  5. translation_bilingual— Luganda <-> English & Luglish <-> formal Luganda/English
  6. sms_note_summarization — Mobile Money SMS, school/rent/clinic notes extraction & summaries
  7. tech_coding_help     — Smartphone, offline AI, Python/Kotlin/SQL/Git help in Luganda/Luglish
  8. story_drama_writing  — Expressive Kampala dialogue scenes, message drafting & mini-stories

Outputs (relative to this file):
  data/{train,validation,test}.parquet
  jsonl/{train,validation,test}.jsonl
  review/native_review_sheet.csv
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

SEED = 20261201
OUT_DIR = Path(__file__).resolve().parent

SYSTEM_PROMPT = (
    "You are Ramesses, a private offline AI assistant from Carthigan running locally on this device. "
    "Understand and reply naturally in Luganda, Kampala Luglish (Luganda-English code-switching), "
    "and English. Respect East African Luganda clock conventions and Ugandan Shilling (UGX) amounts. "
    "Keep answers clear, accurate, respectful, and concise."
)

# ---------------------------------------------------------------------------
# Authentic Luganda vocabulary, Kampala places, names, items, and clock tables
# ---------------------------------------------------------------------------

UG_NAMES = [
    "Sarah", "David", "Grace", "Moses", "Amina", "Joseph", "Brenda", "Kato",
    "Wasswa", "Babirye", "Nakato", "Ssemanda", "Namukasa", "Mukasa", "Nambi",
    "Lule", "Okello", "Apio", "Byaruhanga", "Mugisha", "Tumusiime", "Kibuuka",
    "Nalwoga", "Ssebaggala", "Nankya", "Bukenya", "Kasule", "Namaganda",
    "Mirembe", "Jjuuko", "Kagimu", "Namono", "Wanyama", "Achieng", "Otim",
    "Nabayunga", "Kiggundu", "Lubega", "Ssentongo", "Nakalema",
]

KAMPALA_PLACES = [
    "Kampala", "Ntinda", "Wandegeya", "Makerere", "Kikuubo", "Owino",
    "Bweyogerere", "Naalya", "Kira", "Bukoto", "Kamwokya", "Kololo",
    "Nakasero", "Mengo", "Rubaga", "Makindye", "Kabalagala", "Muyenga",
    "Bugolobi", "Luzira", "Entebbe", "Mukono", "Wakiso", "Nansana",
    "Kawempe", "Kisaasi", "Kyanja", "Najjera", "Kansanga", "Ggaba",
    "Jinja", "Mbarara", "Masaka", "Gulu", "Mbale", "Fort Portal",
]

MARKET_ITEMS = [
    ("matooke", "matooke", "enkota", "bunches", 18000, 35000),
    ("ebijanjaalo", "beans", "kiro", "kg", 3500, 6000),
    ("omuceere", "rice", "kiro", "kg", 4500, 7500),
    ("sukaali", "sugar", "kiro", "kg", 4000, 5500),
    ("ennyaanya", "tomatoes", "ebibbo", "baskets", 5000, 12000),
    ("obutungulu", "onions", "kiro", "kg", 4000, 8000),
    ("lumonde", "sweet potatoes", "ensawo entono", "small bags", 10000, 20000),
    ("obuwunga bwa kasooli", "posho", "kiro", "kg", 2500, 4000),
    ("amafuta g'okufumba", "cooking oil", "lita", "litres", 7500, 11000),
    ("amata", "milk", "lita", "litres", 2000, 3500),
    ("amagi", "eggs", "ttule", "trays", 11000, 15000),
    ("emmwanyi", "coffee", "kiro", "kg", 8000, 16000),
    ("ebinyebwa", "groundnuts", "kiro", "kg", 6000, 9500),
    ("obutunda", "passion fruits", "ensawo", "bags", 8000, 18000),
    ("ennyama", "beef", "kiro", "kg", 15000, 20000),
    ("chapati", "chapatis", "chapati", "chapatis", 1500, 2500),
    ("omugaati", "bread", "emigaati", "loaves", 5000, 7000),
    ("ebinyeebwa ebisikiddwa", "roasted g-nuts", "paketi", "packets", 2000, 5000),
    ("ssabbuuni", "soap", "emiti", "bars", 4500, 7000),
    ("ebitabo", "exercise books", "ebitabo", "books", 2000, 4500),
]

# East African Luganda clock mapping: 24h hour -> (Luganda hour word, period word, English 12h)
EA_CLOCK_HOURS = [
    (6, "kkumi n'ebbiri", "ez'enkya", "6:00 AM", "dawn / early morning"),
    (7, "emu", "ez'enkya", "7:00 AM", "morning"),
    (8, "bbiri", "ez'enkya", "8:00 AM", "morning"),
    (9, "ssatu", "ez'enkya", "9:00 AM", "morning"),
    (10, "nnya", "ez'enkya", "10:00 AM", "late morning"),
    (11, "ttaano", "ez'enkya", "11:00 AM", "late morning"),
    (12, "mukaaga", "ez'emisana", "12:00 PM", "midday / noon"),
    (13, "musanvu", "ez'emisana", "1:00 PM", "early afternoon"),
    (14, "munaana", "ez'emisana", "2:00 PM", "afternoon"),
    (15, "mwenda", "ez'emisana", "3:00 PM", "afternoon"),
    (16, "kkumi", "ez'olweggulo", "4:00 PM", "late afternoon"),
    (17, "kkumi n'emu", "ez'olweggulo", "5:00 PM", "early evening"),
    (18, "kkumi n'ebbiri", "ez'akawungeezi", "6:00 PM", "sunset / evening"),
    (19, "emu", "ey'akawungeezi", "7:00 PM", "evening"),
    (20, "bbiri", "ez'ekiro", "8:00 PM", "night"),
    (21, "ssatu", "ez'ekiro", "9:00 PM", "night"),
    (22, "nnya", "ez'ekiro", "10:00 PM", "night"),
    (23, "ttaano", "ez'ekiro", "11:00 PM", "late night"),
    (0, "mukaaga", "ez'ekiro", "12:00 AM", "midnight"),
]

MINUTE_PHRASES = [
    (0, "", "00"),
    (15, " n'eddakiika kkumi na ttaano", "15"),
    (30, " n'ekitundu", "30"),
    (45, " n'eddakiika ana mu ttaano", "45"),
]

# Authentic Luganda Proverbs (Engero) with accurate meanings and examples
PROVERBS = [
    (
        "Agali awamu ge galuma ennyama",
        "Teeth that are together are the ones that chew meat.",
        "Obwomu n'okukolera awamu bireeta amaanyi n'obuwanguzi. Bwe mukolera awamu mu ttiimu oba mu famire, musobola okukola ebinene okusinga buli omu okukola yekka.",
        "Unity and teamwork create strength. Just like teeth work together to chew meat, people accomplish far more when they collaborate than when working alone.",
    ),
    (
        "Akwata empola atuuka wala",
        "One who moves patiently goes far.",
        "Obugumiikiriza n'obwegendereza bituusa omuntu ku buwanguzi obw'olubeerera. Okupapa kuleeta ensobi, naye okukola empola nga otegeka bulungi kikuwangula.",
        "Patience and steady discipline take you far. Rushing causes avoidable mistakes, whereas consistent, thoughtful effort builds lasting success.",
    ),
    (
        "Omwana atatambula asuuta nnyina okufumba",
        "A child who never travels praises only their mother's cooking.",
        "Okutambula n'okusoma ebipya kugaziya amagezi g'omuntu. Bw'otogenda bweru kumanya birala, olowooza nti ky'omanyi kyokka kye kisinga.",
        "Exposure broadens perspective. Without exploring new ideas, places, or methods, it is easy to assume what you already know is the only or best way.",
    ),
    (
        "Buganda yaffe tegwaamu magezi",
        "Wisdom is never exhausted in a community.",
        "Tewali muntu omu amanyi buli kimu. Bw'obuuza abalala n'owuliriza, bulijjo ofuna amagezi amapya n'engeri endala ey'okugonjoola ekizibu.",
        "No single person holds all wisdom. Consulting others and staying open to advice always unlocks fresh solutions.",
    ),
    (
        "Emmese bw'esula mu nju efuuka ya waka",
        "A rat that stays in the house becomes part of the household.",
        "Empisa oba omuze gw'oleka okubeera mu bulamu bwo okumala ebbanga gufuuka ekitundu ku ggwe. Noolwekyo kirungi okukuuma empisa ennungi ng'okyali muvubuka.",
        "Habits you allow to linger eventually become part of your identity—so guard what you let into your routine.",
    ),
    (
        "Enkoko bw'etamanya bbiina teriisa baana baayo",
        "A hen that does not scratch the ground cannot feed its chicks.",
        "Okukola n'amaanyi kye kisumuluzo ky'okuyimirizaawo obulamu. Tebuliiwo bugagga bujja nga totaddemu maanyi n'okufuba.",
        "Hard work and initiative are essential for providing for yourself and others; results require consistent action.",
    ),
    (
        "Akutwala ekiro omusiima bukedde",
        "You thank the one who guided you at night once morning breaks.",
        "Oluusi tetutegeera mugaso gwa kuyambibwa oba kuwabulwa mu kiseera ekyo, naye ekiseera bwe kiyitawo ne tulaba ebibala, tusiima nnyo eyatuyamba.",
        "Sometimes you only appreciate good guidance or discipline in hindsight, once the results become clear.",
    ),
    (
        "Bannange baggwaawo, obulamu tebukoma",
        "Companions may leave, but life continues.",
        "Obulamu bukyuka, era oluusi abantu bakyusa emikwano oba embeera. Kirungi okuyiga okuyimirirawo n'okugenda mu maaso wadde ng'embeera ekyuse.",
        "People and circumstances change, so resilience and self-reliance matter as you keep moving forward.",
    ),
    (
        "Ekitta obusungu kwe kwogera mpola",
        "What cools anger is speaking calmly.",
        "Bw'oddamu n'ekisa n'okukkakkana mu kifo ky'okuleekaana, okkakkanya obusungu era oziiyiza entalo ezitaliimu mugaso.",
        "A calm, measured response defuses anger and prevents unnecessary escalation.",
    ),
    (
        "Amawulire agali ku lugudo tegaggwaawo",
        "Rumors on the street never end.",
        "Teweerabira kukakasa mazima nga tonnasalawo. Engambo n'amawulire agatakakasiddwa gabuzaabuza era gayinza okwonoona enkolagana.",
        "Always verify facts before acting—unverified street rumors are endless and easily mislead.",
    ),
    (
        "Omuziro gwo gwe gukuwonya",
        "Your principles and discipline protect you.",
        "Empisa, obwesimbu, n'amateeka g'ogoberera bikukuuma mu buzibu ne bikuweesa ekitiibwa mu bantu.",
        "Sticking to your personal values and ethical standards protects you in difficult moments.",
    ),
    (
        "Gw'oyamba mu buzibu takwerabira",
        "The person you help in hardship does not forget you.",
        "Obuyambi bw'owa omuntu ng'ali mu buzibu bwa ddala bukola omukwano ogw'olubeerera okusinga ebirabo ebiweebwa mu ssanyu lyokka.",
        "Showing up for someone during genuine hardship builds lasting trust and loyalty.",
    ),
    (
        "Okwerinda si buti",
        "Being cautious is not cowardice.",
        "Okwetegereza n'okwekuuma akabi kiraga magezi, si kutya. Mu bizinensi, mu lugendo, ne mu tekinologiya, okwetegeka kutaasa ebingi.",
        "Taking sensible precautions is wisdom, not fear—preparation prevents costly mistakes.",
    ),
    (
        "Olugendo oluwanvu lutandika n'eddaala limu",
        "A long journey begins with a single step.",
        "Buli pulojekiti ennene oba ekiruubirirwa ekinene kitandika n'ekikolwa ekitono leero. Totya kutandika wadde ng'olina bitono.",
        "Every ambitious project starts with one small concrete action—don't wait for perfection before starting.",
    ),
    (
        "Amagezi g'omu tegamala",
        "One person's wisdom is never enough.",
        "Okwebuuza n'okukolagana n'abantu abalina obumanyirivu obw'enjawulo kireeta ebirowoozo ebirungi okusinga omuntu omu okwekaliriza yekka.",
        "Collaboration and diverse perspectives outperform working in isolation.",
    ),
    (
        "Obwavu tebulina mukwano",
        "Hardship tests who your true friends are.",
        "Kirungi okutereka ssente, okukola n'obunyiikivu, n'okutegeera abantu abakwagala mu mbeera zonna so si mu kiseera ky'obugagga kyokka.",
        "Financial discipline and genuine relationships matter because tough times quickly reveal true loyalty.",
    ),
    (
        "Eyali afudde bw'azuukira taddayo kufa bwangu",
        "One who survives a hard lesson does not repeat the same mistake lightly.",
        "Ebizibu by'oyitamu bikusomesa obwegendereza. Bw'oyiga ku nsobi ey'emabega, ofuuka muzira era omutegeevu.",
        "Experience gained from recovering after a setback makes you sharper and far less likely to repeat the same error.",
    ),
    (
        "Ekitakola tekirya",
        "What does not work does not eat.",
        "Buli muntu alina okuteekamu omulimu n'obuvunaanyizibwa okusobola okufuna ebibala ebirungi mu bulamu.",
        "Sustained effort and accountability are the foundation of real rewards.",
    ),
    (
        "Obwangu bwa mmese bukoma ku bbiina",
        "A rat's speed ends at its burrow.",
        "Buli kintu kirina ekkomo; kirungi okumanya amaanyi go n'ekifo we weetaagira obuyambi oba okwetegeka obulungi.",
        "Know your limits and plan ahead—short bursts of speed cannot replace real strategy.",
    ),
    (
        "Akalungi tekalwawo kubula",
        "Good opportunities do not wait forever.",
        "Bw'ofuna omukisa omulungi ogw'okusoma, omulimu, oba bizinensi, gukwate mangu nga oguvumbudde n'amagezi.",
        "Act decisively when a strong opportunity appears—good timing rarely lasts forever.",
    ),
]

CULTURAL_QA = [
    (
        "Nnyinza ntya okubuuza omukulu ku makya mu Luganda lw'ekitiibwa?",
        "Ku makya obuuza nti: 'Wasuze otya nnyo ssebo?' (eri omusajja) oba 'Wasuze otya nnyo nnyabo?' (eri omukyala). Bw'akuddamu nti 'Bulungi, ggwe wasuze otya?', oddamu nti 'Nange nsuze bulungi nnyo, webale.'",
        "How do you greet an elder respectfully in the morning in Luganda?",
        "In the morning, say 'Wasuze otya nnyo ssebo?' (to a man) or 'Wasuze otya nnyo nnyabo?' (to a woman). When they ask how you slept, reply 'Nange nsuze bulungi nnyo, webale.'",
    ),
    (
        "Enjawulo eri wakati wa 'Wasuze otya' ne 'Osiibye otya' ye eruwa?",
        "'Wasuze otya' (oba 'Wasuze otya nnyo') kibuuzibwa ku makya okutuuka nga ku ssaawa ttaano ez'enkya (11:00 AM), okubuuza engeri omuntu gy'asuzemu ekiro. 'Osiibye otya' kibuuzibwa oluvannyuma lw'emisana okutuuka akawungeezi, okubuuza engeri omuntu gy'amazeemu olunaku.",
        "What is the difference between 'Wasuze otya' and 'Osiibye otya'?",
        "'Wasuze otya' is a morning greeting asking how someone slept (used until late morning). 'Osiibye otya' is used from afternoon into evening to ask how someone spent their day.",
    ),
    (
        "'Gyebale ko' kitegeeza ki mu Luganda?",
        "'Gyebale ko' kwe kusiima omuntu olw'omulimu gw'ali kukola (oba gw'akoze). Bw'oba oyita ku muntu ng'akola, omugamba nti 'Gyebale ko ssebo/nnyabo!', naye akuddamu nti 'Kale, webale' oba 'Aaah, gyebale nnyo.'",
        "What does 'Gyebale ko' mean in Luganda?",
        "'Gyebale ko' literally appreciates someone for the work they are doing ('Well done on your work'). It is both a warm greeting and a sign of respect when you meet someone busy working.",
    ),
    (
        "Ennyanjula ya 'Kwanjula' e Buganda etegeeza ki?",
        "Okwanjula (Kwanjula) mukolo gwa buwangwa mu Buganda ogw'okutongoza omwami mu famire y'omukyala. Ku mukolo guno, omwami n'abantu be baleeta ebirabo, abogezi ne boogera mu ngeri y'ekitiibwa, era abazadde ne bakkiriza obufumbo mu buwangwa.",
        "What is a Kwanjula ceremony in Buganda?",
        "Kwanjula is the traditional Buganda introduction ceremony where the bride formally introduces her groom and his delegation to her family, complete with spokespeople, cultural gifts, and parental blessing.",
    ),
    (
        "Ensonga lwaki Abaganda balina emiziro n'ebika ye eruwa?",
        "Ebika n'emiziro mu Buganda binyweza obumu, enkolagana y'abantu, n'okwewala okufumbiriganwa ab'oluganda olumu (ow'ekika kye kimu). Era buli kika kirina omuziro gwakyo n'obuvunaanyizibwa mu buwangwa bw'Obwakabaka.",
        "Why are clans (ebika) and totems (emiziro) important in Buganda?",
        "Buganda's clans (ebika) and totems (emiziro) preserve family lineage, foster community identity, prevent marriage within the same clan, and define traditional cultural roles.",
    ),
    (
        "Enjawulo eri wakati wa 'Oli otya' ne 'Muli mutya' ye eruwa?",
        "'Oli otya?' kikozesebwa ng'obuuza omuntu omu (How are you?). 'Muli mutya?' kikozesebwa ng'obuuza abantu abasukka mu omu (How are you all?), oba oluusi ng'olaga ekitiibwa ekinene.",
        "What is the difference between 'Oli otya' and 'Muli mutya'?",
        "'Oli otya?' is singular ('How are you?' to one person), while 'Muli mutya?' is plural ('How are you all?' to a group).",
    ),
    (
        "Obudde bwa 'Ttoggo' ne 'Ddumbi' mu Uganda butegeeza ki?",
        "'Ttoggo' ye sizoni y'enkuba enkulu etera okutonnya okuva mu March okutuuka mu May, nga abalimi basiga emmere. 'Ddumbi' ye sizoni y'enkuba ey'okubiri etera okubeerawo okuva mu September okutuuka mu November.",
        "What do 'Ttoggo' and 'Ddumbi' mean in Ugandan seasons?",
        "'Ttoggo' is the main rainy season (typically March to May) and 'Ddumbi' is the second rainy season (typically September to November), both key planting seasons across central Uganda.",
    ),
    (
        "Erinnya 'Kato', 'Wasswa', 'Babirye', ne 'Nakato' gava ku ki?",
        "Gano mannya ga balongo mu Buganda: 'Wasswa' ye mulongo omusajja eyasooka okuzaalibwa, 'Kato' ye mulongo omusajja ow'okubiri; 'Babirye' ye mulongo omukazi eyasooka, ate 'Nakato' ye mulongo omukazi ow'okubiri.",
        "What do the Ugandan twin names Wasswa, Kato, Babirye, and Nakato mean?",
        "In Buganda naming tradition, Wasswa (boy) and Babirye (girl) are the firstborn twins, while Kato (boy) and Nakato (girl) are the second-born twins.",
    ),
]

# Translation pairs: (luganda, english, luglish_variant, domain)
TRANSLATION_PAIRS = [
    ("Ntuuse awaka bulungi, webale kunnindirira.", "I have arrived home safely, thank you for waiting for me.", "Ntuuse home safely, thanks for waiting.", "everyday"),
    ("Enkuba etonnya nnyo e Kampala leero, twala omwambalo.", "It is raining heavily in Kampala today, carry a jacket.", "Rain etonnya nnyo mu Kampala today, carry a jacket.", "weather"),
    ("Nnyamba ompe amazzi ag'okunywa agabuguma.", "Please give me some warm drinking water.", "Please mpa warm drinking water.", "everyday"),
    ("Tujja kusisinkana enkya ku makya e Wandegeya.", "We will meet tomorrow morning in Wandegeya.", "Tujja meetinga enkya morning e Wandegeya.", "planning"),
    ("Omuwendo gw'ekintu kino guli ssente mmeka?", "How much does this item cost?", "Price ya kino eri ssente mmeka?", "market"),
    ("Nsonyiwa, nabadde mu lukiiko ne sisobola kukwata ssimu.", "Sorry, I was in a meeting and could not pick up the phone.", "Sorry, nabadde mu meeting ne sisobola okukwata call.", "work"),
    ("Bambi sindikira ekiwandiiko ekyo ku WhatsApp.", "Please send me that document on WhatsApp.", "Please nsendira that document ku WhatsApp.", "tech"),
    ("Amasannyalaze gagenze mu kitundu kyaffe akawungeezi kano.", "Power has gone out in our area this evening.", "UMEME egenze mu area yaffe this evening.", "everyday"),
    ("Leka tukolere awamu tumale omulimu guno mangu.", "Let us work together so we finish this task quickly.", "Let's work together tumale this task fast.", "work"),
    ("Nnina obuzibu ku ssimu yange, bbaatule egwa mangu.", "I have a problem with my phone, the battery drains quickly.", "Nnina issue ku phone yange, battery edraininga fast.", "tech"),
    ("Webale nnyo olw'obuyambi bwo, Katonda akuwe omukisa.", "Thank you very much for your help, may God bless you.", "Thanks a lot for your help, Katonda akuwe omukisa.", "polite"),
    ("Nzija kugenda e Mukono ku Lwomukaaga okulaba bazadde bange.", "I am going to Mukono on Saturday to visit my parents.", "Ngenda e Mukono on Saturday okulaba parents bange.", "travel"),
    ("Emmeeza eno nnungi nnyo, naye omuwendo gwayo munene.", "This table is very nice, but its price is high.", "This table nnungi nnyo, but price yayo eri high.", "market"),
    ("Toli wekka, tujja kugonjoola ekizibu kino awamu.", "You are not alone, we will solve this problem together.", "Toli wekka, tujja solvinga this problem together.", "support"),
    ("Nsaba ompe ebbaluwa eraga nti nsasudde ssente z'ennyumba.", "Please give me a receipt showing I paid the house rent.", "Please mpa receipt eraga nti nsasudde rent.", "business"),
    ("Boda-boda okuva e Ntinda okutuuka mu kibuga etwala eddakiika abiri.", "A boda-boda from Ntinda to the city center takes twenty minutes.", "Boda from Ntinda to town etwala 20 minutes.", "travel"),
    ("Nsoma bya kompyuta era njagala okuzimba pulogulaamu ez'oku ssimu.", "I study computer science and I want to build mobile applications.", "Nsoma computer science era njagala okubuildinga mobile apps.", "tech"),
    ("Omutwe gunduma okuva ku makya, njagala kugenda mu ddwaliro.", "My head has been aching since morning, I want to go to the clinic.", "Nnina headache okuva morning, njagala okugenda ku clinic.", "health"),
    ("Teeka essimu ku mutendera gw'okutereka amaanyi ng'otambula.", "Put the phone on battery saver mode while traveling.", "Teeka phone ku battery saver nga otambula.", "tech"),
    ("Siyinza kukkiriza kino nga sinnasooka kukyegendereza.", "I cannot agree to this before reviewing it carefully first.", "Sisobola kukkiriza kino nga sinnasooka kukireviewing.", "work"),
    ("Mbadde nnoonya edduuka eritunda ebitabo by'abayizi.", "I have been looking for a shop that sells student textbooks.", "Mbadde nnoonya shop etunda student textbooks.", "everyday"),
    ("Tulina okukuuma ebintu byaffe nga bya kyama ku ssimu.", "We must keep our data private on the phone.", "Tulina okukuuma data yaffe private ku phone.", "tech"),
    ("Emmere eno ewooma nnyo, webale kufumba bulungi.", "This food is very delicious, thank you for cooking so well.", "This food ewooma nnyo, thanks for cooking well.", "everyday"),
    ("Lwaki entambula erwawo nnyo ku luguudo lw'e Jinja leero?", "Why is traffic so slow on Jinja Road today?", "Lwaki traffic eri slow nnyo ku Jinja Road leero?", "travel"),
    ("Nkyalina omulimu munene gw'okumaliriza nga wiiki tennaggwaako.", "I still have a big task to finish before the week ends.", "Nkyalina big task y'okumaliriza before week eggweeko.", "work"),
    ("Tujja kusasula ku Mobile Money nga omulimu guwedde.", "We will pay via Mobile Money once the work is complete.", "Tujja payinga ku Mobile Money nga work ewedde.", "business"),
    ("Buli nkya ndya amagi abiri n'ekikopo kya caayi.", "Every morning I eat two eggs and a cup of tea.", "Every morning ndya 2 eggs ne cup ya tea.", "everyday"),
    ("Oyinza okunnyonnyola ekigambo kino mu ngeri ennyangu?", "Can you explain this word in a simple way?", "Osobola okunnyonnyola this word mu ngeri ennyangu?", "education"),
    ("Enkolagana ennungi yeetaaga obwesimbu n'okuwuliziganya.", "Good collaboration requires honesty and communication.", "Good teamwork yeetaaga honesty n'okuwuliziganya.", "work"),
    ("Mpaayo eddakiika ttaano zokka nzije tukubaganye ebirowoozo.", "Give me just five minutes and I will come so we discuss.", "Mpa 5 minutes zokka nzije twogereko.", "work"),
    ("Abayizi baffe bakola bulungi nnyo mu kubala n'okukola pulogulaamu.", "Our students are doing very well in mathematics and programming.", "Students baffe bakola bulungi nnyo mu math ne coding.", "education"),
    ("Teri mutimbagano wano, naye Ramesses asigala akola bulungi.", "There is no internet here, yet Ramesses still works well.", "Tewali internet wano, but Ramesses asigala akola offline.", "tech"),
    ("Genda butereevu oluvannyuma okyuke ku ddyo ku ttaala.", "Go straight then turn right at the traffic lights.", "Genda straight then okyuke ku right ku traffic lights.", "travel"),
    ("Nsanyuse nnyo okukulaba oluvannyuma lw'ebbanga eddene.", "I am very happy to see you after a long time.", "Nsanyuse nnyo okukulaba after a long time.", "polite"),
    ("Tereka ebitundu abiri ku buli kikumi ku musaala gwo buli mwezi.", "Save twenty percent of your salary every month.", "Savinga 20% ya salary yo every month.", "business"),
    ("Kola akabokisi k'ebintu by'ogenda okugula nga tonnagenda mu katale.", "Make a list of the items you will buy before going to the market.", "Kola list y'ebintu by'ogenda okugula before ogende mu market.", "market"),
    ("Bw'oba oyagala okukyusa ennamba y'ekyama, genda mu nteekateeka.", "If you want to change the password, go to settings.", "Bw'oba oyagala okuchanginga password, genda mu settings.", "tech"),
    ("Abaana baddayo ku ssomero ku Mmande ejja.", "The children are returning to school next Monday.", "Kids baddayo ku school next Monday.", "everyday"),
    ("Kino kye kitabo kye nabadde nnoonya okumala wiiki bbiri.", "This is the book I have been looking for over the past two weeks.", "Kino kye book kye nabadde nnoonya for 2 weeks.", "education"),
    ("Olukungaana lwatandise ku ssaawa ssatu ez'enkya ne luggwa ku mukaaga.", "The meeting started at 9:00 AM and ended at 12:00 PM.", "Meeting yatandise 9am ne eggwa 12pm.", "work"),
]

# Technical & coding Q&A seeds
TECH_TOPICS = [
    (
        "Python list ne tuple byawukana bitya?",
        "Mu Python, **list** (`[1, 2, 3]`) esobola okukyusibwa (mutable) — oyinza okugattako oba okuggyako ebintu. Ate **tuple** (`(1, 2, 3)`) tekyusibwa (immutable) ng'emaze okutondebwa, era etera okuba ey'amangu n'okukozesa memory ntono.\n\n```python\nmy_list = [10, 20]\nmy_list.append(30)   # Ekola\n\nmy_tuple = (10, 20)  # Tekyusibwa\n```",
        "Difference ya Python list ne tuple ye eruwa?",
        "Mu Python, **list** (`[1, 2, 3]`) eri mutable (osobola oku-append oba oku-edit), ate **tuple** (`(1, 2, 3)`) eri immutable (tekyusibwa once created) era ekozesa RAM ntono.\n\n```python\nitems = ['matooke', 'rice']\nitems.append('beans')\ncoords = (0.3476, 32.5825)  # Kampala lat/lon\n```",
    ),
    (
        "Nnyinza ntya okutereka data y'essimu yange obutaggwaawo mangu?",
        "Okukendeeza ku data egenda ku ssimu:\n1. Ggyawo auto-download ya vidiyo n'ebifaananyi mu WhatsApp Settings.\n2. Kola ku **Data Saver** mu Android Settings.\n3. Koma ku apps ezikola mu background (Background data).\n4. Kozesa offline apps nga Ramesses n'okudownloadinga maapu za offline.",
        "Nnyinza ntya okusavinga mobile data ku Android yange?",
        "Okusavinga bundles ku Android:\n1. Turn off auto-download ya videos/photos mu WhatsApp.\n2. On **Data Saver** mu Settings → Network.\n3. Restrict background data ku social media apps.\n4. Kozesa offline tools nga Ramesses ne offline maps.",
    ),
    (
        "Git commit ne git push byawukana bitya?",
        "`git commit` etereka enkyukakyuka zo mu repository eri **ku kompyuta yo** (local history). Ate `git push` esindika commits ezo okugenda ku server eri ku mutimbagano nga GitHub.\n\n```bash\ngit add .\ngit commit -m \"Add Luganda parser\"\ngit push origin main\n```",
        "Git commit ne git push byawukana bitya?",
        "`git commit` esavinga changes mu **local** git history ku laptop yo, ate `git push` ezisindika ku remote server nga GitHub.\n\n```bash\ngit add .\ngit commit -m \"Fix bug\"\ngit push origin main\n```",
    ),
    (
        "SQL SELECT n'ekigambo WHERE bikola bitya?",
        "`SELECT` esoma amakulu okuva mu table ya database, ate `WHERE` esengejja ennyiriri (rows) ezituukana n'akakwakkulizo ko.\n\n```sql\nSELECT name, price\nFROM products\nWHERE price <= 10000;\n```",
        "SQL SELECT ne WHERE bikola bitya?",
        "`SELECT` eronda columns z'oyagala mu table, ate `WHERE` efilteringira rows ezituukana ne condition yo.\n\n```sql\nSELECT title, body\nFROM notes\nWHERE title LIKE '%rent%';\n```",
    ),
    (
        "Kotlin val ne var byawukana bitya?",
        "Mu Kotlin, `val` etegeeza ekintu ekitakyuka reference (read-only, nga `final` mu Java), ate `var` etegeeza variable esobola okukyusibwa omuwendo gwayo.\n\n```kotlin\nval city = \"Kampala\" // Tekyusibwa\nvar count = 0\ncount += 1           // Ekyusibwa\n```",
        "Mu Kotlin difference ya val ne var ye eruwa?",
        "`val` eri read-only (tekyusibwa once assigned), ate `var` eri mutable (osobola okugichanginga later). Best practice mu Kotlin kwe kukozesa `val` buli we kisoboka.\n\n```kotlin\nval appName = \"Ramesses\"\nvar retries = 0\nretries++\n```",
    ),
    (
        "AI ekolera ku ssimu awatali mutimbagano (offline AI) ekola etya?",
        "Offline AI etereka fayiro ya model (nga GGUF eyakendeezeddwa mu 4-bit) butereevu mu storage y'essimu. Bw'obuuza ekibuuzo, processor ya ssimu yo (CPU/NPU) y'ekola okubala kwonna awatali kusindika bintu byo ku server yonna — kino kikuwa obukuumi bw'ebyama, tekyetaaga bundles, era kikola buli wamu.",
        "Offline AI ku phone ekola etya awatali internet?",
        "Model weights zibeera zitereddwa mu storage ya phone yo (compressed mu 4-bit GGUF). Bw'osendinga message, CPU ya phone yo y'erunninga inference locally — tewali data egenda mu cloud, tewali bundles zeetaagisa, era privacy yo ebeera 100% safe.",
    ),
    (
        "Nnyinza ntya okuwandiika loop ennyangu mu Python?",
        "Osobola okukozesa `for` loop okutambula ku bintu biri mu list oba range:\n\n```python\nplaces = [\"Ntinda\", \"Wandegeya\", \"Kikuubo\"]\nfor place in places:\n    print(\"Tukyalidde:\", place)\n```",
        "Mpa example ya for loop mu Python.",
        "Laba example ennyangu ya `for` loop mu Python:\n\n```python\nprices = [5000, 12000, 8000]\ntotal = 0\nfor p in prices:\n    total += p\nprint(\"Total UGX:\", total)\n```",
    ),
    (
        "JSON kye ki era lwaki ekozesebwa nnyo mu apps?",
        "JSON (JavaScript Object Notation) ngeri nnyangu ey'okuwandiika data mu keys ne values esomeka eri abantu ne kompyuta. Etera okukozesebwa mu APIs, tool calling, n'okutereka settings:\n\n```json\n{\"name\": \"Kato\", \"city\": \"Kampala\", \"active\": true}\n```",
        "JSON kye ki era ekozesebwa wa?",
        "JSON format ennyangu eya key-value data ekozesebwa mu APIs, config files, ne AI tool calls kubanga lightweight era easy okusoma:\n\n```json\n{\"tool\": \"set_alarm\", \"hour\": 7, \"minute\": 0}\n```",
    ),
    (
        "Nnyinza ntya okukuuma bbaatule y'essimu yange emale ebbanga eddene?",
        "Okukuuma bbaatule y'essimu emale emyaka mingi:\n1. Weewale okugireka okugwa ku 0% buli lunaku — gichaginge ng'eri wakati wa 20% ne 80%.\n2. Tokozesa charger embi oba ezibugumya ennyo essimu.\n3. Kendeeza ku brightness y'ekirabirwamu (screen) n'okuggyawo Bluetooth/GPS bw'otabikozesa.",
        "Nkole ntya okukuuma battery health ya phone yange?",
        "Tips z'okukuuma battery health:\n1. Keep charge wakati wa 20% ne 80% buli we kisoboka.\n2. Weewale okukozesa phone ng'echaginga mu bbugumu ennyo.\n3. Kozesa charger ennungi ate oggyeeko GPS/hotspot bw'otabikozesa.",
    ),
    (
        "HTTP status code 200, 404, ne 500 zitegeeza ki?",
        "- **200 OK:** Okusaba kwo kuyiseemu bulungi.\n- **404 Not Found:** Ekintu oba URL gy'onoonya tekiriiwo ku server.\n- **500 Internal Server Error:** Server efunye obuzibu munda mu pulogulaamu yaayo.",
        "HTTP 200, 404, ne 500 zitegeeza ki?",
        "- **200 OK:** Request ekoze bulungi.\n- **404 Not Found:** Page oba endpoint teriiyo.\n- **500 Internal Server Error:** Server y'efunye crash oba bug munda.",
    ),
    (
        "RAM ne Storage ku ssimu oba kompyuta byawukana bitya?",
        "**RAM** ye memory ey'ekiseera ekimpi ekwata apps n'ebintu by'oli kukozesa kati (bw'oggyako essimu, byonna byerabira). **Storage** (ROM/SSD) ye tterekero ery'olubeerera erikuuma ebifaananyi, apps, n'ebiwandiiko byo wadde ng'essimu eggyiddwako.",
        "Difference ya RAM ne Storage ku phone ye eruwa?",
        "**RAM** memory eya temporary ekwata active apps ne AI models ng'obikozesa — gy'ekoma okuba ennene, phone gy'ekoma okuba smooth. **Storage** ye space etereka photos, apps, ne files zo permanently.",
    ),
    (
        "Nnyinza ntya okukola backup y'ebiwandiiko byange awatali kubifiirwa?",
        "Goberera etteeka lya **3-2-1**: beera ne kopi ssatu (3) ez'ebintu ebikulu, ku biterekero bibiri eby'enjawulo (2 — okugeza essimu + memory card oba laptop), ne kopi emu mu kifo ekirala. Era kakasa nti otandika okukozesa password engumu.",
        "Nnyinza ntya okubackinga up files zange safely?",
        "Kozesa **3-2-1 rule**: kuuma copies 3 z'ebintu ebikulu, ku devices 2 ez'enjawulo (nga phone + flash/laptop), ne backup emu eyawukanye. Bw'oba ku Ramesses, notes zo zibeera ku device yo locally.",
    ),
    (
        "Python dictionary ekola etya?",
        "Python `dict` etereka data mu **key: value** pairs, kino kiyamba okunoonya amakulu amangu:\n\n```python\nprices = {\"matooke\": 25000, \"rice\": 6000}\nprint(prices[\"matooke\"])  # 25000\n```",
        "Python dictionary ekola etya? Mpa quick example.",
        "`dict` mu Python etereka key-value pairs ne lookup ya O(1):\n\n```python\nshop = {\"sugar\": 4500, \"beans\": 5000}\nshop[\"oil\"] = 9000\nprint(shop.get(\"sugar\"))\n```",
    ),
    (
        "REST API kye ki mu bigambo ebyangu?",
        "REST API ye nkolagana wakati wa app (client) ne server ng'ekozesa HTTP commands nga `GET` (okusoma), `POST` (okutonda ekintu ekipya), `PUT` (okukyusa), ne `DELETE` (okusangula), era etera okuddamu mu JSON.",
        "Explain REST API mu simple Luglish.",
        "REST API ye bridge wakati wa app yo ne backend server ng'ekozesa HTTP methods (`GET`, `POST`, `PUT`, `DELETE`) ne JSON responses.",
    ),
    (
        "Git branch kye ki era lwaki kikulu?",
        "`git branch` ekusobozesa okukola ku kintu ekipya oba okutereeza bug mu layini eyawukanye awatali kwonoona koodi enkulu eri ku `main`:\n\n```bash\ngit checkout -b feature/luganda-chat\n```",
        "Lwaki tulina okukozesa git branches?",
        "Git branches zikuyamba okutestingira new features separately awatali kubakinga `main` branch:\n\n```bash\ngit switch -c fix/alarm-parser\n```",
    ),
    (
        "Quantization ya AI (nga 4-bit GGUF) ekola ki?",
        "Quantization ekendeeza obuwanvu bw'ennamba ezikola model ya AI (okuva ku 16-bit okutuuka ku 4-bit). Kino kikendeeza sayizi ya fayiro emirundi nga ena (4×) ne RAM eyeetaagisa, essimu entono n'esobola okuddukanya AI awatali mutimbagano.",
        "What does 4-bit GGUF quantization do ku AI models?",
        "4-bit quantization compresses model weights okuva ku FP16 okutuuka ku 4-bit integers — cutting file size ne RAM usage by ~4× so models zirunninge smoothly offline ku consumer phones.",
    ),
    (
        "SQL JOIN ekola ki?",
        "SQL `JOIN` egatta tables bbiri mu database ng'esinzira ku column efaanagana (nga `user_id`):\n\n```sql\nSELECT c.title, m.body\nFROM conversations c\nJOIN chat_messages m ON c.id = m.conversation_id;\n```",
        "SQL INNER JOIN ekola etya?",
        "`INNER JOIN` egatta matching rows okuva mu tables bbiri ng'ekozesa foreign key:\n\n```sql\nSELECT o.id, u.name\nFROM orders o\nJOIN users u ON o.user_id = u.id;\n```",
    ),
    (
        "Password engumu ebeera etya?",
        "Password engumu erina okuba n'ennukuta ezisukka mu 12, ng'egatta ennukuta ennene, entono, ennamba, n'obubonero. Weewale okukozesa erinnya lyo, omwaka gw'okuzaalibwa, oba `123456`, era tokozese password emu ku buli mukutu.",
        "Tips z'okukola strong password?",
        "Use 12+ characters (or a 4-word passphrase), mix uppercase/lowercase/numbers/symbols, never reuse passwords across sites, and enable 2FA where possible.",
    ),
    (
        "Kotlin data class ekola ki?",
        "`data class` mu Kotlin ekukolera mu bwangu `equals()`, `hashCode()`, `toString()`, ne `copy()` awatali kuziwaandiika na mukono:\n\n```kotlin\ndata class Note(val id: Long, val title: String, val body: String)\n```",
        "Lwaki bakozesa Kotlin data class?",
        "`data class` auto-generates `equals`, `hashCode`, `toString`, ne `copy` — perfect for models ne UI state:\n\n```kotlin\ndata class Reminder(val title: String, val hour: Int, val minute: Int)\n```",
    ),
    (
        "Android permissions zikola zitya okukuuma obukuumi bw'omukozesa?",
        "Android ekaka apps okusaba olukusa lw'omukozesa (runtime permissions) nga tezinnafikirira ebintu ebikulu nga Contacts, Camera, oba Notifications. App ennungi esaba olukusa lwe yeetaaga lwokka era ekola awatali `INTERNET` bw'eba ya offline.",
        "How do Android runtime permissions protect users?",
        "Android requires apps to request sensitive permissions (`READ_CONTACTS`, `CAMERA`, `POST_NOTIFICATIONS`) explicitly when needed — and you can revoke any permission anytime in System Settings.",
    ),
]


def fmt_ugx(n: int) -> str:
    return f"{n:,} UGX"


def make_record(
    register: str,
    category: str,
    messages: list[dict[str, str]],
    turn_type: str = "single_turn",
) -> dict[str, Any]:
    full_msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
    first_user = next(m["content"] for m in messages if m["role"] == "user")
    return {
        "register": register,
        "category": category,
        "turn_type": turn_type,
        "user_prompt": first_user,
        "messages": full_msgs,
        "needs_native_review": True,
    }


# ---------------------------------------------------------------------------
# Category 1: Kampala Everyday Multi-Turn Dialogues (~1,000 rows)
# ---------------------------------------------------------------------------
def gen_kampala_dialogues(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    greetings_lg = [
        ("Wasuze otya nnyo!", "Nsuze bulungi nnyo! Ggwe wasuze otya? Nnyinza kukuyamba ntya leero?"),
        ("Osiibye otya nnyo!", "Nsiibye bulungi nnyo, webale kubuuza! Olunaku lwo lutambudde lutya?"),
        ("Gyebale ko!", "Webale nnyo! Oli otya leero, kiki kye tuyinza okukolako awamu?"),
        ("Oli otya mukwano?", "Ndi bulungi nnyo, webale! Ggwe oli otya? Mbuulira kye weetaaga nkuyambe."),
        ("Ssebo, ndi wano nkusaba obuyambi.", "Ndi mwetegefu okukuyamba! Mbuulira ekizibu oba omulimu gw'olina tulabe engeri y'okugugonjoola."),
    ]
    greetings_luglish = [
        ("Oli otya, morning!", "Nsuze bulungi nnyo! Good morning — nkuyambe ntya leero?"),
        ("Webale mulimu, how are you?", "Ndi bulungi nnyo, thanks! Kiki kye tuyinza okukolako today?"),
        ("Yo Ramesses, oli online?", "Ndi wano — era nkola 100% offline ku phone yo! Mbuulira kye weetaaga."),
        ("Osiibye otya today?", "Nsiibye bulungi nnyo! How has your day been? Nnyinza kukuyamba ku ki?"),
        ("Bannange, leero ntaddemu akazito.", "Nkwesigira maanyi! Mbuulira kiki ekikukooyezza tulabe bwe tuyinza okukendeeza ku mulimu oba okugutegeka obulungi."),
    ]

    followups_lg = [
        (
            "Njagala okutegeka olunaku lwange e {place} naye nnina emirimu mingi.",
            "Leka tukole enteekateeka ennyangu ey'olunaku lwo e {place}: 1) Tandika n'emirimu ebiri egisinga obukulu ku makya ng'okyali n'amaanyi. 2) Funa akaseera k'okuwummulako emisana. 3) Sembyayo obubaka n'emirimu emigonvu akawungeezi. Omulimu ki ogusinga okwetaaga amangu?",
        ),
        (
            "Enkuba erabika egenda kutonnya nga ngenda e {place}.",
            "Bwe kiba bwe kityo, kirungi osimbule bukyali ng'entambula tennazibikira, otwale omwambalo oba manvuli, era okakase nti essimu yo erina bbaatule emala nga tonnafuluma okugenda e {place}.",
        ),
        (
            "Nkooye nnyo oluvannyuma lw'olugendo okuva e {place} okudda e {place2}.",
            "Gyebale lugendo! Entambula wakati wa {place} ne {place2} esobola okukooya nnyo. Nywa amazzi agamala, wummulako eddakiika nga abiri, era emirimu egitali gya mangu gigirekere enkya.",
        ),
        (
            "Nnina okusisinkana {name} e {place} leero ku makya.",
            "Kirungi nnyo! Kakasa nti otegese bye mugenda okwogerako nga tonnagenda, osimbule bukyali okwewala akalippagano k'ebidduka, era ojjuze akabubaka eri {name} ng'osimbula okugenda e {place}.",
        ),
        (
            "Amasannyalaze gagenze wano e {place} ate nnina omulimu gw'okumaliriza.",
            "Kino kibaawo oluusi e {place}. Teeka essimu oba laptop yo ku battery saver, kendeeza brightness, tandika n'ebitundu by'omulimu ebitetaaga mutimbagano (nga okuwandiika oba okutegeka notes), era tereka omulimu gwo buli kiseera.",
        ),
    ]

    followups_luglish = [
        (
            "Traffic okuva e {place} okutuuka e {place2} eri bad nnyo leero.",
            "Eyo route ya {place}–{place2} etera okuba ne jam mu rush hour! Bw'oba tosobola kwewala lugendo, check alternative back-roads oba okole quick voice/text updates eri abakulinze obutalowooza nti obasuuliridde.",
        ),
        (
            "Njagala ku-planinga weekend yange e {place} ku budget entono.",
            "Smart idea! Ku budget entono e {place}: 1) Fumbira awaka oba ogule emmere ennungi mu katale mu kifo kya restaurants ez'ebbeeyi. 2) Salawo ku kintu kimu ekikulu eky'okukola ne mikwano gyo. 3) Teeka limit ya UGX gy'otoyisaamu.",
        ),
        (
            "Ndi ku campus e {place} naye ndi overwhelmed ne assignments za {name} ne group yaffe.",
            "Toggwaamu maanyi — yawulamu omulimu mu bitundu bitono. Wandiika assignments zonna ne deadlines zaazo, tandika n'eyo erina deadline esembera, era mugabane ebitundu ne {name} mu group yammwe.",
        ),
        (
            "UMEME egenze e {place} ate battery yange eri ku 25%.",
            "Quick steps okukuuma battery e {place}: 1) On Battery Saver mode. 2) Lower brightness ku 20%. 3) Ggyako hotspot, Bluetooth, ne GPS. 4) Maliriza messages ez'amangu kati nga battery tekinaggwaawo.",
        ),
        (
            "Ndi mu {place} nnoonya tips z'okugula ebintu mu {place2} nga sinyagiddwa.",
            "Okugula bulungi mu {place2}: 1) Buuza prices mu maduuka nga asatu nga tonnasasula. 2) Kola list y'ebyo byokka bye weetaaga. 3) Kebera quality n'ebbanga ly'ekintu (expiry date) nga tonnavaawo.",
        ),
    ]

    # Single-turn Kampala lifestyle scenarios
    single_lg = [
        ("Mpa amagezi asatu ag'okutereka ssente ku musaala omutono e {place}.",
         "Amagezi asatu ag'okutereka ssente e {place}:\n1. **Tereka ng'omaze okufuna:** Nga tonnasaasaanya, yawulawo waakiri 10%–20% oziteeke awatatuukika mangu.\n2. **Wandiika buli ky'osaasaanya:** Okumanya ssente gy'ezigenda (entambula, emmere, bundles) kiyamba okusala ku bitali bikulu.\n3. **Fumbira awaka:** Okugula mu katale n'okufumba kikekkereza ssente nnyingi buli mwezi."),
        ("Nkole ntya okwewala okutuuka ekikeerezi ku mulimu e {place}?",
         "Okutuuka mu budde e {place}:\n1. Tegeka engoye n'ensawo yo ekiro nga tonnaba kwebaka.\n2. Simbula eddakiika 20–30 nga obudde bw'akalippagano tebunnakwata.\n3. Teekawo alarm emu ey'okuzuukuka n'eyokubiri ey'okusimbula."),
        ("Nnyinza ntya okutandika akabizinensi akatono e {place} ne ssente ntono?",
         "Okutandika bizinensi entono e {place}:\n1. Tandika n'ekizibu abantu b'e {place} kye balina buli lunaku (emmere, obuweereza, oba ebintu by'awaka).\n2. Salawo ku budget entono ate otandike mpola nga topanze ssente za bbanja nnene.\n3. Wandiika buli ntambula ya ssente (ezijja n'ezifuluma) buli lunaku omanye amagoba amatuufu."),
        ("Mpa amagezi g'okusoma obulungi ng'ebigezo bisembera e {place}.",
         "Okwetegekera ebigezo obulungi:\n1. Kozesa engeri ya **Pomodoro** (soma eddakiika 25, wummuleko 5).\n2. Kola ebibuuzo eby'emyaka egyayita (past papers) mu kifo ky'okusoma notes zokka.\n3. Webake amasaawe agamala ekiro — obwongo bukwata bulungi nga buwummudde."),
        ("Omuvubuka e {place} ayinza atya okwekuuma obulamu obulungi buli lunaku?",
         "Okukuuma obulamu obulungi:\n1. Nywa amazzi amayonjo agamala buli lunaku.\n2. Lya emmere erimu enva endiirwa, ebibala, n'ebijanjaalo.\n3. Tambula oba okole dduyiro waakiri eddakiika 30 buli lunaku era weebake ekimala."),
    ]

    single_luglish = [
        ("Nnyinza ntya okumanaginga time yange bulungi nga nkola side project e {place}?",
         "Okubalancinga work ne side project e {place}:\n1. Lockinga **1 hour** buli makya oba akawungeezi ku project yo awatali distractions.\n2. Teeka goal emu entono buli lunaku mu kifo ky'okugezaako okukola byonna omulundi gumu.\n3. Kozesa weekend okumaliriza tasks ennene ate owummuleko okwewala burnout."),
        ("Tips z'okutandika online shop mu {place} nga nkozesa WhatsApp Business?",
         "Okutandika WhatsApp Business shop mu {place}:\n1. Kola **Catalog** ennyonjo erina clear photos ne prices mu UGX.\n2. Teekawo quick replies z'ebibuuzo ebisinga okubuuzibwa (location, delivery fees, payment).\n3. Delivera mu budde — trust y'ekuleetera referrals e {place}."),
        ("How do I stay productive e {place} nga traffic ne noise bingi?",
         "Okusigala productive e {place}:\n1. Kola deep work ku makya bukyali nga noise tekinnayingira.\n2. Downloadinga docs zo offline osobole okukola ne bwe mubeera mu jam oba awatali network.\n3. Yawulamu tasks zo mu steps ntoto ezimalirizibwa mu 15–20 minutes."),
        ("Nnyinza ntya okufuna internship ya tech mu {place}?",
         "Okufuna tech internship mu {place}:\n1. Zimba projects 2–3 ezirabika ku GitHub (nga mobile app, web tool, oba data script).\n2. Kola CV ya page emu ennyonjo eraga skills zo n'ebyo by'ozimbye.\n3. Connectinga ne tech communities e {place} (GDG, meetups, startups) era osindike applications ezirina obubaka obw'omulamwa."),
        ("Mpa quick tips z'okukendeeza ku stress ya work mu {place}.",
         "Okukendeeza ku work stress:\n1. Wandiika tasks zonna ku lupapula — by'olaba ku mutwe bibuzaabuza okusinga ebiwandiike.\n2. Malawo task emu emu, weewale multitasking.\n3. Funa break ya 10 minutes otambuleko ebweru era onywe amazzi."),
    ]

    # Generate multi-turn dialogues (Luganda & Luglish) with distinct opening contexts
    for g_idx, (gu, ga) in enumerate(greetings_lg):
        for f_idx, (fu, fa) in enumerate(followups_lg):
            for _ in range(16):
                p1, p2 = rng.sample(KAMPALA_PLACES, 2)
                name = rng.choice(UG_NAMES)
                msgs = [
                    {"role": "user", "content": f"{gu} Nze {name}, ndi e {p1}."},
                    {"role": "assistant", "content": f"{ga}"},
                    {"role": "user", "content": fu.format(place=p1, place2=p2, name=name)},
                    {"role": "assistant", "content": fa.format(place=p1, place2=p2, name=name)},
                ]
                rows.append(make_record("luganda", "kampala_dialogue", msgs, turn_type="multi_turn"))

    for g_idx, (gu, ga) in enumerate(greetings_luglish):
        for f_idx, (fu, fa) in enumerate(followups_luglish):
            for _ in range(16):
                p1, p2 = rng.sample(KAMPALA_PLACES, 2)
                name = rng.choice(UG_NAMES)
                msgs = [
                    {"role": "user", "content": f"{gu} Nze {name} okuva e {p1}."},
                    {"role": "assistant", "content": ga},
                    {"role": "user", "content": fu.format(place=p1, place2=p2, name=name)},
                    {"role": "assistant", "content": fa.format(place=p1, place2=p2, name=name)},
                ]
                rows.append(make_record("luglish", "kampala_dialogue", msgs, turn_type="multi_turn"))

    # Add single-turn Kampala lifestyle rows
    for place in KAMPALA_PLACES:
        for u_tpl, a_tpl in single_lg:
            rows.append(make_record("luganda", "kampala_dialogue", [
                {"role": "user", "content": u_tpl.format(place=place)},
                {"role": "assistant", "content": a_tpl.format(place=place)},
            ]))
        for u_tpl, a_tpl in single_luglish:
            rows.append(make_record("luglish", "kampala_dialogue", [
                {"role": "user", "content": u_tpl.format(place=place)},
                {"role": "assistant", "content": a_tpl.format(place=place)},
            ]))

    rng.shuffle(rows)
    return rows[:1120]


# ---------------------------------------------------------------------------
# Category 2: Proverbs (Engero) & Buganda/Ugandan Culture (~760 rows)
# ---------------------------------------------------------------------------
def gen_proverbs_culture(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    lg_proverb_prompts = [
        "Olugero luno lutegeeza ki: '{p}'?",
        "Nnyonnyola amakulu g'olugero lw'Oluganda: '{p}'.",
        "Omuntu bw'agamba nti '{p}', aba ategeeza ki?",
        "Tugambe ekyokuyiga ekiri mu lugero: '{p}'.",
        "Olugero '{p}' lutuyigiriza ki mu bulamu obwa bulijjo?",
        "Bambi nnyonnyola olugero '{p}' mu bufunze.",
        "Mu Luganda, olugero '{p}' lulina makulu ki?",
        "Nnyinza ntya okukozesa olugero '{p}' mu mboozi?",
        "Wandiika amakulu g'olugero '{p}' n'ekyokulabirako.",
        "Kiki ky'oyiga okuva mu lugero '{p}'?",
    ]
    luglish_proverb_prompts = [
        "Meaning ya Luganda proverb '{p}' ye eruwa?",
        "Explain '{p}' mu bufunze please.",
        "Omuntu bw'akugamba nti '{p}', what does that mean?",
        "What is the lesson mu lugero '{p}'?",
        "Nnyonnyola proverb '{p}' in English ne Luganda.",
        "Can you translate and explain '{p}'?",
        "Olugero '{p}' lutegeeza ki in everyday life?",
        "Mpa English meaning ya '{p}'.",
        "How does '{p}' apply ku work ne business?",
        "Explain this Luganda saying: '{p}'.",
    ]

    for p, lit, exp_lg, exp_en in PROVERBS:
        for tpl in lg_proverb_prompts:
            ans = f"**'{p}'** kitegeeza nti: {exp_lg}\n\nMu Lungereza: *\"{lit}\"* — {exp_en}"
            rows.append(make_record("luganda", "proverbs_culture", [
                {"role": "user", "content": tpl.format(p=p)},
                {"role": "assistant", "content": ans},
            ]))
        for tpl in luglish_proverb_prompts:
            ans = f"**'{p}'** literally means *\"{lit}\"*\n\n- **Meaning:** {exp_en}\n- **Mu Luganda:** {exp_lg}"
            rows.append(make_record("luglish", "proverbs_culture", [
                {"role": "user", "content": tpl.format(p=p)},
                {"role": "assistant", "content": ans},
            ]))

    # Cultural Q&A with phrasing variations
    lg_prefixes = ["", "Bambi mbuulira: ", "Nsaba onnyonnyole: ", "Mu buwangwa bwaffe, ", "Mu bufunze, ", "Mbuulira ku kino: "]
    luglish_prefixes = ["", "Quick question: ", "Please explain: ", "Help me understand: ", "Mu bufunze, ", "Hey, "]

    for q_lg, a_lg, q_en, a_en in CULTURAL_QA:
        for pre in lg_prefixes:
            q = (pre + q_lg[0].lower() + q_lg[1:]) if pre else q_lg
            rows.append(make_record("luganda", "proverbs_culture", [
                {"role": "user", "content": q},
                {"role": "assistant", "content": a_lg},
            ]))
        for pre in luglish_prefixes:
            q = (pre + q_en[0].lower() + q_en[1:]) if pre else q_en
            rows.append(make_record("luglish", "proverbs_culture", [
                {"role": "user", "content": q},
                {"role": "assistant", "content": f"{a_en}\n\n*(Mu Luganda: {a_lg})*"},
            ]))

    # Multi-turn proverb request ("Mpa olugero..." -> follow-up "Mpa ekyokulabirako")
    for p, lit, exp_lg, exp_en in PROVERBS:
        for place in rng.sample(KAMPALA_PLACES, 4):
            rows.append(make_record("luganda", "proverbs_culture", [
                {"role": "user", "content": f"Mpa olugero lw'Oluganda oluyamba abantu b'e {place} okukolera awamu oba okugumiikiriza: '{p}'."},
                {"role": "assistant", "content": f"Olugero **'{p}'** lutegeeza nti: {exp_lg}"},
                {"role": "user", "content": "Luvvuunule mu Lungereza mu bufunze."},
                {"role": "assistant", "content": f"Mu Lungereza: *\"{lit}\"* — {exp_en}"},
            ], turn_type="multi_turn"))

            rows.append(make_record("luglish", "proverbs_culture", [
                {"role": "user", "content": f"Nnyonnyola Luganda proverb '{p}' for my team e {place}."},
                {"role": "assistant", "content": f"**'{p}'** (*\"{lit}\"*) — {exp_en}"},
                {"role": "user", "content": "Summarize it in one short Luganda sentence."},
                {"role": "assistant", "content": exp_lg.split(".")[0] + "."},
            ], turn_type="multi_turn"))

    rng.shuffle(rows)
    return rows[:760]


# ---------------------------------------------------------------------------
# Category 3: Verified UGX Business & Everyday Math (~960 rows)
# ---------------------------------------------------------------------------
def gen_ugx_math(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 3A: Market total + change calculation (verified exact integer math)
    notes_denoms = [20000, 50000, 100000, 150000, 200000]
    for _ in range(180):
        item_lg, item_en, unit_lg, unit_en, lo, hi = rng.choice(MARKET_ITEMS)
        price = rng.randrange(lo, hi + 1, 500)
        qty = rng.randint(2, 9)
        total = price * qty
        paid = next((d for d in notes_denoms if d >= total), ((total // 50000) + 1) * 50000)
        change = paid - total
        place = rng.choice(KAMPALA_PLACES)

        # Luganda
        u_lg = f"Bwe ngula {unit_lg} {qty} eza {item_lg} e {place}, buli emu ku {fmt_ugx(price)}, ne nsasula {fmt_ugx(paid)}, omuwendo gwonna guli mmeka era ssente eziddawo ziri mmeka?"
        a_lg = (
            f"1. Omuwendo gwonna: {qty} × {fmt_ugx(price)} = **{fmt_ugx(total)}**.\n"
            f"2. Ssente eziddawo: {fmt_ugx(paid)} − {fmt_ugx(total)} = **{fmt_ugx(change)}**."
        )
        rows.append(make_record("luganda", "ugx_business_math", [
            {"role": "user", "content": u_lg},
            {"role": "assistant", "content": a_lg},
        ]))

        # Luglish
        u_ll = f"Bwe ngula {qty} {unit_en} za {item_en} e {place} at {fmt_ugx(price)} each ne mpa cashier {fmt_ugx(paid)}, total yange eri mmeka ne balance yange?"
        a_ll = (
            f"- **Total:** {qty} × {fmt_ugx(price)} = **{fmt_ugx(total)}**\n"
            f"- **Balance:** {fmt_ugx(paid)} − {fmt_ugx(total)} = **{fmt_ugx(change)}**"
        )
        rows.append(make_record("luglish", "ugx_business_math", [
            {"role": "user", "content": u_ll},
            {"role": "assistant", "content": a_ll},
        ]))

    # 3B: Percentage discount / VAT / savings
    pcts = [5, 10, 12, 15, 18, 20, 25, 30]
    for _ in range(150):
        base = rng.randrange(20000, 1200000, 10000)
        pct = rng.choice(pcts)
        part = (base * pct) // 100
        after_disc = base - part
        after_add = base + part

        if rng.random() < 0.5:
            u_lg = f"Ekintu kigula {fmt_ugx(base)} naye bakisazeeko ebitundu {pct}% ku buli kikumi. Omuwendo omupya guli mmeka?"
            a_lg = (
                f"- Ekisaliddwako ({pct}%): ({pct}/100) × {fmt_ugx(base)} = **{fmt_ugx(part)}**.\n"
                f"- Omuwendo omupya: {fmt_ugx(base)} − {fmt_ugx(part)} = **{fmt_ugx(after_disc)}**."
            )
            u_ll = f"Item egula {fmt_ugx(base)} but erina discount ya {pct}%. Nsaba okubala final price mu UGX."
            a_ll = (
                f"- **Discount ({pct}%):** {fmt_ugx(part)}\n"
                f"- **Final price:** {fmt_ugx(base)} − {fmt_ugx(part)} = **{fmt_ugx(after_disc)}**"
            )
        else:
            u_lg = f"Bwe wabaako omusolo gwa {pct}% ku muwendo gwa {fmt_ugx(base)}, ssente zonna awamu zibeera mmeka?"
            a_lg = (
                f"- Omusolo ({pct}%): ({pct}/100) × {fmt_ugx(base)} = **{fmt_ugx(part)}**.\n"
                f"- Zonna awamu: {fmt_ugx(base)} + {fmt_ugx(part)} = **{fmt_ugx(after_add)}**."
            )
            u_ll = f"Addinga {pct}% VAT ku invoice ya {fmt_ugx(base)} — total eba mmeka?"
            a_ll = (
                f"- **VAT ({pct}%):** {fmt_ugx(part)}\n"
                f"- **Total:** {fmt_ugx(base)} + {fmt_ugx(part)} = **{fmt_ugx(after_add)}**"
            )
        rows.append(make_record("luganda", "ugx_business_math", [
            {"role": "user", "content": u_lg},
            {"role": "assistant", "content": a_lg},
        ]))
        rows.append(make_record("luglish", "ugx_business_math", [
            {"role": "user", "content": u_ll},
            {"role": "assistant", "content": a_ll},
        ]))

    # 3C: Business profit & group bill split
    for _ in range(150):
        item_lg, item_en, unit_lg, unit_en, lo, hi = rng.choice(MARKET_ITEMS)
        buy = rng.randrange(lo, hi, 500)
        margin = rng.randrange(1000, 6000, 500)
        sell = buy + margin
        qty = rng.randint(5, 30)
        profit = margin * qty

        u_lg = f"Omusuubuzi agula {item_lg} ku {fmt_ugx(buy)} n'agitunda ku {fmt_ugx(sell)}. Bw'atunda {qty}, afuna amagoba ga ssente mmeka?"
        a_lg = (
            f"- Amagoba ku buli emu: {fmt_ugx(sell)} − {fmt_ugx(buy)} = {fmt_ugx(margin)}.\n"
            f"- Amagoba gonna ku {qty}: {qty} × {fmt_ugx(margin)} = **{fmt_ugx(profit)}**."
        )
        rows.append(make_record("luganda", "ugx_business_math", [
            {"role": "user", "content": u_lg},
            {"role": "assistant", "content": a_lg},
        ]))

        people = rng.randint(3, 10)
        per_person = rng.randrange(5000, 60000, 1000)
        bill = people * per_person
        u_ll = f"Tuli abantu {people} ku lunch e {rng.choice(KAMPALA_PLACES)} ne bill ejja {fmt_ugx(bill)}. Buli omu asasula mmeka?"
        a_ll = f"{fmt_ugx(bill)} ÷ {people} = **{fmt_ugx(per_person)}** buli muntu."
        rows.append(make_record("luglish", "ugx_business_math", [
            {"role": "user", "content": u_ll},
            {"role": "assistant", "content": a_ll},
        ]))

    rng.shuffle(rows)
    return rows[:960]


# ---------------------------------------------------------------------------
# Category 4: East African Luganda Clock Conversions & Duration Math (~660 rows)
# ---------------------------------------------------------------------------
def format_24h(h: int, m: int) -> str:
    return f"{h % 24:02d}:{m:02d}"


def format_12h(h: int, m: int) -> str:
    h = h % 24
    suf = "AM" if h < 12 else "PM"
    h12 = h % 12
    if h12 == 0:
        h12 = 12
    return f"{h12}:{m:02d} {suf}"


def gen_ea_clock(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    hour_map = {h: (w, per, en12, desc) for h, w, per, en12, desc in EA_CLOCK_HOURS}

    # 4A: Luganda clock -> 24h / AM-PM
    lg_q_tpls = [
        "Ssaawa {w} {per}{m_txt} mu Lungereza oba mu 24-hour clock ye ssaawa mmeka?",
        "Omuntu bw'agamba nti tusisinkane ku ssaawa {w} {per}{m_txt}, eryo ssaawe mmeka ku ssaawa eya bulijjo?",
        "Vvunula obudde buno mu 24-hour format: ssaawa {w} {per}{m_txt}.",
        "Ku ssaawa {w} {per}{m_txt} buba budde ki mu AM/PM?",
    ]
    ll_q_tpls = [
        "What time is 'ssaawa {w} {per}{m_txt}' in English / 24h time?",
        "Ssaawa {w} {per}{m_txt} ye time ki mu AM/PM?",
        "Convert 'ssaawa {w} {per}{m_txt}' to 24-hour time please.",
        "If someone says ssaawa {w} {per}{m_txt}, ku phone clock kiba ki?",
    ]

    for h, w, per, _, desc in EA_CLOCK_HOURS:
        for m, m_txt, _ in MINUTE_PHRASES:
            t24 = format_24h(h, m)
            t12 = format_12h(h, m)
            for tpl in lg_q_tpls:
                rows.append(make_record("luganda", "ea_clock_time", [
                    {"role": "user", "content": tpl.format(w=w, per=per, m_txt=m_txt)},
                    {"role": "assistant", "content": f"Mu kubala obudde mu Luganda (East African clock), **ssaawa {w} {per}{m_txt}** ye **{t12}** (**{t24}**)."},
                ]))
            for tpl in ll_q_tpls:
                rows.append(make_record("luglish", "ea_clock_time", [
                    {"role": "user", "content": tpl.format(w=w, per=per, m_txt=m_txt)},
                    {"role": "assistant", "content": f"In the East African Luganda clock, **ssaawa {w} {per}{m_txt}** is **{t12}** (**{t24}**, {desc})."},
                ]))

    # 4B: Reverse conversion (English / 24h -> Luganda East African clock)
    for h, w, per, _, _ in EA_CLOCK_HOURS:
        for m, m_txt, _ in MINUTE_PHRASES[:3]:  # 00, 15, 30
            t24 = format_24h(h, m)
            t12 = format_12h(h, m)
            rows.append(make_record("luganda", "ea_clock_time", [
                {"role": "user", "content": f"Obudde bwa {t12} ({t24}) tubwogera tutya mu Luganda?"},
                {"role": "assistant", "content": f"{t12} ({t24}) mu Luganda bwogerwa nti: **ssaawa {w} {per}{m_txt}**."},
            ]))
            rows.append(make_record("luglish", "ea_clock_time", [
                {"role": "user", "content": f"How do you say {t12} ({t24}) in proper Luganda?"},
                {"role": "assistant", "content": f"**{t12}** ({t24}) in Luganda is **ssaawa {w} {per}{m_txt}** (East African clock adds/subtracts 6 hours relative to Western numbering)."},
            ]))

    # 4C: Travel duration word problems using authentic Luganda clock
    durations = [15, 20, 30, 45, 60, 75, 90, 120]
    for _ in range(120):
        h = rng.choice([6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
        m = rng.choice([0, 15, 30])
        dur = rng.choice(durations)
        w, per, _, _ = hour_map[h]
        m_txt = next(mt for mm, mt, _ in MINUTE_PHRASES if mm == m)
        end_total = h * 60 + m + dur
        eh, em = (end_total // 60) % 24, end_total % 60
        p1, p2 = rng.sample(KAMPALA_PLACES, 2)

        start_24, start_12 = format_24h(h, m), format_12h(h, m)
        end_24, end_12 = format_24h(eh, em), format_12h(eh, em)

        u_lg = f"Bwe nsimbula e {p1} ku ssaawa {w} {per}{m_txt} ne ntambula eddakiika {dur} okugenda e {p2}, ntuuka ku ssaawa mmeka?"
        a_lg = (
            f"- Okusimbula: ssaawa {w} {per}{m_txt} = **{start_12}** ({start_24}).\n"
            f"- Ggattako eddakiika {dur} → otuuka ku **{end_12}** (**{end_24}**)."
        )
        rows.append(make_record("luganda", "ea_clock_time", [
            {"role": "user", "content": u_lg},
            {"role": "assistant", "content": a_lg},
        ]))

        u_ll = f"If I leave {p1} at ssaawa {w} {per}{m_txt} and the trip to {p2} takes {dur} minutes, ntuuka what time?"
        a_ll = (
            f"- Start time: ssaawa {w} {per}{m_txt} = **{start_12}** ({start_24}).\n"
            f"- Plus {dur} minutes → arrival at **{end_12}** (**{end_24}**)."
        )
        rows.append(make_record("luglish", "ea_clock_time", [
            {"role": "user", "content": u_ll},
            {"role": "assistant", "content": a_ll},
        ]))

    rng.shuffle(rows)
    return rows[:660]


# ---------------------------------------------------------------------------
# Category 5: Bidirectional Translation (~960 rows)
# ---------------------------------------------------------------------------
def gen_translations(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    lg_to_en_lg = [
        "Vvunula sentensi eno mu Lungereza: '{lg}'",
        "Kino kitegeeza ki mu Lungereza: '{lg}'?",
        "Nsaba onvvuunulire kino mu Lungereza: '{lg}'",
        "Bwe bagamba nti '{lg}', mu Lungereza bagamba batya?",
    ]
    en_to_lg_lg = [
        "Vvunula kino mu Luganda olulungi: '{en}'",
        "Eno sentensi mu Luganda bagyogera batya: '{en}'?",
        "Nsaba onvvuunulire mu Luganda: '{en}'",
        "Wandiika kino mu Luganda olutufu: '{en}'",
    ]
    ll_to_en = [
        "Translate this Luganda to English: '{lg}'",
        "What does '{lg}' mean in English?",
        "Translate this Kampala Luglish to clean English: '{ll}'",
        "Vvunula kino in English: '{ll}'",
    ]
    en_to_lg_ll = [
        "Translate to natural Luganda: '{en}'",
        "How do you say '{en}' in Luganda?",
        "Rewrite this Luglish in proper formal Luganda: '{ll}'",
        "Convert '{ll}' into clean Luganda please.",
    ]

    for lg, en, ll, _ in TRANSLATION_PAIRS:
        for tpl in lg_to_en_lg:
            rows.append(make_record("luganda", "translation_bilingual", [
                {"role": "user", "content": tpl.format(lg=lg, en=en, ll=ll)},
                {"role": "assistant", "content": f"Mu Lungereza: **{en}**"},
            ]))
        for tpl in en_to_lg_lg:
            rows.append(make_record("luganda", "translation_bilingual", [
                {"role": "user", "content": tpl.format(lg=lg, en=en, ll=ll)},
                {"role": "assistant", "content": f"Mu Luganda: **{lg}**"},
            ]))
        for tpl in ll_to_en:
            rows.append(make_record("luglish", "translation_bilingual", [
                {"role": "user", "content": tpl.format(lg=lg, en=en, ll=ll)},
                {"role": "assistant", "content": f"English translation: **{en}**"},
            ]))
        for tpl in en_to_lg_ll:
            rows.append(make_record("luglish", "translation_bilingual", [
                {"role": "user", "content": tpl.format(lg=lg, en=en, ll=ll)},
                {"role": "assistant", "content": f"Natural Luganda: **{lg}**"},
            ]))

    # Multi-turn translation + everyday Luglish variant
    for lg, en, ll, _ in TRANSLATION_PAIRS:
        rows.append(make_record("luglish", "translation_bilingual", [
            {"role": "user", "content": f"Translate '{en}' to Luganda and also show how people say it casually in Kampala."},
            {"role": "assistant", "content": f"- **Natural Luganda:** {lg}\n- **Casual Kampala Luglish:** {ll}"},
        ]))
        rows.append(make_record("luganda", "translation_bilingual", [
            {"role": "user", "content": f"Sentensi '{ll}' bagirongoosa batya mu Luganda olutufu era mu Lungereza?"},
            {"role": "assistant", "content": f"- **Oluganda olutufu:** {lg}\n- **Olungereza:** {en}"},
        ]))

    # Additional vocabulary / phrase pairs for high diversity
    vocab = [
        ("omutimbagano", "internet / network"), ("essimu", "phone / telephone"),
        ("ebiwandiiko", "documents / notes"), ("amagoba", "profit"),
        ("akalippagano k'ebidduka", "traffic jam"), ("amasannyalaze", "electricity / power"),
        ("eddwaliro", "hospital / clinic"), ("akatale", "market"),
        ("omusaala", "salary / wages"), ("obwesimbu", "honesty / integrity"),
        ("ekiruubirirwa", "goal / objective"), ("okwebuuza", "consulting / asking advice"),
        ("obukuumi bw'ebyama", "privacy"), ("ekibuga", "city / town"),
        ("olukiiko", "meeting"), ("ebbanja", "debt / loan"),
        ("okutereka ssente", "saving money"), ("omusolo", "tax"),
        ("entambula", "transport / commute"), ("obuyambi", "help / assistance"),
        ("amagezi", "wisdom / intelligence"), ("omulimu", "work / job"),
        ("ekiro", "night"), ("enkya", "morning / tomorrow"),
        ("emisana", "afternoon / daytime"), ("akawungeezi", "evening"),
        ("omuwendo", "price / cost / amount"), ("ebibala", "fruits / results"),
        ("okugumiikiriza", "patience / perseverance"), ("obumu", "unity"),
    ]
    for w_lg, w_en in vocab:
        rows.append(make_record("luganda", "translation_bilingual", [
            {"role": "user", "content": f"Ekigambo '{w_lg}' kitegeeza ki mu Lungereza?"},
            {"role": "assistant", "content": f"Mu Lungereza, **'{w_lg}'** kitegeeza **{w_en}**."},
        ]))
        rows.append(make_record("luglish", "translation_bilingual", [
            {"role": "user", "content": f"How do you say '{w_en}' in Luganda?"},
            {"role": "assistant", "content": f"In Luganda, **{w_en}** is **'{w_lg}'**."},
        ]))

    rng.shuffle(rows)
    return rows[:960]


# ---------------------------------------------------------------------------
# Category 6: Mobile SMS, Receipts & Note Summarization (~660 rows)
# ---------------------------------------------------------------------------
def gen_sms_note_summarization(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    providers = ["MTN MoMo", "Airtel Money"]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]

    # 6A: Mobile Money SMS extraction
    for _ in range(140):
        prov = rng.choice(providers)
        sender = rng.choice(UG_NAMES)
        amt = rng.randrange(15000, 950000, 5000)
        bal = amt + rng.randrange(10000, 600000, 5000)
        txid = rng.randint(100000000, 999999999)
        sms = (
            f"{prov}: You have received UGX {amt:,} from {sender} (25677{rng.randint(1000000,9999999)}). "
            f"Transaction ID: {txid}. New balance: UGX {bal:,}. Thank you."
        )
        rows.append(make_record("luganda", "sms_note_summarization", [
            {"role": "user", "content": f"Ffunza obubaka buno obwa Mobile Money ombuulire ssente ezizze n'ezo ezisigaddeko:\n\"{sms}\""},
            {"role": "assistant", "content": f"- **Eyasindise:** {sender} ({prov})\n- **Ssente ezizze:** {fmt_ugx(amt)}\n- **Balance empya:** {fmt_ugx(bal)}\n- **Transaction ID:** `{txid}`"},
        ]))
        rows.append(make_record("luglish", "sms_note_summarization", [
            {"role": "user", "content": f"Extract amount, sender, ne new balance okuva mu SMS eno:\n\"{sms}\""},
            {"role": "assistant", "content": f"- **Sender:** {sender} ({prov})\n- **Received:** {fmt_ugx(amt)}\n- **New Balance:** {fmt_ugx(bal)}\n- **Ref:** `{txid}`"},
        ]))

    # 6B: Landlord / School / Work / Clinic notice summarization
    for _ in range(110):
        name = rng.choice(UG_NAMES)
        place = rng.choice(KAMPALA_PLACES)
        day = rng.choice(days)
        rent = rng.randrange(250000, 1200000, 50000)
        water = rng.randrange(15000, 60000, 5000)
        total = rent + water
        note = (
            f"Hello tenants at {place} Apartments, kindly clear monthly rent of UGX {rent:,} "
            f"plus water bill of UGX {water:,} by {day} 5:00 PM. Send receipts to {name} on WhatsApp."
        )
        rows.append(make_record("luganda", "sms_note_summarization", [
            {"role": "user", "content": f"Soma obubaka bw'omugagga w'ennyumba buno obunfunzire mu Luganda:\n\"{note}\""},
            {"role": "assistant", "content": f"Abapangisa b'e {place} basabiddwa okusasula ssente z'ennyumba ({fmt_ugx(rent)}) n'amazzi ({fmt_ugx(water)}) — awamu **{fmt_ugx(total)}** — nga {day} ku ssaawa kkumi n'emu ez'olweggulo (5:00 PM) tennayita, era basindikire {name} receipt ku WhatsApp."},
        ]))
        rows.append(make_record("luglish", "sms_note_summarization", [
            {"role": "user", "content": f"Summarize this landlord notice and calculate total UGX:\n\"{note}\""},
            {"role": "assistant", "content": f"- **Location:** {place} Apartments\n- **Total due:** {fmt_ugx(rent)} + {fmt_ugx(water)} = **{fmt_ugx(total)}**\n- **Deadline:** {day} at 5:00 PM\n- **Send receipt to:** {name} (WhatsApp)"},
        ]))

    # 6C: Short meeting / clinic / school notice extraction
    for _ in range(90):
        name = rng.choice(UG_NAMES)
        place = rng.choice(KAMPALA_PLACES)
        day = rng.choice(days)
        fee = rng.randrange(30000, 250000, 10000)
        doc = (
            f"Notice: {place} Community Clinic immunization & checkup camp will take place on {day} "
            f"from 8:00 AM to 2:00 PM. Bring your national ID or clinic card. Lab test fee is UGX {fee:,}. "
            f"Contact Nurse {name} for inquiries."
        )
        rows.append(make_record("luganda", "sms_note_summarization", [
            {"role": "user", "content": f"Ffunza ekirango kino mu Luganda:\n\"{doc}\""},
            {"role": "assistant", "content": f"Eddwaliro lya {place} Community Clinic lirina okukebera n'okugema ku **{day}** okuva ku ssaawa bbiri ez'enkya (8:00 AM) okutuuka ku munaana ez'emisana (2:00 PM). Jja ne National ID oba kaadi y'eddwaliro; okukebera mu lab kugula **{fmt_ugx(fee)}**. Tuukirira Nurse {name}."},
        ]))
        rows.append(make_record("luglish", "sms_note_summarization", [
            {"role": "user", "content": f"Mpa key details za notice eno:\n\"{doc}\""},
            {"role": "assistant", "content": f"- **Event:** {place} Community Clinic checkup & immunization\n- **When:** {day}, 8:00 AM – 2:00 PM\n- **Bring:** National ID or clinic card\n- **Lab fee:** {fmt_ugx(fee)}\n- **Contact:** Nurse {name}"},
        ]))

    rng.shuffle(rows)
    return rows[:660]


# ---------------------------------------------------------------------------
# Category 7: Tech & Coding Help in Luganda & Luglish (~650 rows)
# ---------------------------------------------------------------------------
def gen_tech_coding(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    lg_wrappers = [
        "{q}",
        "Bambi nnyonnyola mu bufunze: {q}",
        "Ndi muyizi wa tekinologiya e {place}. {q}",
        "Mu Luganda olwangu, {q}",
        "Nsaba obuyambi ku kino: {q}",
        "Onyinza okunnyonnyola kino n'ekyokulabirako? {q}",
        "Mbuulira ku kino nga tonnawandiika bingi nnyo: {q}",
    ]
    ll_wrappers = [
        "{q}",
        "Quick tech question: {q}",
        "Ndi developer e {place} — {q}",
        "Explain simply please: {q}",
        "Help me out: {q}",
        "Mu bufunze, {q}",
        "Give me a clear explanation: {q}",
    ]

    for q_lg, a_lg, q_ll, a_ll in TECH_TOPICS:
        for w in lg_wrappers:
            for _ in range(4):
                place = rng.choice(KAMPALA_PLACES)
                u = w.format(q=q_lg, place=place)
                rows.append(make_record("luganda", "tech_coding_help", [
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": a_lg},
                ]))
        for w in ll_wrappers:
            for _ in range(4):
                place = rng.choice(KAMPALA_PLACES)
                u = w.format(q=q_ll, place=place)
                rows.append(make_record("luglish", "tech_coding_help", [
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": a_ll},
                ]))

    # Parameterized coding tasks in Luganda & Luglish (Python/Kotlin/SQL)
    for _ in range(260):
        item_lg, item_en, _, _, lo, hi = rng.choice(MARKET_ITEMS)
        p1 = rng.randrange(lo, hi, 500)
        p2 = rng.randrange(lo, hi, 500)
        place = rng.choice(KAMPALA_PLACES)
        name = rng.choice(UG_NAMES)
        rows.append(make_record("luganda", "tech_coding_help", [
            {"role": "user", "content": f"Mpa koodi ennyangu mu Python eya {name} ebala omugatte gw'emiwendo gya {item_lg} e {place} ({p1} ne {p2} UGX)."},
            {"role": "assistant", "content": f"```python\nprices = [{p1}, {p2}]\ntotal = sum(prices)\nprint(f\"Omugatte gwa {item_lg}: {{total:,}} UGX\")  # {p1 + p2:,} UGX\n```"},
        ]))
        rows.append(make_record("luglish", "tech_coding_help", [
            {"role": "user", "content": f"Write a short Python snippet for {name} to sum {item_en} prices ({p1} and {p2} UGX) in {place}."},
            {"role": "assistant", "content": f"```python\nprices = [{p1}, {p2}]\ntotal = sum(prices)\nprint(f\"Total ({item_en}): {{total:,}} UGX\")  # {p1 + p2:,} UGX\n```"},
        ]))

    rng.shuffle(rows)
    return rows[:760]


# ---------------------------------------------------------------------------
# Category 8: Expressive Kampala Dialogue Scenes, Message Drafting & Stories (~620 rows)
# ---------------------------------------------------------------------------
def gen_story_drama_writing(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 8A: Polite WhatsApp/SMS drafting in Luganda & Luglish (different from tool call — pure writing help)
    occasions = [
        (
            "okwetonda olw'okulwawo okutuuka",
            "apologizing for arriving late",
            "Oli otya {name}, nsonyiwa nnyo okulwawo okutuuka e {place} — entambula ebadde nzibu nnyo ku luguudo. Ndi mu kkubo, ntuuka mu ddakiika 15. Webale kungumiikiriza.",
            "Hey {name}, nsonyiwa nnyo for running late to {place} — traffic ebadde crazy. Ndi ku kkubo, arriving in 15 mins. Thanks for waiting!",
        ),
        (
            "okuyozaayoza ku kutikkirwa (graduation)",
            "congratulating on graduation",
            "Yozayozebwa nnyo {name} olw'okutikkirwa! Obunyiikivu n'obugumiikiriza bwo bibaze ebibala. Mukama akukuume era akuwe omukisa mu mutendera oguddako!",
            "Big congratulations {name} ku graduation yo! Obunyiikivu bwo buwangudde — wishing you huge success mu next chapter!",
        ),
        (
            "okubuuza ku bbanja oba okujjukiza okusasula mu ngeri y'ekitiibwa",
            "politely following up on a payment",
            "Wasuze otya {name}, webale mulimu! Nabadde nkujjukiza mu ngeri y'ekitiibwa ku ssente ze twayogerako wiiki ewedde. Bw'oba mwetegefu leero, nsaba ontegeeze. Webale nnyo.",
            "Hi {name}, gyebale ko! Just politely following up ku payment ye twayogerako last week. Let me know once you are ready today — webale nnyo.",
        ),
        (
            "okuyita mikwano ku mukolo gw'amazaalibwa",
            "inviting a friend to a birthday dinner",
            "Oli otya {name}! Nkuyita ku kijjulo ky'amazaalibwa gange e {place} ku Lwomukaaga ku ssaawa emu ey'akawungeezi (7:00 PM). Nja kusanyuka nnyo bw'onojja tusanyuke awamu!",
            "Hey {name}! You're invited to my birthday dinner e {place} this Saturday at 7:00 PM. Nja kusanyuka nnyo bw'onojja!",
        ),
        (
            "okusiima omuntu eyakuyamba",
            "thanking someone who helped you",
            "Webale nnyo {name} olw'obuyambi bwe wampadde e {place}. Sirikwerabira — omutima gwo omulungi gunkwasizza nnyo. Katonda akuwe omukisa!",
            "Webale nnyo {name} for coming through for me e {place}! I truly appreciate your kindness — thank you so much.",
        ),
        (
            "okusaba olukusa lw'okuwummulako ku mulimu",
            "requesting a day off from work",
            "Ssebo/Nnyabo {name}, nsaba olukusa lw'obutajja ku mulimu enkya olw'ensonga y'amaka. Emirimu gyonna egy'amangu ngimaze era nzija kudda ku mulimu mu budde olunaku oluddako. Webale kutegeera.",
            "Hi {name}, nsaba permission y'oku-take a day off tomorrow due to a family matter. Urgent tasks zonna are covered and I'll be back the following day. Thank you.",
        ),
    ]

    for occ_lg, occ_en, draft_lg, draft_ll in occasions:
        for _ in range(32):
            name = rng.choice(UG_NAMES)
            place = rng.choice(KAMPALA_PLACES)
            rows.append(make_record("luganda", "story_drama_writing", [
                {"role": "user", "content": f"Mwandiikire obubaka bw'ekitiibwa eri {name} obwa {occ_lg} (ekifo: {place})."},
                {"role": "assistant", "content": draft_lg.format(name=name, place=place)},
            ]))
            rows.append(make_record("luglish", "story_drama_writing", [
                {"role": "user", "content": f"Draft a polite message to {name} {occ_en} (place: {place}) in Kampala Luglish."},
                {"role": "assistant", "content": draft_ll.format(name=name, place=place)},
            ]))

    # 8B: Short expressive Kampala drama/dialogue scenes (100% original!)
    scenes = [
        (
            "Kikuubo shop negotiation",
            "Wandiika akazannyo akampi ak'emboozi wakati wa {a} ne {b} mu dduuka e {place} nga bateesa ku muwendo.",
            "**{a}:** Gyebale ko ssebo! Ensawo eno ogigula mmeka?\n**{b}:** Webale nnyo! Eno nnungi nnyo, eri 65,000 UGX.\n**{a}:** Bannange {b}, nze ndi kasitoma wo ow'olubeerera wano e {place}. Ssaako ku 50,000 UGX twogere.\n**{b}:** Kale olw'okuba ggwe, mpa 55,000 UGX ogutwale — teguliiwo walala ku muwendo ogwo!\n**{a}:** Webale nnyo, kati nsasudde!",
            "Write a short natural Kampala dialogue between {a} and {b} bargaining in a shop at {place}.",
            "**{a}:** Gyebale ko! This bag eri ssente mmeka?\n**{b}:** Welcome! Eno original leather, 65,000 UGX.\n**{a}:** Aah {b}, ndi customer wo buli week wano e {place} — twale 50k!\n**{b}:** Haha kale for you mpa 55,000 UGX final price.\n**{a}:** Deal! Webale nnyo.",
        ),
        (
            "Startup co-founders planning",
            "Wandiika emboozi ennyimpi wakati wa {a} ne {b} abazimba app e {place} nga bakubaganya ebirowoozo.",
            "**{a}:** {b}, twongeddeko Oluganda mu app yaffe — kati ekola ne awatali mutimbagano!\n**{b}:** Kirungi nnyo! Abantu bangi e {place} baagala app etalya bundles ate ng'etegeera olulimi lwabwe.\n**{a}:** Kituufu. Leka tugigezese ku ssimu entono leero tukakase nti teyimirira.\n**{b}:** Agali awamu ge galuma ennyama — tugende mu maaso!",
            "Write a short realistic Kampala dialogue between tech founders {a} and {b} building an offline app in {place}.",
            "**{a}:** {b}, the new Luganda dataset is finally live — our app now works 100% offline!\n**{b}:** That's huge! People in {place} need fast AI tools that don't burn data bundles.\n**{a}:** Exactly. Let's test it on a 2GB RAM phone today before shipping.\n**{b}:** Let's go — akwata empola atuuka wala!",
        ),
        (
            "Morning boda commute",
            "Wandiika emboozi y'okumakya wakati wa {a} n'omuvuzi wa boda {b} e {place}.",
            "**{a}:** Wasuze otya {b}? Ontwala e {place2} ku mmeka?\n**{b}:** Nsuze bulungi nnyo! Eyo tugende ku 4,000 UGX kubanga oluguudo lulimu akalippagano.\n**{a}:** Kale mpa helmet twanguweko, nnina olukiiko ku ssaawa ssatu ez'enkya.\n**{b}:** Tuwuliriziganyizza — tuyita ku kkubo ery'ekyalo tutuuke mangu!",
            "Write a short morning Kampala dialogue between {a} and boda rider {b} heading from {place} to {place2}.",
            "**{a}:** Morning {b}! Ontwala e {place2} ku mmeka?\n**{b}:** Wasuze otya! Let's do 4,000 UGX, Jinja Road erimu jam.\n**{a}:** Cool, mpa helmet — nnina meeting at 9am.\n**{b}:** No worries, tujja kutuuka mu time!",
        ),
        (
            "Encouraging a student",
            "Wandiika olugero olumpimpi oluzzaamu amaanyi omuyizi {a} ali e {place}.",
            "{a} yali ayagala nnyo okuyiga okuzimba pulogulaamu za kompyuta e {place}, naye ku ntandikwa ebya koodi byamuzibuwalira. Mu kifo ky'okuvaamu, yateekawo essaawa emu buli kawungeezi okwegezaamu. Oluvannyuma lw'emyezi mukaaga, yazimba app eyayamba abasuubuzi b'omu katale okubala amagoba gaabwe. **Ekyokuyiga:** *Akwata empola atuuka wala.*",
            "Write a short motivating Kampala story about a student named {a} in {place} learning to code.",
            "{a} started learning programming on a slow laptop in {place} with unstable power. Instead of giving up, {a} practiced 45 minutes every evening offline. Six months later, {a} shipped a simple inventory app used by five local shops in {place}. **Lesson:** *Akwata empola atuuka wala* — steady daily effort beats waiting for perfect conditions.",
        ),
        (
            "Family dinner career talk",
            "Wandiika emboozi y'awaka e {place} wakati wa {a} ne {b} nga boogera ku kusoma ebya tekinologiya.",
            "**{a}:** {b}, kati bwe nsoma software engineering, njagala kuzimba apps ezikola mu Luganda!\n**{b}:** Ekyo kirungi nnyo {a}! Bwe tuwandiika tekinologiya mu nnimi zaffe, buli muntu e {place} ne mu byalo asobola okuganyulwamu.\n**{a}:** Kituufu, era tujja kutandika na dataset yaffe eya bwereere.\n**{b}:** Katonda akuwe amaanyi — olugendo oluwanvu lutandika n'eddaala limu!",
            "Write a short Kampala family dialogue in {place} between {a} and {b} discussing building African AI.",
            "**{a}:** {b}, I'm focusing my engineering work on offline Luganda AI tools.\n**{b}:** That's awesome {a}! People in {place} and upcountry need tools that understand them without needing costly data.\n**{a}:** Exactly — we're open-sourcing our datasets too so other Ugandan builders can grow with us.\n**{b}:** Proud of you — agali awamu ge galuma ennyama!",
        ),
    ]

    for _, u_lg, a_lg, u_ll, a_ll in scenes:
        for _ in range(42):
            a, b = rng.sample(UG_NAMES, 2)
            p1, p2 = rng.sample(KAMPALA_PLACES, 2)
            rows.append(make_record("luganda", "story_drama_writing", [
                {"role": "user", "content": u_lg.format(a=a, b=b, place=p1, place2=p2)},
                {"role": "assistant", "content": a_lg.format(a=a, b=b, place=p1, place2=p2)},
            ]))
            rows.append(make_record("luglish", "story_drama_writing", [
                {"role": "user", "content": u_ll.format(a=a, b=b, place=p1, place2=p2)},
                {"role": "assistant", "content": a_ll.format(a=a, b=b, place=p1, place2=p2)},
            ]))

    rng.shuffle(rows)
    return rows[:780]


# ---------------------------------------------------------------------------
# Deduplication, Strict Validation, Stratified Splitting & Export
# ---------------------------------------------------------------------------
def norm_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def validate_row(row: dict[str, Any]) -> None:
    assert row["register"] in ("luganda", "luglish"), f"Bad register: {row['register']}"
    assert row["turn_type"] in ("single_turn", "multi_turn"), f"Bad turn_type: {row['turn_type']}"
    msgs = row["messages"]
    assert len(msgs) >= 3, "Must have system + at least 1 user/assistant pair"
    assert msgs[0]["role"] == "system" and msgs[0]["content"].strip()
    for i in range(1, len(msgs)):
        expected_role = "user" if i % 2 == 1 else "assistant"
        assert msgs[i]["role"] == expected_role, f"Role mismatch at {i}: {msgs[i]['role']}"
        assert msgs[i]["content"].strip(), f"Empty content at {i}"
        assert "<|" not in msgs[i]["content"], "Control token found in message content"
    assert msgs[-1]["role"] == "assistant", "Conversation must end with assistant turn"


def deduplicate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in rows:
        key = norm_prompt(r["user_prompt"])
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def stratified_split(rows: list[dict[str, Any]], rng: random.Random) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[(r["category"], r["register"])].append(r)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for key in sorted(buckets.keys()):
        items = buckets[key]
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, round(n * 0.10))
        n_val = max(1, round(n * 0.10))
        splits["test"].extend(items[:n_test])
        splits["validation"].extend(items[n_test : n_test + n_val])
        splits["train"].extend(items[n_test + n_val :])

    for s in splits:
        rng.shuffle(splits[s])

    # Strict zero-leakage check across splits
    train_p = {norm_prompt(r["user_prompt"]) for r in splits["train"]}
    val_p = {norm_prompt(r["user_prompt"]) for r in splits["validation"]}
    test_p = {norm_prompt(r["user_prompt"]) for r in splits["test"]}
    assert not (train_p & val_p), "Prompt leakage between train and validation!"
    assert not (train_p & test_p), "Prompt leakage between train and test!"
    assert not (val_p & test_p), "Prompt leakage between validation and test!"

    # Assign stable sequential IDs
    idx = 1
    for split_name in ("train", "validation", "test"):
        for r in splits[split_name]:
            r["id"] = f"nlc-{idx:05d}"
            r["split"] = split_name
            idx += 1

    return splits


def write_outputs(splits: dict[str, list[dict[str, Any]]]) -> None:
    data_dir = OUT_DIR / "data"
    jsonl_dir = OUT_DIR / "jsonl"
    review_dir = OUT_DIR / "review"
    data_dir.mkdir(parents=True, exist_ok=True)
    jsonl_dir.mkdir(parents=True, exist_ok=True)
    review_dir.mkdir(parents=True, exist_ok=True)

    msg_struct = pa.struct([("role", pa.string()), ("content", pa.string())])
    schema = pa.schema([
        ("id", pa.string()),
        ("split", pa.string()),
        ("register", pa.string()),
        ("category", pa.string()),
        ("turn_type", pa.string()),
        ("user_prompt", pa.string()),
        ("messages", pa.list_(msg_struct)),
        ("needs_native_review", pa.bool_()),
    ])

    for split_name, rows in splits.items():
        cols = {field.name: [r[field.name] for r in rows] for field in schema}
        table = pa.table(cols, schema=schema)
        pq.write_table(table, data_dir / f"{split_name}.parquet", compression="snappy")

        with (jsonl_dir / f"{split_name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                ordered = {field.name: r[field.name] for field in schema}
                f.write(json.dumps(ordered, ensure_ascii=False) + "\n")

    # Export validation + test sheet for native Luganda QA review
    review_rows = list(splits["validation"]) + list(splits["test"])
    with (review_dir / "native_review_sheet.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "id", "split", "register", "category", "turn_type",
            "user_prompt", "assistant_reply", "corrected_luganda", "reviewer_notes", "approved",
        ])
        for r in review_rows:
            first_asst = next(m["content"] for m in r["messages"] if m["role"] == "assistant")
            w.writerow([
                r["id"], r["split"], r["register"], r["category"], r["turn_type"],
                r["user_prompt"], first_asst, "", "", "",
            ])


def main() -> None:
    rng = random.Random(SEED)
    all_rows = []
    all_rows.extend(gen_kampala_dialogues(rng))
    all_rows.extend(gen_proverbs_culture(rng))
    all_rows.extend(gen_ugx_math(rng))
    all_rows.extend(gen_ea_clock(rng))
    all_rows.extend(gen_translations(rng))
    all_rows.extend(gen_sms_note_summarization(rng))
    all_rows.extend(gen_tech_coding(rng))
    all_rows.extend(gen_story_drama_writing(rng))

    deduped = deduplicate(all_rows)
    for r in deduped:
        validate_row(r)

    splits = stratified_split(deduped, rng)
    write_outputs(splits)

    total = sum(len(v) for v in splits.values())
    by_reg = Counter(r["register"] for s in splits.values() for r in s)
    by_cat = Counter(r["category"] for s in splits.values() for r in s)
    by_tt = Counter(r["turn_type"] for s in splits.values() for r in s)

    print(f"Generated and validated {total} examples:")
    for s in ("train", "validation", "test"):
        print(f"  {s:10s}: {len(splits[s])}")
    print(f"Registers:  {dict(by_reg)}")
    print(f"Turn types: {dict(by_tt)}")
    print("Categories:")
    for k, v in sorted(by_cat.items()):
        print(f"  {k:24s}: {v}")


if __name__ == "__main__":
    main()
