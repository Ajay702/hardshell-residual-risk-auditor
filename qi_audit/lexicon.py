"""Hand-written word lists. Kept short and generic: anything corpus-specific is
learned from the dev split instead (see model.py and auditor.fit)."""

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
MONTH_RE = "|".join(MONTHS)

CURRENCIES = {
    "EUR", "USD", "GBP", "SEK", "PLN", "TRY", "TRL", "CHF", "DKK", "NOK", "RUB", "UAH", "HUF", "CZK",
    "ROL", "RON", "BGN", "HRK", "ATS", "DEM", "FRF", "ITL", "ESP", "NLG", "BEF", "FIM", "IEP", "GRD",
    "PTE", "SKK", "LTL", "LVL", "EEK", "SIT", "MKD", "BAM", "RSD", "MDL", "GEL", "AMD", "AZN",
    "euros", "euro", "pounds", "francs", "kronor", "korunas", "zlotys", "lira", "liras", "roubles",
    "dollars", "marks", "schillings", "lei", "forints", "hryvnias", "drachmas", "pesetas", "escudos",
    "£", "€", "$",
}

# Respondent states and a few common neighbours, with their demonyms. Used only to
# phrase a generalisation ("a town in Turkey"); detection does not depend on it.
COUNTRIES = {
    "Turkey": "Turkish", "Poland": "Polish", "Russia": "Russian", "Ukraine": "Ukrainian",
    "United Kingdom": "British", "Romania": "Romanian", "Bulgaria": "Bulgarian", "Italy": "Italian",
    "France": "French", "Germany": "German", "Austria": "Austrian", "Croatia": "Croatian",
    "Slovenia": "Slovenian", "Slovakia": "Slovak", "Czech Republic": "Czech", "Hungary": "Hungarian",
    "Greece": "Greek", "Cyprus": "Cypriot", "Portugal": "Portuguese", "Spain": "Spanish",
    "Sweden": "Swedish", "Finland": "Finnish", "Norway": "Norwegian", "Denmark": "Danish",
    "Netherlands": "Dutch", "Belgium": "Belgian", "Ireland": "Irish", "Malta": "Maltese",
    "Moldova": "Moldovan", "Georgia": "Georgian", "Armenia": "Armenian", "Azerbaijan": "Azerbaijani",
    "Lithuania": "Lithuanian", "Latvia": "Latvian", "Estonia": "Estonian", "Serbia": "Serbian",
    "Bosnia and Herzegovina": "Bosnian", "Albania": "Albanian", "Switzerland": "Swiss",
    "Luxembourg": "Luxembourgish", "Iceland": "Icelandic", "Montenegro": "Montenegrin",
    "North Macedonia": "Macedonian", "Liechtenstein": "Liechtenstein", "San Marino": "Sammarinese",
}

# Countries and territories outside the Council of Europe that the judgments mention.
# A place that is itself one of these is never phrased as "a place in <respondent state>".
WORLD = {
    "Palestine", "Israel", "Jerusalem", "Iran", "Iraq", "Syria", "Lebanon", "Jordan", "Egypt", "Libya",
    "Algeria", "Morocco", "Tunisia", "Afghanistan", "Pakistan", "India", "China", "Japan", "Nigeria",
    "Somalia", "Sudan", "Ethiopia", "Congo", "Sri Lanka", "United States", "USA", "Canada", "Brazil",
    "Kazakhstan", "Uzbekistan", "Belarus", "Chechnya", "Kosovo", "Kurdistan", "Saudi Arabia",
}

# Generic heads of organisation names. A name made only of these words names a kind of
# body, not a particular one ("the Assize Court" vs "the Sinop Assize Court").
ORG_HEADS = {
    "court", "courts", "tribunal", "prison", "prosecutor", "prosecutor's", "office", "ministry", "police",
    "directorate", "department", "council", "commission", "committee", "hospital", "clinic",
    "university", "school", "bank", "company", "party", "association", "union", "gendarmerie",
    "command", "headquarters", "centre", "center", "agency", "authority", "board", "service",
    "station", "institute", "inspectorate", "administration", "municipality", "prefecture",
    "governor", "governorship", "chamber", "registry", "foundation", "army", "brigade", "regiment",
    "battalion", "division", "unit", "corporation", "ltd", "plc", "inc", "fund", "society", "bar",
    "parliament", "assembly", "office's", "cooperative", "co-operative", "factory", "mine",
}

PLACE_WORDS = {
    "village", "town", "city", "district", "province", "region", "county", "borough", "street",
    "avenue", "road", "square", "quarter", "neighbourhood", "hamlet", "valley", "island",
    "municipality", "settlement", "suburb", "area",
}

# Seed occupations / roles / kinship. Extended at fit time with head words of DEM and
# MISC spans the dev-split annotators marked as quasi-identifying.
OCCUPATIONS = {
    "doctor", "nurse", "teacher", "school-teacher", "lawyer", "journalist", "soldier", "officer",
    "police officer", "farmer", "worker", "engineer", "student", "psychiatrist", "secretary",
    "mayor", "imam", "priest", "driver", "shepherd", "businessman", "businesswoman", "director",
    "manager", "administrator", "accountant", "civil servant", "pensioner", "unemployed",
    "shopkeeper", "trader", "mechanic", "builder", "labourer", "miner", "pharmacist", "dentist",
    "surgeon", "midwife", "editor", "publisher", "writer", "artist", "musician", "athlete",
    "footballer", "professor", "lecturer", "pupil", "conscript", "sergeant", "captain", "colonel",
    "lieutenant", "commander", "private", "gendarme", "guard", "prison officer", "notary",
    "bailiff", "architect", "chairman", "president", "member of parliament", "councillor",
    "headmaster", "cook", "waiter", "cleaner", "caretaker", "housewife", "taxi driver",
}
KINSHIP = {
    "wife", "husband", "son", "daughter", "father", "mother", "brother", "sister", "uncle", "aunt",
    "nephew", "niece", "cousin", "grandfather", "grandmother", "grandson", "granddaughter",
    "partner", "fiancé", "fiancée", "stepfather", "stepmother", "stepson", "stepdaughter",
    "widow", "widower", "child", "children", "baby", "twins",
}
DEMOGRAPHIC = {
    "kurdish", "roma", "romani", "gypsy", "chechen", "muslim", "christian", "jewish", "alevi",
    "orthodox", "catholic", "jehovah's witness", "jehovah’s witnesses", "homosexual", "transsexual",
    "disabled", "blind", "deaf", "pregnant", "minor", "refugee", "asylum seeker", "immigrant",
    "deaf-mute", "illiterate", "hiv-positive",
}

# Legal-procedure vocabulary that is never identifying on its own in this domain.
BOILERPLATE = {
    "convention", "court", "commission", "government", "chamber", "grand chamber", "section",
    "registry", "registrar", "rules of court", "protocol", "article", "agent", "applicant",
    "applicants", "the government", "european court of human rights",
    "european commission of human rights", "committee of ministers", "council of europe",
}
