# src/classifier/config.py

COMPONENT_REGISTRY: dict[str, dict] = {
    # ── Frontmatter (PRELIMS) ─────────────────────────────────────────────────
    "TTL":   {"label": "Title Page",            "section": "frontmatter"},
    "HTL":   {"label": "Half Title Page",        "section": "frontmatter"},
    "FRONT": {"label": "Frontispiece",           "section": "frontmatter"},
    "SER":   {"label": "Series Page",            "section": "frontmatter"},
    "INFO":  {"label": "Copyright",              "section": "frontmatter"},
    "DED":   {"label": "Dedication",             "section": "frontmatter"},
    "ENDT":  {"label": "Endorsement",            "section": "frontmatter"},
    "TOC":   {"label": "Table of Contents",      "section": "frontmatter"},
    "LIF":   {"label": "List of Figures",        "section": "frontmatter"},
    "LOI":   {"label": "List of Illustrations",  "section": "frontmatter"},
    "LIT":   {"label": "List of Tables",         "section": "frontmatter"},
    "LIC":   {"label": "List of Cases",          "section": "frontmatter"},
    "LIM":   {"label": "List of Maps",           "section": "frontmatter"},
    "ABB":   {"label": "Abbreviations",          "section": "frontmatter"},
    "FOR":   {"label": "Foreword",               "section": "frontmatter"},
    "PRE":   {"label": "Preface",                "section": "frontmatter"},
    "PRO":   {"label": "Prologue",               "section": "frontmatter"},
    "ACK":   {"label": "Acknowledgements",       "section": "frontmatter"},
    "ABS":   {"label": "Abstract",               "section": "frontmatter"},
    # EPI = Epigraph (frontmatter) or Epilogue (backmatter) — LLM decides section
    "EPI":   {"label": "Epigraph/Epilogue",      "section": "frontmatter"},
    # INT = Overview/Introduction — appears in both frontmatter and backmatter; LLM decides
    "INT":   {"label": "Introduction",           "section": "frontmatter"},

    # ── Parts / Sections ─────────────────────────────────────────────────────
    # Base code "S"; LLM generates S001, S002 … for Part, Section, Interlude
    "S":     {"label": "Part/Section",           "section": "part"},

    # ── Chapters ─────────────────────────────────────────────────────────────
    # Base code "C"; LLM generates C001, C002 … for Chapter, Unit, Module
    "C":     {"label": "Chapter",                "section": "chapter"},

    # ── Backmatter ───────────────────────────────────────────────────────────
    "CONC":  {"label": "Conclusion",             "section": "backmatter"},
    "CONT":  {"label": "List of Contributors",   "section": "backmatter"},
    "CHRO":  {"label": "Chronology",             "section": "backmatter"},
    "AFT":   {"label": "Afterword",              "section": "backmatter"},
    "EXT":   {"label": "Outro",                  "section": "backmatter"},
    # Base code "A"; LLM generates A001, A002 … for Appendix, Addendum
    "A":     {"label": "Appendix",               "section": "backmatter"},
    "GLO":   {"label": "Glossary",               "section": "backmatter"},
    "BIB":   {"label": "Bibliography",           "section": "backmatter"},
    "REF":   {"label": "References",             "section": "backmatter"},
    "NOTES": {"label": "End Notes",              "section": "backmatter"},
    "IDX":   {"label": "Index",                  "section": "backmatter"},
    "ATC":   {"label": "About the Contributors", "section": "backmatter"},
    "BIO":   {"label": "Author Biography",       "section": "backmatter"},
    "ABT":   {"label": "About the Author",       "section": "backmatter"},
}

LLM_CONFIG: dict[str, str] = {
    "base_url": "http://localhost:11434/v1",
    "api_key": "ollama",
    "model": "qwen3-coder:30b",
}

# Publisher code → human label (extend as needed)
PUBLISHER_DICT: dict[str, str] = {
    "ANP": "Publisher A",
}
