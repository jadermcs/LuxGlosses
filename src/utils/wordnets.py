"""The three WordNets as one candidate source for Step 2.

English: Princeton WordNet 3.0 (NLTK). French: WoNeF (data/wonef.xml), whose IDs are Princeton
3.0 offsets. German: OdeNet 1.4, mapped to Princeton 3.0 through its ILI (via omw-en:1.4).
A synset found through several translations is therefore one candidate. OdeNet synsets without
a Princeton equivalent stay separate candidates with their German gloss.
"""
import re
import xml.etree.ElementTree as ET

import wn
from nltk.corpus import wordnet as wn_en

LANGS = ["en", "fr", "de"]
# LOD POS -> WordNet POS
POS_MAP = {"SUBST": "n", "NP": "n", "INTERJ": "n", "CONJ": "n", "ADJ": "a", "VRB": "v", "ADV": "r"}


def lookup_forms(word, lang):
    """Forms to look up for a LOD translation: '(user) account' -> 'account', 'user account';
    'to adapt (to)' -> 'adapt', 'adapt to'; "s'engager" -> "s'engager", 'engager'."""
    w = word.strip()
    if not w:
        return []
    if lang == "en":
        w = w.removeprefix("to ")
    forms = [re.sub(r"\([^)]*\)", " ", w), re.sub(r"[()]", "", w)]
    if lang == "fr":
        forms += [re.sub(r"^(se |s')", "", f.strip()) for f in forms]
    out = []
    for f in forms:
        f = " ".join(f.split())
        if f and "..." not in f and f not in out:
            out.append(f)
    return out


def _wordnet(lexicon):
    try:
        return wn.Wordnet(lexicon)
    except wn.Error:
        wn.download(lexicon)
        return wn.Wordnet(lexicon)


class WordNets:
    def __init__(self, wonef_xml="data/wonef.xml"):
        self.de = _wordnet("odenet:1.4")
        self.ili_to_pwn = {}  # ILI -> Princeton 3.0 key "offset-pos"
        for s in _wordnet("omw-en:1.4").synsets():
            if s.ili is not None:
                off, pos = s.id.removeprefix("omw-en-").rsplit("-", 1)
                self.ili_to_pwn[s.ili.id] = f"{off}-{'a' if pos == 's' else pos}"
        self.fr = {}  # lower-cased WoNeF literal -> [(key, pos)]
        for syn in ET.parse(wonef_xml).getroot().iter("SYNSET"):
            sid, pos = syn.findtext("ID", "").strip(), syn.findtext("POS", "").strip()
            if not sid:
                continue
            pos = {"b": "r"}.get(pos, pos)
            for lit in syn.findall("./SYNONYM/LITERAL"):
                t = (lit.text or "").strip()
                if t and t != "_EMPTY_":
                    self.fr.setdefault(t.lower(), []).append((f"{sid.split('-')[2]}-{pos}", pos))

    def lookup(self, word, lang, pos):
        """Candidate keys for a translation, in WordNet order (Princeton: most frequent sense first)."""
        keys = []
        for form in lookup_forms(word, lang):
            if lang == "en":
                found = [f"{s.offset():08d}-{'a' if s.pos() == 's' else s.pos()}"
                         for s in wn_en.synsets(form.replace(" ", "_"), pos=pos)]
            elif lang == "fr":
                found = [k for k, p in self.fr.get(form.lower(), []) if p == pos]
            else:
                if pos == "r":  # OdeNet has no adverbs
                    return []
                found = []
                for s in self.de.synsets(form, pos=pos):
                    if s.ili is not None and s.ili.id in self.ili_to_pwn:
                        found.append(self.ili_to_pwn[s.ili.id])
                    elif s.definition():
                        found.append(f"odenet:{s.id}")
            keys += [k for k in found if k not in keys]
        return keys

    def describe(self, key):
        """Gloss, its language and the lemmas of a candidate key."""
        if key.startswith("odenet:"):
            s = self.de.synset(key.removeprefix("odenet:"))
            return {"gloss": s.definition(), "gloss_lang": "de", "lemmas": [w.lemma() for w in s.words()]}
        off, pos = key.split("-")
        s = wn_en.synset_from_pos_and_offset(pos, int(off))
        return {"gloss": s.definition(), "gloss_lang": "en",
                "lemmas": [l.replace("_", " ") for l in s.lemma_names()]}
