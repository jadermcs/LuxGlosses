# Readable names for the LOD part-of-speech codes
POS_NAMES = {'SUBST': 'noun', 'NP': 'noun', 'VRB': 'verb', 'ADJ': 'adjective',
             'ADV': 'adverb', 'INTERJ': 'interjection', 'CONJ': 'conjunction'}


def pos_name(code):
    return POS_NAMES.get(code, code)
