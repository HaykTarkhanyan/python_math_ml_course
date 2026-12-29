"""The symbols of the elements, in the order of _quarto.yml. Every row of the table has 18 columns, as in chemistry, and the
course fills them: Python 18, Libraries 18, Math 18 + 13, Machine Learning 13 + LLM 5.
Np, Pd, Gd, Fe, Ag, Ra, Rn, Co, Cu, Ti and a few more are real elements too."""

SYMBOLS = {
    "python": "Pr If St Lo Lc Di Fu Lb Te Gi Ex Re De Cl Ih En Ge Yt",
    "libraries": "Ai Np Pd Pa No Vi Ka Lg Ts Sc Ys Sq Py Nb Fa Db Vc Cc",
    "math": "Se Ve Ma Ei Dx Ta In Gr Br Gd Mo Nw Nm Ev By Mc Po Vr Co Ds Lm Ss Es Ml Ci Hy An Li Kl Mi Cu",
    "ml": "Rg Cv Cf Tr Sh Fe Kn Ti Km Pc Nn Cn Rn",
    "llms": "Tk Dc Ag Ra Vo",
    "future": "Ae Ga Df Rl Vl Au Tf Va Je Me Su Al",
    "misc": "Go",
}


def data(site):
    symbols = {}
    for part in site.parts:
        marks = SYMBOLS[part["id"]].split()
        if len(marks) != len(part["lessons"]):
            raise ValueError(f"{part['id']}: {len(part['lessons'])} lessons, {len(marks)} symbols")
        symbols |= {x.url: mark for x, mark in zip(part["lessons"], marks)}
    if len(set(symbols.values())) != len(symbols):
        raise ValueError("a symbol is used twice")
    return {"symbols": symbols}
