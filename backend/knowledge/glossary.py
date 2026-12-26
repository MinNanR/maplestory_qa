from typing import Mapping, Sequence
import re

GLOSSARY: dict[str, tuple[str, ...]] = {}

GLOSSARY["嘴炮"] = ("激光吐息", "Laser Breath")
GLOSSARY["老黑"] = ("黑魔法师", "Black Mage")
GLOSSARY["打狗"] = ("Kalos", "卡洛斯")
GLOSSARY["猴子"] = ("最初的对决者", "First Adversary")
GLOSSARY["主教门"] = ("Heaven's Door", "天堂之门")
GLOSSARY["落雷"] = ("Bolt Barrage", "雷霆破灭")
GLOSSARY["起源"] = ("Class-Specific HEXA Skills",)
GLOSSARY["刀飞"] = ("侠盗", "Shadower")
GLOSSARY["大跳"] = ("亚空间潜入", "Subspace Infiltration")
GLOSSARY["FMA"] = ("Full Map Attack", "全图攻击")


def expand_query(
    query: str, glossary: Mapping[str, Sequence[str]] | None = None
) -> tuple[str, list[str]]:
    if not (query or "").strip():
        return query or "", []

    table = glossary if glossary is not None else GLOSSARY

    query_lower = query.lower()

    def check_in_query(s: str) -> bool:
        if s.isascii():
            m = re.search(
                rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])", query_lower, re.IGNORECASE
            )
            return m is not None
        else:
            return s.lower() in query_lower

    hit_keys = []
    additions = []
    seen_lower: set[str] = set()
    for term, glossaries in table.items():
        if check_in_query(term):
            additions_seg = []
            for alias in glossaries:
                if alias.lower() not in seen_lower and not check_in_query(alias):
                    additions_seg.append(alias)
                    seen_lower.add(alias.lower())
            if additions_seg:
                additions.extend(additions_seg)
                hit_keys.append(term)

    if hit_keys:
        expand_str = " ".join(additions)
        return query + " " + expand_str, hit_keys
    else:
        return query, []
