"""Semantic, syntactic, and lexical features via spaCy NLP."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import spacy

from . import Transcript

_NLP: spacy.Language | None = None


def _get_nlp(model: str = "en_core_web_trf") -> spacy.Language:
    global _NLP
    if _NLP is None:
        try:
            _NLP = spacy.load(model)
        except OSError:
            print(f"[nlp] {model} not found — falling back to en_core_web_sm")
            _NLP = spacy.load("en_core_web_sm")
    return _NLP


# ── POS tag groups (Universal Dependencies) ────────────────────────────

_CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV"}
_FUNCTION_POS = {"ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ"}
_LIGHT_VERBS = {"be", "have", "do", "go", "get", "make", "take", "give", "come", "put"}
_INDEFINITE_PRONOUNS = {
    "something",
    "someone",
    "somebody",
    "anything",
    "anyone",
    "anybody",
    "everything",
    "everyone",
    "everybody",
    "nothing",
    "no one",
    "nobody",
    "thing",
    "things",
    "stuff",
    "one",
    "ones",
    "whatchamacallit",
    "whatnot",
}


@dataclass
class NLPFeatures:
    speaker: str

    # lexical diversity
    type_token_ratio: float = 0.0
    mattr_50: float = 0.0  # moving-average TTR, window=50
    brunets_index: float = 0.0  # W = N^(V^-0.172)
    honores_statistic: float = 0.0  # H = 100 * log(N) / (1 - V1/V)

    # word-level
    total_tokens: int = 0
    total_types: int = 0
    mean_word_length: float = 0.0

    # POS rates (fraction of total tokens)
    noun_rate: float = 0.0
    verb_rate: float = 0.0
    adj_rate: float = 0.0
    adv_rate: float = 0.0
    pronoun_rate: float = 0.0
    preposition_rate: float = 0.0
    conjunction_rate: float = 0.0
    determiner_rate: float = 0.0

    content_word_ratio: float = 0.0
    function_word_ratio: float = 0.0
    light_verb_rate: float = 0.0
    indefinite_pronoun_rate: float = 0.0

    # sentence-level
    sentence_count: int = 0
    mean_sentence_length_words: float = 0.0
    mean_sentence_length_tokens: float = 0.0

    # syntactic complexity
    clause_count: int = 0
    clause_density: float = 0.0  # clauses per sentence
    mean_dependency_distance: float = 0.0
    max_tree_depth: int = 0
    mean_tree_depth: float = 0.0
    subordination_ratio: float = 0.0  # subordinate clauses / total clauses

    # propositional / idea density
    propositional_density: float = 0.0  # (verbs+adj+adv+prep+conj) / total
    idea_density: float = 0.0  # propositions per word (approx)

    named_entity_count: int = 0
    named_entity_rate: float = 0.0

    pos_distribution: dict[str, int] = field(default_factory=dict)

    # readability (via textstat)
    flesch_reading_ease: float = 0.0
    flesch_kincaid_grade: float = 0.0


def _mattr(tokens: list[str], window: int = 50) -> float:
    """Moving-Average Type-Token Ratio."""
    if len(tokens) < window:
        return len(set(tokens)) / len(tokens) if tokens else 0.0
    ratios: list[float] = []
    for i in range(len(tokens) - window + 1):
        chunk = tokens[i : i + window]
        ratios.append(len(set(chunk)) / window)
    return sum(ratios) / len(ratios)


def _brunets_index(n: int, v: int) -> float:
    if n == 0 or v == 0:
        return 0.0
    return n ** (v**-0.172)


def _honores_statistic(n: int, v: int, v1: int) -> float:
    if v == 0 or v == v1:
        return 0.0
    return 100.0 * math.log(n) / (1.0 - v1 / v)


def _tree_depth(token: spacy.tokens.Token) -> int:
    depth = 0
    current = token
    while current.head != current:
        depth += 1
        current = current.head
    return depth


def _count_clauses(sent: spacy.tokens.Span) -> tuple[int, int]:
    """Return (total_clauses, subordinate_clauses) in a sentence."""
    clause_deps = {"csubj", "ccomp", "xcomp", "advcl", "acl", "relcl"}
    total = 1  # root clause
    subordinate = 0
    for token in sent:
        if token.dep_ in clause_deps:
            total += 1
            subordinate += 1
    return total, subordinate


def extract_nlp_features(
    transcript: Transcript,
    speaker: str,
    spacy_model: str = "en_core_web_trf",
) -> NLPFeatures:
    text = transcript.full_text(speaker)
    if not text.strip():
        return NLPFeatures(speaker=speaker)

    nlp = _get_nlp(spacy_model)
    doc = nlp(text)

    feats = NLPFeatures(speaker=speaker)

    tokens = [t for t in doc if not t.is_punct and not t.is_space]
    token_texts = [t.lower_ for t in tokens]

    feats.total_tokens = len(tokens)
    types = set(token_texts)
    feats.total_types = len(types)

    if not tokens:
        return feats

    n = feats.total_tokens
    v = feats.total_types

    # lexical diversity
    feats.type_token_ratio = v / n
    feats.mattr_50 = _mattr(token_texts, window=50)
    feats.brunets_index = _brunets_index(n, v)
    freq = Counter(token_texts)
    v1 = sum(1 for count in freq.values() if count == 1)  # hapax legomena
    feats.honores_statistic = _honores_statistic(n, v, v1)

    feats.mean_word_length = sum(len(t) for t in token_texts) / n

    # POS distribution
    pos_counts: Counter[str] = Counter()
    for t in tokens:
        pos_counts[t.pos_] += 1
    feats.pos_distribution = dict(pos_counts)

    feats.noun_rate = pos_counts.get("NOUN", 0) / n
    feats.verb_rate = pos_counts.get("VERB", 0) / n
    feats.adj_rate = pos_counts.get("ADJ", 0) / n
    feats.adv_rate = pos_counts.get("ADV", 0) / n
    feats.pronoun_rate = pos_counts.get("PRON", 0) / n
    feats.preposition_rate = pos_counts.get("ADP", 0) / n
    feats.conjunction_rate = (
        pos_counts.get("CCONJ", 0) + pos_counts.get("SCONJ", 0)
    ) / n
    feats.determiner_rate = pos_counts.get("DET", 0) / n

    content_count = sum(pos_counts.get(p, 0) for p in _CONTENT_POS)
    function_count = sum(pos_counts.get(p, 0) for p in _FUNCTION_POS)
    feats.content_word_ratio = content_count / n
    feats.function_word_ratio = function_count / n

    # light verbs (be, have, do, go … — vague verbs overused in MCI)
    light_count = sum(
        1 for t in tokens if t.pos_ == "VERB" and t.lemma_.lower() in _LIGHT_VERBS
    )
    verb_total = pos_counts.get("VERB", 0)
    feats.light_verb_rate = light_count / verb_total if verb_total else 0.0

    # indefinite pronouns (thing, something, stuff — word-finding difficulty proxy)
    indef_count = sum(1 for t in tokens if t.lower_ in _INDEFINITE_PRONOUNS)
    feats.indefinite_pronoun_rate = indef_count / n

    # sentence-level
    sents = list(doc.sents)
    feats.sentence_count = len(sents)
    if sents:
        sent_lengths = [
            len([t for t in s if not t.is_punct and not t.is_space]) for s in sents
        ]
        feats.mean_sentence_length_words = sum(sent_lengths) / len(sent_lengths)

    # syntactic complexity
    total_clauses = 0
    total_subordinate = 0
    tree_depths: list[int] = []
    dep_distances: list[int] = []

    for sent in sents:
        c_total, c_sub = _count_clauses(sent)
        total_clauses += c_total
        total_subordinate += c_sub

        for token in sent:
            if not token.is_punct and not token.is_space:
                dep_distances.append(abs(token.i - token.head.i))
                tree_depths.append(_tree_depth(token))

    feats.clause_count = total_clauses
    feats.clause_density = (
        total_clauses / feats.sentence_count if feats.sentence_count else 0.0
    )
    feats.subordination_ratio = (
        total_subordinate / total_clauses if total_clauses else 0.0
    )

    if dep_distances:
        feats.mean_dependency_distance = sum(dep_distances) / len(dep_distances)
    if tree_depths:
        feats.max_tree_depth = max(tree_depths)
        feats.mean_tree_depth = sum(tree_depths) / len(tree_depths)

    # propositional density: (verbs + adj + adv + prepositions + conjunctions) / total
    prop_count = sum(
        pos_counts.get(p, 0) for p in ("VERB", "ADJ", "ADV", "ADP", "SCONJ", "CCONJ")
    )
    feats.propositional_density = prop_count / n

    # idea density ≈ propositions (clauses) per word
    feats.idea_density = total_clauses / n if n else 0.0

    # named entities
    feats.named_entity_count = len(doc.ents)
    feats.named_entity_rate = feats.named_entity_count / n

    # readability
    try:
        import textstat

        feats.flesch_reading_ease = textstat.flesch_reading_ease(text)
        feats.flesch_kincaid_grade = textstat.flesch_kincaid_grade(text)
    except ImportError:
        pass

    return feats
