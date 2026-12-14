"""Linguistic rules for POS-to-role mapping, valence frames, and <GA>/<WO>/<NI> slot insertion."""

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.constants import (
    ROLE_BOUNDARY,
    ROLE_CONTENT,
    ROLE_FUNCTION,
    ROLE_HONORIFIC,
    ROLE_NONE,
)

HONORIFIC_LEMMAS: Set[str] = {
    "いただく",
    "くださる",
    "差し上げる",
    "申し上げる",
    "申す",
    "いたす",
    "なさる",
    "おっしゃる",
    "いらっしゃる",
    "ご覧になる",
    "拝見する",
    "伺う",
    "参る",
    "おる",
    "ます",
    "です",
    "れる",
    "られる",
}

HONORIFIC_PREFIXES: Set[str] = {"ご", "お", "御"}

CASE_PARTICLE_TO_ROLE: Dict[str, str] = {
    "が": "GA",
    "を": "WO",
    "に": "NI",
}

TOPIC_PARTICLE: str = "は"

CONJUNCTION_TRIGGERS: Set[str] = {
    "したがって",
    "しかし",
    "だが",
    "けれども",
    "ところが",
    "ところで",
    "そのため",
    "ゆえに",
    "すると",
    "そして",
    "また",
    "つまり",
    "なお",
    "それから",
}

CLAUSE_END_PUNCTUATION: Set[str] = {"。", "．", "！", "？", "!", "?"}

PHRASE_PAUSE_PUNCTUATION: Set[str] = {"、", "，", ","}

_CONTENT_POS_SET: Set[str] = {"名詞", "動詞", "形容詞", "形状詞", "副詞", "代名詞"}

_COPULA_LEMMAS: Set[str] = {"だ", "です", "である", "であります", "でございます"}

_PASSIVE_AUX_LEMMAS: Set[str] = {"れる", "られる"}

_FORMAL_PREDICATE_NOUNS: Set[str] = {"こと", "の", "はず", "つもり", "わけ", "もの", "予定"}

_ASPECT_AUX_VERBS: Set[str] = {"いる", "おる", "みる", "しまう", "おく", "いく", "くる"}

DONATORY_AUX_VERBS: Set[str] = {
    "あげる",
    "差し上げる",
    "やる",
    "くれる",
    "くださる",
    "もらう",
    "いただく",
}

DITRANSITIVE_VERBS: Set[str] = {
    "あげる",
    "差し上げる",
    "やる",
    "くれる",
    "くださる",
    "もらう",
    "いただく",
    "渡す",
    "送る",
    "贈る",
    "届ける",
    "貸す",
    "返す",
    "教える",
    "伝える",
    "見せる",
    "頼む",
    "与える",
    "授ける",
    "譲る",
    "預ける",
    "任せる",
    "報告する",
    "連絡する",
    "紹介する",
    "説明する",
    "言う",
    "話す",
    "聞く",
    "尋ねる",
    "質問する",
    "提出する",
    "手渡す",
}

TRANSITIVE_VERBS: Set[str] = {
    "食べる",
    "飲む",
    "買う",
    "売る",
    "作る",
    "書く",
    "読む",
    "見る",
    "聞く",
    "知る",
    "持つ",
    "取る",
    "使う",
    "開ける",
    "閉める",
    "置く",
    "入れる",
    "出す",
    "運ぶ",
    "呼ぶ",
    "探す",
    "見つける",
    "忘れる",
    "覚える",
    "選ぶ",
    "決める",
    "始める",
    "終える",
    "続ける",
    "やめる",
    "さす",
    "投函する",
    "追いかける",
    "開く",
    "発表する",
    "行う",
    "発見する",
    "引き受ける",
    "確認する",
    "導入する",
    "切る",
    "洗う",
    "壊す",
    "直す",
    "助ける",
    "守る",
    "愛する",
    "信じる",
    "待つ",
    "誘う",
    "褒める",
    "叱る",
    "押す",
    "引く",
    "投げる",
    "拾う",
    "捨てる",
    "消す",
    "つける",
    "借りる",
    "払う",
    "着る",
    "脱ぐ",
    "持つ",
    "考える",
    "理解する",
    "作成する",
    "準備する",
    "調査する",
    "分析する",
    "検討する",
    "解決する",
    "開発する",
    "設計する",
    "実装する",
    "変更する",
    "削除する",
    "追加する",
    "保存する",
    "実行する",
    "利用する",
    "使用する",
    "移行する",
    "停止する",
    "初期化する",
    "廃棄する",
    "淹れる",
    "拝見する",
}

NI_INTRANSITIVE_VERBS: Set[str] = {
    "会う",
    "合う",
    "似る",
    "勝つ",
    "負ける",
    "乗る",
    "乗り遅れる",
    "飛びつく",
    "従う",
    "逆らう",
    "気づく",
    "慣れる",
    "頼る",
    "属する",
    "関する",
    "対する",
    "向かう",
    "近づく",
    "触れる",
    "参加する",
    "出席する",
    "反対する",
    "賛成する",
    "行く",
    "来る",
    "帰る",
    "着く",
    "住む",
    "入る",
    "座る",
    "立つ",
    "登る",
    "通う",
    "戻る",
}

EXISTENTIAL_OR_STATE_VERBS: Set[str] = {
    "ある",
    "いる",
    "おる",
    "なる",
    "できる",
    "要る",
}

AGENTIVE_NOUN_LEMMAS: Set[str] = {
    "人",
    "人間",
    "先生",
    "社長",
    "部長",
    "課長",
    "社員",
    "母",
    "父",
    "兄",
    "姉",
    "弟",
    "妹",
    "子供",
    "子ども",
    "友達",
    "友人",
    "学生",
    "生徒",
    "研究者",
    "医師",
    "医者",
    "警察",
    "店員",
    "客",
    "担当",
    "担当者",
    "開発者",
    "ユーザー",
    "猫",
    "犬",
    "鳥",
    "太郎",
    "花子",
    "田中",
    "佐藤",
    "鈴木",
    "山田",
    "高橋",
}


def classify_morpheme(morpheme: Any) -> Tuple[int, bool]:
    """Map a SudachiPy Morpheme to (role_mask, is_independent)."""
    pos = morpheme.part_of_speech()
    pos0 = pos[0] if len(pos) > 0 else ""
    pos1 = pos[1] if len(pos) > 1 else ""
    lemma = morpheme.dictionary_form()
    surface = morpheme.surface()

    role = ROLE_NONE
    is_independent = False

    if pos0 in _CONTENT_POS_SET:
        if pos1 == "非自立可能" or lemma in HONORIFIC_LEMMAS:
            role |= ROLE_FUNCTION
            is_independent = False
        else:
            role |= ROLE_CONTENT
            is_independent = True
    elif pos0 in {"助詞", "助動詞"}:
        role |= ROLE_FUNCTION
        is_independent = False
    elif pos0 == "接続詞":
        role |= ROLE_BOUNDARY | ROLE_FUNCTION
        is_independent = False
    elif pos0 == "補助記号":
        role |= ROLE_BOUNDARY
        is_independent = False
    elif pos0 == "接頭辞":
        if surface in HONORIFIC_PREFIXES:
            role |= ROLE_HONORIFIC | ROLE_FUNCTION
            is_independent = False
        else:
            role |= ROLE_CONTENT
            is_independent = True
    else:
        role |= ROLE_CONTENT
        is_independent = True

    if lemma in HONORIFIC_LEMMAS:
        role |= ROLE_HONORIFIC

    return role, is_independent


def get_conjunction_span_end(morphemes: Sequence[Any], start_idx: int) -> int:
    """If `morphemes[start_idx:]` starts a conjunction trigger, return the exclusive end index; else -1."""
    m = morphemes[start_idx]
    pos = m.part_of_speech()
    pos0 = pos[0] if len(pos) > 0 else ""
    surface = m.surface()

    if pos0 == "接続詞" or surface in CONJUNCTION_TRIGGERS:
        return start_idx + 1

    # Handle multi-morpheme conjunctions in SudachiPy (e.g. "したがっ" + "て" -> "したがって")
    accumulated = ""
    max_span = min(len(morphemes), start_idx + 4)
    for end in range(start_idx + 1, max_span + 1):
        accumulated += morphemes[end - 1].surface()
        if accumulated in CONJUNCTION_TRIGGERS:
            return end
        if not any(trig.startswith(accumulated) for trig in CONJUNCTION_TRIGGERS):
            break

    return -1


def _next_non_ws_idx(morphemes: Sequence[Any], start_idx: int, limit: int) -> Optional[int]:
    idx = start_idx
    while idx < limit:
        surf = morphemes[idx].surface()
        if surf and surf.strip() != "":
            return idx
        idx += 1
    return None


def _prev_non_ws_idx(morphemes: Sequence[Any], idx: int, floor: int) -> Optional[int]:
    cur = idx - 1
    while cur >= floor:
        surf = morphemes[cur].surface()
        if surf and surf.strip() != "":
            return cur
        cur -= 1
    return None


def is_adnominal_predicate(morphemes: Sequence[Any], pred_idx: int, clause_end: int) -> bool:
    """Return True if the predicate at `pred_idx` modifies a following noun (e.g. 買った本)."""
    cur = pred_idx + 1
    while cur < clause_end:
        m = morphemes[cur]
        surf = m.surface()
        if not surf or surf.strip() == "":
            cur += 1
            continue
        pos = m.part_of_speech()
        pos0 = pos[0] if len(pos) > 0 else ""
        if pos0 == "助動詞":
            cur += 1
            continue
        if pos0 in {"名詞", "代名詞"}:
            pos1 = pos[1] if len(pos) > 1 else ""
            if m.dictionary_form() in _FORMAL_PREDICATE_NOUNS or pos1 == "非自立可能":
                after_noun = _next_non_ws_idx(morphemes, cur + 1, clause_end)
                if after_noun is not None:
                    an_pos0 = morphemes[after_noun].part_of_speech()[0]
                    an_lemma = morphemes[after_noun].dictionary_form()
                    if an_pos0 == "助動詞" or an_lemma in _COPULA_LEMMAS:
                        return False
            return True
        return False
    return False


def is_agentive_topic_head(morpheme: Any) -> bool:
    """Determine if a topic noun ('〜は') is likely an animate/agentive entity rather than an object or time."""
    pos = morpheme.part_of_speech()
    pos0 = pos[0] if len(pos) > 0 else ""
    pos1 = pos[1] if len(pos) > 1 else ""
    pos2 = pos[2] if len(pos) > 2 else ""
    lemma = morpheme.dictionary_form()

    if pos2 == "副詞可能":
        return False
    if pos0 == "代名詞":
        return True
    if pos0 == "名詞" and pos2 == "人名":
        return True
    if pos0 == "名詞" and pos1 == "固有名詞" and pos2 in {"組織", "一般"}:
        return True
    if lemma in AGENTIVE_NOUN_LEMMAS:
        return True
    return False


def _is_temporal_or_adverbial_noun(morpheme: Any) -> bool:
    pos = morpheme.part_of_speech()
    pos0 = pos[0] if len(pos) > 0 else ""
    pos2 = pos[2] if len(pos) > 2 else ""
    return pos0 == "名詞" and pos2 == "副詞可能"


def _verb_valence_from_lemma(
    morphemes: Sequence[Any], verb_idx: int, clause_start: int
) -> Set[str]:
    m = morphemes[verb_idx]
    lemma = m.dictionary_form()

    # Check compound V1 + て/で + donatory auxiliary (e.g. 教えてもらう, 買ってあげる)
    if lemma in DONATORY_AUX_VERBS:
        prev_p = _prev_non_ws_idx(morphemes, verb_idx, clause_start)
        if prev_p is not None and morphemes[prev_p].surface() in {"て", "で"}:
            prev_v = _prev_non_ws_idx(morphemes, prev_p, clause_start)
            if prev_v is not None and morphemes[prev_v].part_of_speech()[0] == "動詞":
                v1_valence = _verb_valence_from_lemma(morphemes, prev_v, clause_start)
                return set(v1_valence) | {"GA", "NI"}

    # Check compound V1 + て/で + aspectual auxiliary (e.g. 説明している, 淹れてみた)
    pos1 = m.part_of_speech()[1] if len(m.part_of_speech()) > 1 else ""
    if lemma in _ASPECT_AUX_VERBS and pos1 == "非自立可能":
        prev_p = _prev_non_ws_idx(morphemes, verb_idx, clause_start)
        if prev_p is not None and morphemes[prev_p].surface() in {"て", "で"}:
            prev_v = _prev_non_ws_idx(morphemes, prev_p, clause_start)
            if prev_v is not None and morphemes[prev_v].part_of_speech()[0] == "動詞":
                return _verb_valence_from_lemma(morphemes, prev_v, clause_start)

    # Check compound Sahen noun + する (e.g. 報告 + する, 確認 + する, 初期化 + する)
    if lemma == "する":
        prev_n = _prev_non_ws_idx(morphemes, verb_idx, clause_start)
        if prev_n is not None:
            pos = morphemes[prev_n].part_of_speech()
            if len(pos) > 0 and pos[0] == "名詞" and ("サ変可能" in pos or pos1 == "非自立可能"):
                compound = morphemes[prev_n].dictionary_form() + "する"
                if compound in DITRANSITIVE_VERBS:
                    return {"GA", "WO", "NI"}
                if compound in TRANSITIVE_VERBS:
                    return {"GA", "WO"}
                if compound in NI_INTRANSITIVE_VERBS:
                    return {"GA", "NI"}

    if lemma in DITRANSITIVE_VERBS:
        return {"GA", "WO", "NI"}
    if lemma in TRANSITIVE_VERBS:
        return {"GA", "WO"}
    if lemma in NI_INTRANSITIVE_VERBS:
        return {"GA", "NI"}
    if lemma in EXISTENTIAL_OR_STATE_VERBS:
        return {"GA"}
    return {"GA"}


def infer_predicate_valence(
    morphemes: Sequence[Any], clause_start: int, clause_end: int
) -> Tuple[Optional[int], Set[str]]:
    """Find the clause's main (non-adnominal) predicate index and its required case set."""
    main_pred_idx: Optional[int] = None
    main_pred_kind: Optional[str] = None  # "verb", "adj", "copula"

    idx = clause_start
    conj_end = -1
    while idx < clause_end:
        m = morphemes[idx]
        surf = m.surface()
        if not surf or surf.strip() == "":
            idx += 1
            continue

        if idx >= conj_end:
            conj_end = get_conjunction_span_end(morphemes, idx)
        if idx < conj_end:
            idx += 1
            continue

        pos = m.part_of_speech()
        pos0 = pos[0] if len(pos) > 0 else ""
        pos1 = pos[1] if len(pos) > 1 else ""
        lemma = m.dictionary_form()

        if pos0 == "動詞":
            # Skip honorific/passive auxiliaries like れる/られる when preceded by another verb
            if lemma in _PASSIVE_AUX_LEMMAS and main_pred_idx is not None:
                idx += 1
                continue
            if not is_adnominal_predicate(morphemes, idx, clause_end):
                main_pred_idx = idx
                main_pred_kind = "verb"
        elif pos0 in {"形容詞", "形状詞"} and pos1 != "非自立可能":
            if not is_adnominal_predicate(morphemes, idx, clause_end):
                main_pred_idx = idx
                main_pred_kind = "adj"
        elif pos0 == "助動詞" and lemma in _COPULA_LEMMAS:
            if main_pred_idx is None:
                main_pred_idx = idx
                main_pred_kind = "copula"

        idx += 1

    if main_pred_idx is None:
        return None, set()

    if main_pred_kind in {"adj", "copula"}:
        return main_pred_idx, {"GA"}

    required = _verb_valence_from_lemma(morphemes, main_pred_idx, clause_start)

    # Check passive/potential auxiliary following the main verb (drops WO requirement)
    cur = main_pred_idx + 1
    while cur < clause_end:
        cm = morphemes[cur]
        csurf = cm.surface()
        if not csurf or csurf.strip() == "":
            cur += 1
            continue
        cpos0 = cm.part_of_speech()[0] if cm.part_of_speech() else ""
        if cpos0 in {"助動詞", "動詞"} and cm.dictionary_form() in _PASSIVE_AUX_LEMMAS:
            required.discard("WO")
            break
        if cpos0 in {"助詞", "補助記号"}:
            break
        cur += 1

    return main_pred_idx, required


def analyze_clause_missing_slots(
    morphemes: Sequence[Any], clause_start: int, clause_end: int
) -> List[str]:
    """Return ordered missing required case roles (subset of ['GA', 'WO', 'NI']) for a clause."""
    main_pred_idx, required = infer_predicate_valence(morphemes, clause_start, clause_end)
    if main_pred_idx is None or not required:
        return []

    explicit_cases: Set[str] = set()
    has_topic = False
    topic_agentive = False
    topic_temporal = False

    idx = clause_start
    conj_end = -1
    while idx < clause_end:
        m = morphemes[idx]
        surf = m.surface()
        if not surf or surf.strip() == "":
            idx += 1
            continue

        if idx >= conj_end:
            conj_end = get_conjunction_span_end(morphemes, idx)
        if idx < conj_end:
            idx += 1
            continue

        pos = m.part_of_speech()
        pos0 = pos[0] if len(pos) > 0 else ""
        pos1 = pos[1] if len(pos) > 1 else ""

        # Reset inner case particles when crossing a verbal adnominal modifier (e.g. 私が昨日買った本は)
        # Keep outer topic (~は) intact, and do not clear arguments across simple adjective modifiers.
        if pos0 == "動詞" and idx < main_pred_idx:
            if is_adnominal_predicate(morphemes, idx, clause_end):
                explicit_cases.clear()
                idx += 1
                continue

        if pos0 == "助詞":
            if pos1 == "格助詞" and surf in CASE_PARTICLE_TO_ROLE:
                if surf == "に":
                    head_idx = _prev_non_ws_idx(morphemes, idx, clause_start)
                    if head_idx is not None and _is_temporal_or_adverbial_noun(morphemes[head_idx]):
                        idx += 1
                        continue
                explicit_cases.add(CASE_PARTICLE_TO_ROLE[surf])
            elif surf == TOPIC_PARTICLE and pos1 == "係助詞":
                has_topic = True
                head_idx = _prev_non_ws_idx(morphemes, idx, clause_start)
                if head_idx is not None:
                    head_m = morphemes[head_idx]
                    if is_agentive_topic_head(head_m):
                        topic_agentive = True
                    if _is_temporal_or_adverbial_noun(head_m):
                        topic_temporal = True

        idx += 1

    satisfied = set(explicit_cases)

    if has_topic and "GA" not in satisfied:
        if topic_agentive:
            satisfied.add("GA")
        elif not topic_temporal:
            if "WO" not in required:
                satisfied.add("GA")
            elif "WO" not in satisfied:
                # Inanimate non-temporal topic with transitive verb (e.g. "リンゴは食べた")
                satisfied.add("WO")

    return [role for role in ("GA", "WO", "NI") if role in required and role not in satisfied]
