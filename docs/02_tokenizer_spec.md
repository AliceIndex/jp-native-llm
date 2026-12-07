# 02. IME型日本語トークナイザおよび構造スロット挿入エンジン実装仕様書

## 1. コーディングAIへの指示（役割と実装対象）
あなたは本プロジェクトのトークナイザモジュール実装を担当するエンジニアである。
`docs/01_architecture_spec.md` で定義された全体設計・定数（`src/constants.py`）・データ契約（`src/contracts.py`）に基づき、以下の3ファイルを実装すること：
1. `src/tokenizer/rules.py`：品詞マッピング、敬語判定、および `<SUBJ>` 挿入判定の純粋関数群
2. `src/tokenizer/ime_tokenizer.py`：SudachiPyを用いた形態素分割、4テンソル構築、語彙管理・保存/読込クラス
3. `tests/test_tokenizer.py`：`pytest` で実行可能な単体テストスイート

実装にあたっては、以下の原則を厳守すること：
- 定数（`PAD_ID`, `ROLE_CONTENT` 等）や `ModelInputBatch` は独自再定義せず、必ず `src/constants.py` と `src/contracts.py` からインポートすること。
- 推論時および評価時の再現性を担保するため、語彙辞書（`vocab.json`）の保存・読み込み機能、および語彙の凍結（`freeze_vocab=True`）モードを必ず実装すること。

---

## 2. モジュール1：`src/tokenizer/rules.py` 詳細仕様

形態素解析器（SudachiPyの `Morpheme` オブジェクト）から文法的役割とスロット挿入条件を抽出するロジックを実装する。

### 2.1 辞書・トリガー定数
- **`HONORIFIC_LEMMAS`**（基本形ベースで敬語・謙譲語・丁寧語・授受動詞を判定する集合）：
  - `{"いただく", "くださる", "差し上げる", "申し上げる", "申す", "いたす", "なさる", "おっしゃる", "いらっしゃる", "ご覧になる", "拝見する", "伺う", "参る", "おる", "ます", "です", "れる", "られる"}`
- **`HONORIFIC_PREFIXES`**（美化語・敬語接頭辞）：
  - `{"ご", "お", "御"}`（品詞が「接頭辞」の場合に限定して適用）
- **`SUBJECT_PARTICLES`**（主格・主題を示す助詞）：
  - `{"は", "が", "も"}`
- **`CONJUNCTION_TRIGGERS`**（主語転換や論理接続を示し、後続での主語省略を誘発しやすい接続詞）：
  - `{"したがって", "しかし", "だが", "けれども", "ところが", "ところで", "そのため", "ゆえに", "すると", "そして", "また", "つまり", "なお"}`
- **`CLAUSE_END_PUNCTUATION`**（節および文の終端記号）：
  - `{"。", "．", "！", "？", "!", "?"}`
- **`PHRASE_PAUSE_PUNCTUATION`**（読点・節内区切り記号）：
  - `{"、", "，", ","}`

### 2.2 必須関数仕様

#### ① `classify_morpheme(morpheme) -> tuple[int, bool]`
SudachiPyの1形態素を受け取り、`(role_mask: int, is_independent: bool)` を返す。
1. `pos = morpheme.part_of_speech()`（`pos[0]`: 品詞大分類, `pos[1]`: 品詞中分類）
2. `lemma = morpheme.dictionary_form()`, `surface = morpheme.surface()`
3. ルール判定（ビット論理和で重ね合わせ）：
   - **`pos[0] in {"名詞", "動詞", "形容詞", "形状詞", "副詞", "代名詞"}`**：
     - `pos[1] == "非自立可能"` または `lemma in HONORIFIC_LEMMAS` の場合：`role |= ROLE_FUNCTION`、`is_independent = False`
     - それ以外の場合：`role |= ROLE_CONTENT`、`is_independent = True`
   - **`pos[0] in {"助詞", "助動詞"}`**：
     - `role |= ROLE_FUNCTION`、`is_independent = False`
   - **`pos[0] == "接続詞"`**：
     - `role |= (ROLE_BOUNDARY | ROLE_FUNCTION)`、`is_independent = False`
   - **`pos[0] == "補助記号"`**：
     - `role |= ROLE_BOUNDARY`、`is_independent = False`
   - **`pos[0] == "接頭辞"`**：
     - `surface in HONORIFIC_PREFIXES` の場合：`role |= (ROLE_HONORIFIC | ROLE_FUNCTION)`、`is_independent = False`
     - それ以外：`role |= ROLE_CONTENT`、`is_independent = True`
   - **その他の品詞（感動詞、連体詞など）**：
     - `role |= ROLE_CONTENT`、`is_independent = True`
4. **敬語フラグの追加付与**：
   - `lemma in HONORIFIC_LEMMAS` を満たす場合、無条件で `role |= ROLE_HONORIFIC` を追加する。

#### ② `has_explicit_subject_ahead(morphemes: list, start_idx: int, lookahead: int = 8) -> bool`
`start_idx` 以降、最大 `lookahead` 形態素（または次の読点・句点・述語動詞に到達するまで）を前方走査し、明示的な主語が存在するかを判定する。
- 走査中に `pos[0] == "補助記号"`（句読点・括弧閉じ）に到達したら走査を打ち切り `False` を返す。
- 走査中に `pos[0] == "動詞"` かつ `pos[1] == "一般"`（本動詞）に到達した場合、主語が明示されないまま述語に入ったとみなし `False` を返す。
- 走査中に `pos[0] == "助詞"` かつ `morpheme.surface() in SUBJECT_PARTICLES`（「は」「が」「も」）が見つかった場合、`True` を返す。

---

## 3. モジュール2：`src/tokenizer/ime_tokenizer.py` 詳細仕様

`ProposedIMETokenizer` クラスを実装する。

### 3.1 初期化と語彙管理
```python
class ProposedIMETokenizer:
    def __init__(
        self,
        max_vocab_size: int = 32000,
        split_mode: str = "A",       # "A"(短単位), "B"(中単位), "C"(長単位)
        freeze_vocab: bool = False,  # Trueの場合、未知語はすべて UNK_ID にマッピング
    ):

```

* 初期語彙辞書（`token_to_id`）には `src/constants.py` の予約ID（`PAD_ID`〜`UNK_ID`）を登録し、通常語彙は `RESERVED_OFFSET`（`32`）から連番で割り当てる。
* 以下のメソッドを必ず実装すること：
* `save_vocab(filepath: str) -> None`：語彙辞書と設定をJSON形式で保存する。
* `@classmethod def load_vocab(cls, filepath: str, freeze_vocab: bool = True) -> "ProposedIMETokenizer"`：保存したJSONからトークナイザを復元する。
* `decode(token_ids: list[int], skip_special_tokens: bool = False) -> str`：ID列を文字列に復元する（`skip_special_tokens=True` のときは `<PAD>`, `<BOS>`, `<EOS>`, `<SUBJ>`, `<FIELD>` を除外）。



### 3.2 系列エンコードアルゴリズム（`encode_single`）

1テキストを処理する際の厳密な状態遷移ルールは以下の通りとする：

1. **初期化**：
* `ids = [BOS_ID]`, `roles = [ROLE_BOUNDARY]`, `phrases = [0]`, `clauses = [0]`, `tokens = ["<BOS>"]`
* `phrase_id = 1`, `clause_id = 1`, `pending_subj_check = False`, `raw_char_count = 0`
* テキスト先頭（第1文の開始時）に主語が省略されているケースも捉えるため、初期状態で `pending_subj_check = True` とする。


2. **形態素ループ**（`sudachi.tokenize(text, mode)` の各形態素 `m` に対して）：
* `max_len` 制限チェック：`len(ids) >= max_len - 2` に達したらループを終了する（`<FIELD>` や `<EOS>` の余地を残すため）。
* 空白文字のみのトークンはスキップ（ただし全角スペース等の意図的区切りは `ROLE_BOUNDARY` として扱ってもよい）。
* `role, is_independent = classify_morpheme(m)` を呼び出す。
* **Step A：`<SUBJ>` 挿入判定**
* `pending_subj_check` が `True` であり、かつ現在のトークンが読点（`PHRASE_PAUSE_PUNCTUATION`）および文末記号（`CLAUSE_END_PUNCTUATION`）でない場合：
* `has_explicit_subject_ahead(morphemes, idx)` が `False` ならば、現在のトークンの**直前**に `<SUBJ>` を挿入する：
* `ids.append(SUBJ_ID)`
* `roles.append(ROLE_SUBJ_SLOT)`
* `phrases.append(phrase_id)`
* `clauses.append(clause_id)`
* `tokens.append("<SUBJ>")`
* `phrase_id += 1`


* 挿入の有無に関わらず、`pending_subj_check = False` にリセットする。




* **Step B：文節スパン（`phrase_span_ids`）の更新**
* `is_independent` が `True` の場合：
* 直前のトークンが自立語（`ROLE_CONTENT`）でなければ、新しい文節の開始とみなして `phrase_id += 1` する（連続する名詞「大規模」「モデル」などは同一の `phrase_id` に結合される）。




* **Step C：主格助詞による直前語へのロール追加付与**
* 現在の形態素が助詞であり、`surface in {"は", "が"}` の場合、直前のトークンが `ROLE_CONTENT` を持っていれば `roles[-1] |= ROLE_SUBJ_SLOT` を適用する。


* **Step D：形態素トークンの追加**
* `tid` を語彙辞書から取得（未登録かつ `not freeze_vocab` なら新規追加、満杯または `freeze_vocab` なら `UNK_ID`）。
* `ids.append(tid)`, `roles.append(role)`, `phrases.append(phrase_id)`, `clauses.append(clause_id)`, `tokens.append(surface)`
* `raw_char_count += len(surface)`


* **Step E：次トークン向けのトリガー更新**
* 接続詞（`pos[0] == "接続詞"` または `surface in CONJUNCTION_TRIGGERS`）または読点（`surface in PHRASE_PAUSE_PUNCTUATION`）の場合：`pending_subj_check = True` をセットする。
* 文末記号（`surface in CLAUSE_END_PUNCTUATION`）の場合：
* `len(ids) < max_len - 1` であれば、現在の節の終端アンカーとして `<FIELD>` を挿入する：
* `ids.append(FIELD_ID)`, `roles.append(ROLE_BOUNDARY)`, `phrases.append(phrase_id)`, `clauses.append(clause_id)`, `tokens.append("<FIELD>")`


* `phrase_id += 1`, `clause_id += 1`, `pending_subj_check = True`（次の文の冒頭でも主語省略をチェックする）に更新する。






3. **終端処理**：
* `ids.append(EOS_ID)`, `roles.append(ROLE_BOUNDARY)`, `phrases.append(phrase_id)`, `clauses.append(clause_id)`, `tokens.append("<EOS>")`
* `raw_char_count = max(raw_char_count, 1)`



### 3.3 バッチエンコード（`batch_encode`）

```python
def batch_encode(
    self,
    texts: list[str],
    max_len: int = 512,
    device: torch.device | str = "cpu",
) -> ModelInputBatch:

```

* バッチ内の最大系列長 $L$ に合わせてパディングを行う。
* パディング部分の埋め値契約：
* `input_ids`：`PAD_ID`（`0`）
* `role_ids`：`0`（`uint8`）
* `phrase_span_ids`：`0`（`int32`）
* `clause_span_ids`：`0`（`int32`）
* `tokens_str`：`"<PAD>"`


* 戻り値として `src/contracts.py` の `ModelInputBatch` インスタンスを生成して返す（`__post_init__` バリデーションを通過すること）。

---

## 4. 単体テスト仕様（`tests/test_tokenizer.py`）

コーディングAIは `pytest` で全件パスする以下のテストケースを実装すること：

1. **`test_tensor_contract_and_shapes`**：
* 長さの異なる3文を含むバッチを `batch_encode` に渡し、返却された `ModelInputBatch` の全4テンソルが `(3, L)` の同一形状であり、`dtype` がそれぞれ `int64`, `uint8`, `int32`, `int32` であることを検証する。


2. **`test_zero_pronoun_subj_insertion`**：
* 明示的主語がある文（例：`"私は昨日、図書館へ行った。"`）では `<SUBJ>` が挿入されないこと、および接続詞後に主語が省略された文（例：`"雨が降った。したがって、傘をさした。"`）では `したがって、` の直後に `SUBJ_ID`（ロール `ROLE_SUBJ_SLOT`）が挿入されることを検証する。


3. **`test_clause_and_field_boundaries`**：
* 2文からなるテキスト（`"猫が鳴いた。犬が走った。"`）において、1文目の句点直後に `FIELD_ID` が挿入され、1文目と2文目で `clause_span_ids` の値が明確にインクリメント（分離）されていることを検証する。


4. **`test_compound_noun_phrase_grouping`**：
* 連続する複合名詞（例：`"大規模言語モデル"`）がSudachiPyのAモードで分割された際、同一の `phrase_span_ids` にまとめられていることを検証する。


5. **`test_honorific_and_subject_particle_roles`**：
* `"先生がいらっしゃいました。"` において、`"先生"` に `ROLE_SUBJ_SLOT` が付与され、`"いらっしゃい"` と `"まし"` に `ROLE_HONORIFIC` が付与されていることを検証する。


6. **`test_vocab_save_load_and_freeze`**：
* `save_vocab` で一時ファイル（`tmp_path`）に保存し、`load_vocab(..., freeze_vocab=True)` で読み込んだインスタンスに未知語を含む文を入力した際、語彙サイズが増えず `UNK_ID` が割り当てられることを検証する。



```