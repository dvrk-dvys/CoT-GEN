from types import SimpleNamespace

from scripts.gen_training_data import word_rows


def test_token_span_and_sentence_local_heads_are_preserved():
    def word(index, text, head):
        return SimpleNamespace(
            id=index, text=text, lemma=text, upos="X", feats=None, head=head, deprel="dep"
        )

    contraction = SimpleNamespace(
        text="don't", start_char=0, end_char=5, ner="O", words=[word(1, "do", 0), word(2, "n't", 1)]
    )
    place = SimpleNamespace(
        text="Berlin", start_char=7, end_char=13, ner="S-GPE", words=[word(1, "Berlin", 0)]
    )
    doc = SimpleNamespace(
        sentences=[SimpleNamespace(tokens=[contraction]), SimpleNamespace(tokens=[place])]
    )
    rows = list(word_rows(doc))
    assert [(r["sentence_id"], r["word_id"], r["head"]) for r in rows] == [
        (1, 1, 0),
        (1, 2, 1),
        (2, 1, 0),
    ]
    assert [r["word"] for r in rows] == ["do", "n't", "Berlin"]
    assert rows[0]["token"] == rows[1]["token"] == "don't"
    assert rows[0]["start_char"] == rows[1]["start_char"] == 0
    assert rows[0]["end_char"] == rows[1]["end_char"] == 5
    assert rows[2]["token_ner"] == "S-GPE"
