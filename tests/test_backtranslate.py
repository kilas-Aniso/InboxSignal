"""Free rewording by round-trip translation, with a fake translator. Made-up data."""

import pytest

from inboxsignal.data.backtranslate import (
    backtranslate,
    backtranslate_text,
    mask,
    missing_facts,
    protected_terms,
    segments,
    unmask,
)
from inboxsignal.data.dataset import Example


def ex(i=1, company="Globex Dynamics", source="synthetic", label="RECEIVED"):
    return Example(
        id=f"syn_{i:04d}", source=source, company=company, company_key=company.lower()[:6],
        role="Data Intern (JR1234)", requisition="JR1234", sender_domain="example.com",
        received_at="2026-11-18T09:02:00-05:00",
        subject="Application received: Data Intern",
        body_text="Hi [CANDIDATE],\n\nThank you for applying to the Data Intern role (JR1234) "
        "at Globex Dynamics. We will review it soon.\n\nBest,\nGlobex Dynamics Careers",
        label=label,
    )  # fmt: skip


def rewording(texts, src, tgt, sample, seed):
    """Pretend translation: the 'back' leg swaps a few words, like real MT does."""
    if tgt != "en":
        return [f"<{tgt}>{t}" for t in texts]
    swaps = {"Thank you for applying to": "Thanks for applying for", "soon": "shortly"}
    out = []
    for t in texts:
        t = t.removeprefix("<fr>").removeprefix("<de>")
        for a, b in swaps.items():
            t = t.replace(a, b)
        out.append(t)
    return out


def test_mask_and_unmask_round_trip():
    e = ex()
    text = "Globex Dynamics: Data Intern (JR1234) for [CANDIDATE]"
    masked, found = mask(text, protected_terms(e))
    assert "Globex" not in masked and "JR1234" not in masked and "[CANDIDATE]" not in masked
    assert unmask(masked, found) == text
    assert unmask(masked.replace("ZZ", "", 1), found) is None


def test_segments_keep_blank_lines():
    assert segments("A one. B two!\n\nC\nD") == [["A one.", "B two!"], [], ["C"], ["D"]]


def test_facts_survive_and_wording_changes():
    e = ex()
    [out], stats = backtranslate([e], [], rewording)
    assert out.id == "syn_0001_btfr" and out.label == "RECEIVED"
    assert (
        "Thanks for applying for the Data Intern role (JR1234) at Globex Dynamics" in out.body_text
    )
    assert "shortly" in out.body_text and "[CANDIDATE]" in out.body_text
    assert stats.written == 1 and stats.skipped == 0


def test_sentence_that_loses_a_fact_keeps_original():
    def lossy(texts, src, tgt, sample, seed):
        return [t.replace("ZZ", "") if tgt == "en" else t for t in texts]

    terms = protected_terms(ex())
    text = "Thank you for applying to Globex Dynamics today."
    assert backtranslate_text(text, terms, lossy, "fr", 0) == text


def test_unchanged_rewrites_are_dropped():
    identity = lambda texts, *a: list(texts)  # noqa: E731
    out, stats = backtranslate([ex()], [], identity)
    assert out == [] and stats.skipped == 1


def test_pivots_make_one_variant_each_and_skip_test_companies():
    syn = [ex(1), ex(2, company="Acme Bank")]
    real = [ex(9, company="Acme", source="real", label="REJECTED")]
    out, stats = backtranslate(syn, real, rewording, pivots=("fr", "de"))
    assert [e.id for e in out] == ["syn_0001_btfr", "syn_0001_btde"]
    assert stats.skipped_test_company == 1


def test_real_emails_are_refused():
    with pytest.raises(ValueError, match="only synthetic"):
        backtranslate([ex(source="real")], [], rewording)


def test_missing_facts_only_counts_facts_the_original_had():
    e = ex()
    assert missing_facts(e, e.subject, e.body_text) == []
    lost = missing_facts(e, "Hello", "Hi there")
    assert len(lost) == 4  # company, role, requisition, [CANDIDATE]
    no_role = Example(**{**e.to_dict(), "subject": "Hi", "body_text": "Hi [CANDIDATE]"})
    assert missing_facts(no_role, "Hello", "Hello [CANDIDATE]") == []
