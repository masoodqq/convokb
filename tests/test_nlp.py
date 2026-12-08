from convokb import nlp


def test_redacts_email_phone_card():
    text = "Email me at jane.doe@example.com or call (415) 555-0199. Card 4111 1111 1111 1111."
    out, counts = nlp.redact_pii(text)
    assert "example.com" not in out and "555-0199" not in out and "4111" not in out
    assert counts == {"EMAIL": 1, "PHONE": 1, "CARD": 1}


def test_does_not_redact_ordinary_numbers():
    out, counts = nlp.redact_pii("Refunds take 3 to 5 business days and cost $150.")
    assert not counts and "$150" in out


def test_entities_money_duration_and_gazetteer():
    ents = nlp.extract_entities("Unlimited Plus is $55 per month; refund in 3 to 5 business days over 5G.",
                                {"PRODUCT": ["Unlimited Plus"]})
    labels = {(e["label"], e["text"]) for e in ents}
    assert ("MONEY", "$55") in labels
    assert ("PRODUCT", "Unlimited Plus") in labels
    assert any(lbl == "DURATION" for lbl, _ in labels) and ("TECH", "5G") in labels


def test_sentiment_polarity_and_negation():
    assert nlp.sentiment("This is terrible and unacceptable") < -0.5
    assert nlp.sentiment("Perfect, thanks so much!") > 0.5
    assert nlp.sentiment("not great") < 0


def test_intent():
    assert nlp.classify_intent("I want to cancel, what is the early termination fee")[0] == "cancellation"
    assert nlp.classify_intent("hello there")[0] == "other"


def test_chunk_text_respects_budget_and_overlaps():
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(40))
    chunks = nlp.chunk_text(text, max_tokens=50, overlap=10)
    assert len(chunks) > 1
    assert all(c.n_tokens <= 50 for c in chunks)
    first_tail = chunks[0].text.split(". ")[-1]
    assert first_tail.rstrip(".") in chunks[1].text  # overlap carried forward


def test_chunk_transcript_never_splits_turns():
    turns = [{"turn_index": i, "speaker": "agent" if i % 2 else "customer", "start_sec": i, "end_sec": i + 1,
              "text": "word " * 20} for i in range(10)]
    chunks = nlp.chunk_transcript(turns, max_tokens=50, overlap_turns=1)
    assert len(chunks) > 1
    for c in chunks:
        assert all(line.split(": ", 1)[1].strip() == ("word " * 20).strip() for line in c.text.splitlines())
    assert chunks[1].meta["turn_range"][0] == chunks[0].meta["turn_range"][1]  # 1-turn overlap
