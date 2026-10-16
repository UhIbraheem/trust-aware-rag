from tarag.fetch_papers import titles_match


def test_titles_match_case_and_punctuation():
    assert titles_match("RAGAs: Automated Evaluation", "Ragas: automated evaluation")
    assert titles_match("Self-aware Knowledge", "Self aware knowledge")


def test_titles_match_subtitle_and_llm_abbreviation():
    assert titles_match("A Survey of Widget Systems in Large Language Models",
                        "Towards Better Widgets: A Survey of Widget Systems in LLMs")


def test_titles_do_not_match_on_prefix_words():
    assert not titles_match("Corrective Retrieval Augmented Generation",
                            "Self-Corrective Retrieval Augmented Generation")
