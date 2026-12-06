"""Assemble a correction and a deliberately selected old passage, without a model."""

from plaino import Record, Source, assemble, select


def main() -> None:
    brainstorm = Record(Source("catalogue", "discussion", "1", "assistant"), "Maybe use a cloud database.")
    correction = Record(Source("catalogue", "decision", "2", "user"), "Keep this catalogue offline.")
    old_notes = Record(
        Source("research", "notes.txt", "saved-1", "document"),
        "Unrelated preface.\nStore labels as UTF-8.\nUnrelated appendix.",
    )
    question = Record(Source("catalogue", "question", "1", "user"), "How should labels be stored?")

    # Available originals are separate from current instructions and selected context.
    originals = (brainstorm, correction, old_notes, question)
    context = assemble(
        "catalogue",
        instructions=[select(correction, start=0, end=len(correction.text))],
        selected=[select(old_notes, start=19, end=41)],
        messages=[select(question, start=0, end=len(question.text))],
        max_items=3,
        max_bytes=256,
    )
    print(f"Available originals: {len(originals)}; selected items: {len(context)}")
    for item in context:
        source = item.passage.source
        print(f"{item.kind} ({source.role}, {source.key}@{source.revision}): {item.passage.text}")

    independent = Record(Source("batch-2", "question", "1", "user"), "What is 2 + 2?")
    batch = assemble(
        "batch-2",
        messages=[select(independent, start=0, end=len(independent.text))],
        max_items=1,
        max_bytes=32,
    )
    print(f"Independent batch: {batch[0].passage.text}")


if __name__ == "__main__":
    main()
