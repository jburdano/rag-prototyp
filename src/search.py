from src.retrieval import Retriever


def main() -> None:
    retriever = Retriever()
    question = input("Frage: ")
    for r in retriever.search(question):
        print(f"{r['score']:.3f}  {r['source']}")
        print(f"   {r['text'][:120]}...\n")


if __name__ == "__main__":
    main()
