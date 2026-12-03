from app.services.vector_store import get_embeddings

def main():
    print("Loading local Hugging Face embedding model...")
    embeddings = get_embeddings()
    text = (
        "Our company provides 18 annual leave days "
        "to every eligible employee."
    )
    vector = embeddings.embed_query(text)
    print("\nLocal embedding successful!")
    print("Vector dimensions:", len(vector))
    print("First five values:", vector[:5])

if __name__ == "__main__":
    main()
