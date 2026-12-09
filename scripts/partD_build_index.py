from app.support import Retriever

if __name__ == "__main__":
    index = Retriever(rebuild=True)
    print(f"Chroma policies {index.collection.count()}, dimensions {index.dimension}, refund filter {index.dense('refund cancelled', category='RF')}")
