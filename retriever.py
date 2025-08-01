import os
import pymupdf4llm
from os.path import isfile, join
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import Settings,VectorStoreIndex,StorageContext,load_index_from_storage
from llama_index.llms.google_genai import GoogleGenAI
from dotenv import dotenv_values


def get_llamaindex(filename: str):
    md_read = pymupdf4llm.LlamaMarkdownReader()
    data = md_read.load_data(filename)
    return data

def setup_llm():
    os.environ["GOOGLE_API_KEY"] = dotenv_values(".env")["API_KEY"]

    Settings.llm = GoogleGenAI(model="gemini-2.5-flash")
    Settings.embed_model = GoogleGenAIEmbedding(model_name="text-embedding-004")
    Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=20)
    Settings.context_window = 128000
    Settings.num_output = 32768

def main():
    setup_llm()
    persist_dir = "./storage"

    if not os.path.exists(persist_dir):
        dirfiles = [join("data", f) for f in os.listdir("data") if isfile(join("data", f))]
        documents = []
        for f in dirfiles:
            indexes = get_llamaindex(f)
            documents.extend(indexes)
        index = VectorStoreIndex.from_documents(documents)
        index.storage_context.persist(persist_dir=persist_dir)
    else:
        storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
        index = load_index_from_storage(storage_context=storage_context)

    query_engine = index.as_query_engine()

    prompt = ""
    while prompt != "exit":
        if prompt != "":
            response = query_engine.query(prompt)
            print(response.response + "\n\n")
        prompt = input("Your question: ")


if __name__ == "__main__":
    main()

