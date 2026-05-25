import os
from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredHTMLLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# Load Environment
load_dotenv()

DATA_FOLDER = 'data'
VECTOR_DB_PATH = 'finance_faiss_index'

# Load HTMLs

documents = []
for j,file in enumerate(os.listdir(DATA_FOLDER)):
    if file.endswith('.htm'):
        loader = UnstructuredHTMLLoader(os.path.join(DATA_FOLDER,file))
        documents.extend(loader.load())
        # print(j)

print(f"Loaded {len(documents)} HTMLs... ")

# Split the Text

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
)

chunks = text_splitter.split_documents(documents)
print(f"Created {len(chunks)} text chunks")


#Embeddings
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=os.environ["OPENAI_API_KEY"],
)

# Store in Vectore DB
vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local(VECTOR_DB_PATH)

print("Data Indexed Successfully..")