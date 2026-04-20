import gradio as gr
import dotenv, tempfile, asyncio
import os
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader, Docx2txtLoader, UnstructuredWordDocumentLoader, PyPDFLoader
from langchain_groq.chat_models import ChatGroq
from langchain.chains import RetrievalQA, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
import logging
# from google.colab import userdata # Import userdata - Removed for portability

dotenv.load_dotenv()

# ============ API_KEY_GROQ =============
# API_GROQ_KEY = input("Entrer la clé api") # This line is commented out because we will get the key from environment variable
API_GROQ_KEY = os.getenv("API_GROQ_KEY") # Get API key from environment variables
if not API_GROQ_KEY:
    raise ValueError("GROQ_API_KEY is not set in environment variables.")
    # raise ValueError("GROQ_API_KEY is not set in Colab secrets.") # Original error message

# ============ Logging ============
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
# Correct the default model choice to one of the available options
llm_default = "meta-llama/llama-4-maverick-17b-128e-instruct"

# Store the uploaded file path globally or pass it explicitly
uploaded_file_path = None

# ============ FONCTION POUR CHARGER LE FICHIER ============
def load_file(file):
    if not file:
        return None, "Veuillez télécharger un fichier."

    # Check if the input is a file path string or a Gradio File object
    if isinstance(file, str):
        file_path = file
    elif hasattr(file, 'name'):
        file_path = file.name
    else:
        return None, "Type de fichier non supporté."


    extension = os.path.splitext(file_path)[1].lower() # Use file_path
    print("Chemin du fichier:", file_path)
    print("Extension détectée:", extension)

    if extension == ".pdf":
        loader = PyPDFLoader(file_path)
    elif extension in [".doc", ".docx"]:
        loader = Docx2txtLoader(file_path)
    elif extension in [".txt", ".md"]:
        loader = TextLoader(file_path)
    else:
        return None, f"Type de fichier non supporté : {extension}"

    try:
        document = loader.load()
    except Exception as e:
        return None, f"Erreur lors du chargement du fichier: {str(e)}"

    return document, None

# ============= TEXT SPLITTING AND INDEXATION =============
def splitting_text(document):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    text_chunks = text_splitter.split_documents(document)
    return text_chunks

# ============ VECTORISATION ET EMBEDDINGS =============
def vector_store(text_chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    # Create a temporary directory for the Chroma database
    with tempfile.TemporaryDirectory() as tmpdir:
        vectordb = Chroma.from_documents(documents=text_chunks,
                                         embedding=embeddings,
                                         persist_directory=tmpdir) # Persist to temporary directory
        return vectordb

# ============ Processus de requête =============
# The process_query function signature was incorrect for Gradio ChatInterface
def process_query(user_query, history): # Removed file_input and model_choice from signature
    global uploaded_file_path # Access the global variable
    global llm_default # Access the global variable for model choice

    if not uploaded_file_path:
         return "Veuillez d'abord télécharger un fichier."


    if not API_GROQ_KEY:
        return "Veuillez entrer une clé API GROQ."

    document, error_message = load_file(uploaded_file_path) # Use the global variable
    if error_message:
        return error_message

    text_chunks = splitting_text(document)
    vectordb = vector_store(text_chunks)

    retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    llm_groq = ChatGroq(api_key=API_GROQ_KEY, model_name=llm_default, temperature=0.8) # Use the global variable

    prompt_template = ChatPromptTemplate.from_template(
        """Tu es un assistant IA intelligent qui aide les utilisateurs à répondre à leurs questions en te basant uniquement sur les documents fournis,
        Tu es un expert en IA, un ingénieur en intelligence artificielle capable de fournir des details sur un sujet donné, un document et de faires des résumés,
        Tu te chargeras de répondre aux questions en utilisant uniquement les documents fournis par l'utilisateur ou en faisant des recherches sur internet.
        Mais attention, tu dois chercher jusqu'à ton trois couches, si la qquestion posé par l'utilisateur n'existe pas ou ne peut pas avoir une réponse, tu n'as pas le droit de repondre,
        si tu ne sais pas alors ne répond pas non plus.

        Question: {input}
        Contexte: {context}

        Réponse:"""
    )

    document_chain = create_stuff_documents_chain(llm_groq, prompt_template)
    retrieval_chain = create_retrieval_chain(retriever=retriever, combine_docs_chain=document_chain)

    try:
        response = retrieval_chain.invoke({"input": user_query})
        return response["answer"]
    except Exception as e:
        return f"Une erreur est survenue : {e}"

# Function to handle file upload and update the global variable
def upload_file(file):
    global uploaded_file_path
    if file is not None:
        uploaded_file_path = file.name
        return "Fichier téléchargé avec succès. Vous pouvez maintenant poser des questions."
    return "Aucun fichier sélectionné."


# ============ GRADIO INTERFACE =============
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🤖 RAG App with GROQ")

    with gr.Row():
        file_input = gr.File(label="📥 Téléchargez votre document (.pdf, .docx, .txt)", file_count="single")
        model_choice = gr.Dropdown(
            label="🎯 Choisissez un modèle Groq",
            choices=["llama-3.3-70b-versatile", "openai/gpt-oss-120b"],
            value=llm_default,
            interactive=True # Make the dropdown interactive
        )
        # Add an event listener to update the model_default when the dropdown value changes
        model_choice.change(fn=lambda x: globals().update(llm_default=x), inputs=model_choice)


    # Correct the fn signature to match the ChatInterface inputs
    gr.ChatInterface(
        fn=process_query, # Pass the function directly
        title="Dialogue avec vos documents",
        textbox=gr.Textbox(placeholder="Posez votre question ici...", scale=7, lines=5),
    )

    # Add an event listener to the file input to call the upload_file function
    file_input.upload(upload_file, inputs=file_input, outputs=gr.Textbox(label="Statut du fichier"))


if __name__ == "__main__":
    demo.launch(share=True)
