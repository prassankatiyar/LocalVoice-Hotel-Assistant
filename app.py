import speech_recognition as sr
import pyttsx3
import time
from langchain_community.llms import LlamaCpp
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.agents import tool, initialize_agent, AgentType


MODEL_PATH = "mistral-7b-instruct-v0.2.Q4_K_M.gguf"
VECTOR_DB_PATH = "chroma_db"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DEVICE = "cuda"


@tool
def check_availability(query: str) -> str:

    print(f"--- Checking availability for query: {query} ---")
    query = query.lower()
    if "deluxe" in query and "july" in query:
        return f"Sorry, the Deluxe room is not available in July."
    return f"Yes, rooms are available for the period mentioned in your query: '{query}'."

@tool
def get_price(query: str) -> str:

    print(f"--- Getting price for query: {query} ---")
    query = query.lower()
    if "suite" in query:
        return "The Suite costs $250 per night."
    if "deluxe" in query:
        return "The Deluxe room costs $150 per night."
    return "The Standard room costs $100 per night."

tools = [check_availability, get_price]

def initialize_llm():
   
    print("Loading LLM...")
    llm = LlamaCpp(
        model_path=MODEL_PATH,
        n_gpu_layers=-1,
        n_batch=512,
        n_ctx=4096,
        verbose=False,
    )
    return llm

def initialize_qa_chain(llm):

    print("Loading VectorDB and Embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME, model_kwargs={'device': DEVICE})
    vector_db = Chroma(persist_directory=VECTOR_DB_PATH, embedding_function=embeddings)

    retriever = vector_db.as_retriever(search_kwargs={'k': 3})

    template = """Use the following pieces of context to answer the question at the end. If you don't know the answer from the context, just say that you don't know, don't try to make up an answer. Keep the answer concise.
    Context: {context}
    Question: {question}
    Helpful Answer:"""
    QA_CHAIN_PROMPT = PromptTemplate.from_template(template)

    qa_chain = RetrievalQA.from_chain_type(
        llm,
        retriever=retriever,
        chain_type_kwargs={"prompt": QA_CHAIN_PROMPT},
        return_source_documents=False
    )
    return qa_chain

def initialize_agent_chain(llm, qa_chain):
    """Initializes the agent that can use tools."""
    @tool
    def knowledge_base_searcher(query: str) -> str:

        return qa_chain({"query": query})["result"]

    all_tools = tools + [knowledge_base_searcher]

    agent = initialize_agent(
        tools=all_tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        handle_parsing_errors=True
    )
    return agent

def initialize_tts_engine():
    """Initializes the text-to-speech engine."""
    engine = pyttsx3.init()
    engine.setProperty('rate', 160)
    return engine

def speak(engine, text):
  
    print(f"Assistant: {text}")
    engine.say(text)
    engine.runAndWait()

def listen(recognizer, microphone):
 
    with microphone as source:
        print("\nListening...")
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
            print("Transcribing...")
            text = recognizer.recognize_whisper(audio, model="tiny.en", language="english")
            print(f"You said: {text}")
            return text
        except sr.WaitTimeoutError:
            return ""
        except sr.UnknownValueError:
            print("Sorry, I did not understand that.")
            return ""
        except Exception as e:
            print(f"An error occurred during listening: {e}")
            return ""


def main():
    llm = initialize_llm()
    qa_chain = initialize_qa_chain(llm)
    agent = initialize_agent_chain(llm, qa_chain)

    tts_engine = initialize_tts_engine()
    recognizer = sr.Recognizer()
    microphone = sr.Microphone()

    speak(tts_engine, "Hello! I am your hotel booking assistant. How can I help you?")

    while True:
        user_input = listen(recognizer, microphone)

        if user_input.lower() in ["exit", "quit", "goodbye"]:
            speak(tts_engine, "Goodbye!")
            break

        if user_input:
            start_time = time.time()
            try:
                response = agent.invoke({"input": user_input})["output"]
            except Exception as e:
                print(f"Agent error: {e}")
                response = "Sorry, I seem to have encountered an error."

            end_time = time.time()
            latency = end_time - start_time
            print(f"Latency: {latency:.2f}s")

            speak(tts_engine, response)

if __name__ == "__main__":
    main()