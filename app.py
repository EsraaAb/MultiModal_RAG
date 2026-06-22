import gradio as gr
from Ingestion_pipeline import run_pipeline
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI  
from langchain_core.messages import HumanMessage
import json
from langchain_ollama import OllamaEmbeddings
from dotenv import load_dotenv
import os  # ← ADD THIS

load_dotenv()

embedding_model = OllamaEmbeddings(model="nomic-embed-text")

llm = ChatOpenAI(
    base_url="https://router.naraya.ai/v1",
    api_key=os.getenv("NARAROUTER_API_KEY"),
    model="claude-haiku-4.5", 
    temperature=0
)

def get_vector_store(persist_directory="db/chroma_db"):
    """Load the vector store from disk"""
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": "cosine"}
    )



def query_document(question, persist_directory="db/chroma_db", top_k=3):
    """
    Query the vector store and generate an answer
    
    Args:
        question: User's question
        persist_directory: Where the vector store is saved
        top_k: Number of chunks to retrieve
    
    Returns:
        Answer with sources
    """
    

    vectorstore = get_vector_store(persist_directory)
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    
    chunks = retriever.invoke(question)
    
    if not chunks:
        return "No relevant information found in the document.", []
    
    context_parts = []
    sources = []
    
    for i, doc in enumerate(chunks, 1):
        # Extract original content from metadata
        original_data = json.loads(doc.metadata.get("original_content", "{}"))
        raw_text = original_data.get("raw_text", doc.page_content)
        tables_html = original_data.get("tables_html", [])
        images_base64 = original_data.get("images_base64", [])
        
        # Add to context
        context_parts.append(f"--- Document {i} ---")
        context_parts.append(f"TEXT: {raw_text[:500]}...")
        
        if tables_html:
            context_parts.append(f"TABLES: {len(tables_html)} table(s)")
        
        if images_base64:
            context_parts.append(f"IMAGES: {len(images_base64)} image(s)")
        
        sources.append({
            "chunk_id": i,
            "text_preview": raw_text[:200] + "...",
            "has_tables": len(tables_html) > 0,
            "has_images": len(images_base64) > 0
        })
    
    context = "\n\n".join(context_parts)
    
    # Build prompt
    prompt = f"""You are a helpful assistant. Answer the question based ONLY on the provided context.

CONTEXT:
{context}

QUESTION: {question}

INSTRUCTIONS:
1. Answer based ONLY on the context above
2. If the answer is not in the context, say "I cannot answer based on the provided documents"
3. Be concise and accurate

ANSWER:"""
    
    response = llm.invoke(prompt)
    
    return response.content, sources






def ingest_pdf(file):
    """Handle PDF upload and ingestion"""
    if file is None:
        return "Please upload a PDF file.", "No document loaded"
    
    try:
        file_path = file.name
        print(f"📄 Processing: {file_path}")
        
        vectorstore = run_pipeline(file_path)
        
        return (
            f"✅ Ingestion complete! Document processed and stored in ChromaDB.",
            f"📄 Document loaded: {file.name}"
        )
    except Exception as e:
        return f"❌ Error: {str(e)}", "Failed to load"




def ask_question(question, history):
    """Handle user question and return answer"""
    if not question or not question.strip():
        return "", history
    
    try:
        # Get answer
        answer, sources = query_document(question)
        
        # Format response with sources
        response = f"**Answer:** {answer}\n\n"
        response += "**Sources:**\n"
        for source in sources:
            response += f"- {source['text_preview']}\n"
            if source['has_tables']:
                response += f"  (Contains table)\n"
            if source['has_images']:
                response += f"  (Contains image)\n"
        
        # Gradio 5.x format: list of dicts with 'role' and 'content'
        if history is None:
            history = []
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": response})
        
        return "", history
        
    except Exception as e:
        error_msg = f"❌ Error: {str(e)}"
        if history is None:
            history = []
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": error_msg})
        return "", history





def clear_conversation():
    """Clear the chat history"""
    return [] 







# gradio interface 
with gr.Blocks(title="Multimodal RAG System") as demo:    
    gr.Markdown("""
    # 🧠 Multimodal RAG System
    
    Upload a PDF document, then ask questions about its content.
    The system understands **text, tables, and images**.
    
    **Powered by:** Unstructured.io + claude-haiku-4.5 + ChromaDB
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📄 Document Upload")
            
            file_input = gr.File(
                label="Upload PDF",
                file_types=[".pdf"],
                file_count="single"
            )
            
            ingest_btn = gr.Button("📤 Ingest Document", variant="primary")
            
            ingest_status = gr.Textbox(
                label="Ingestion Status",
                value="No document loaded",
                interactive=False,
                lines=3
            )
            
            doc_status = gr.Textbox(
                label="Document Status",
                value="No document loaded",
                interactive=False
            )
            
            gr.Markdown("""
            ### 💡 Tips
            - Upload a PDF with text, tables, and images
            - Wait for ingestion to complete (may take 1-2 minutes)
            - Then ask questions in the chat
            """)
        
        with gr.Column(scale=2):
            gr.Markdown("### 💬 Ask Questions")
            
            chatbot = gr.Chatbot(
                label="Conversation",
                height=400,
                show_label=False
            )
            
            with gr.Row():
                question_input = gr.Textbox(
                    label="Your Question",
                    placeholder="Ask about the document...",
                    scale=4,
                    lines=2
                )
                send_btn = gr.Button("Send", variant="primary", scale=1)
            
            with gr.Row():
                clear_btn = gr.Button("🗑️ Clear Conversation", variant="secondary")
                
                gr.Markdown("""
                **Example questions:**
                - What is the main topic?
                - What are the key findings?
                - What does Table 1 show?
                """)
    

    

    ingest_btn.click(
        fn=ingest_pdf,
        inputs=[file_input],
        outputs=[ingest_status, doc_status]
    )
    


    send_btn.click(
        fn=ask_question,
        inputs=[question_input, chatbot],
        outputs=[question_input, chatbot]
    )
    

    question_input.submit(
        fn=ask_question,
        inputs=[question_input, chatbot],
        outputs=[question_input, chatbot]
    )
    

    clear_btn.click(
        fn=clear_conversation,
        inputs=[],
        outputs=[chatbot]
    )



if __name__ == "__main__":
    demo.launch(share=True, debug=True, theme=gr.themes.Soft())
