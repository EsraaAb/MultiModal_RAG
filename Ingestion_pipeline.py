import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title 

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI  
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage 

from dotenv import load_dotenv
load_dotenv()

import json 
from typing import List 


llm = ChatOpenAI(
    base_url="https://router.naraya.ai/v1",
    api_key=os.getenv("NARAROUTER_API_KEY"),
    model="claude-haiku-4.5",  
    temperature=0
)




### part 1: partitioning the file into atomic elements such as text, images, tables. 
def partition_document(file_path : str):
    """Extract elements from a PDF using Unstructured.io"""
    print (f"Partitioning Docment {file_path}")

    elements = partition_pdf(
        filename = file_path,
        strategy = "hi_res", 
        infer_table_structure = True, 
        extract_image_block_types = ["image"],
        extract_image_block_to_payload = True 
    )



    print(f"extracted {len(elements)} elements")

    return elements 




### part 2: chunking by title 
def creating_chunks_by_title(elements):
    """Create intelligent chunks based on document structure"""
    print(f"creating chunks by title") 

    chunks = chunk_by_title(
        elements= elements,
        max_characters=3000,
        new_after_n_chars=2400,
        combine_text_under_n_chars=500
    )


    print(f"extracted {len(chunks)} chunks")
    return chunks 




def separate_content_types(chunk):
    """
    Analyze a chunk to find what types of content it contains
    
    Returns a dictionary with:
    - 'text': the raw text
    - 'tables': list of HTML tables
    - 'images': list of Base64 images
    - 'types': list of content types found
    """

    content_data = {
        'text': chunk.text,
        'tables': [],
        'images': [],
        'types': ['text']  
    }
    


    if hasattr(chunk, 'metadata') and hasattr(chunk.metadata, 'orig_elements'):
        for element in chunk.metadata.orig_elements:
            element_type = type(element).__name__
            
            if element_type == 'Table':
                content_data['types'].append('table')
                table_html = getattr(element.metadata, 'text_as_html', element.text)
                content_data['tables'].append(table_html)
            
            elif element_type == 'Image':
                if hasattr(element, 'metadata') and hasattr(element.metadata, 'image_base64'):
                    content_data['types'].append('image')
                    content_data['images'].append(element.metadata.image_base64)
    


    content_data['types'] = list(set(content_data['types']))
    
    return content_data






def create_ai_summary(text: str, tables: List[str], images: List[str], llm) -> str:
    """
    Create a searchable description of mixed content using Claude Haiku
    """
    
    # Build prompt
    prompt_text = f"""You are creating a searchable description for document content retrieval.

CONTENT TO ANALYZE:
TEXT CONTENT:
{text}
"""
    
    if tables:
        prompt_text += "\nTABLES:\n"
        for i, table in enumerate(tables):
            prompt_text += f"Table {i+1}:\n{table}\n\n"
    
    if images:
        prompt_text += f"\nIMAGES: {len(images)} image(s) are attached to this message.\n"
    
    prompt_text += """
YOUR TASK:
Generate a comprehensive, searchable description that covers:

1. Key facts, numbers, and data points from text and tables
2. Main topics and concepts discussed
3. Questions this content could answer
4. Visual content analysis (charts, diagrams, patterns in images)
5. Alternative search terms users might use

Make it detailed and searchable - prioritize findability over brevity.

SEARCHABLE DESCRIPTION:"""
    
    content = [{"type": "text", "text": prompt_text}]
    
    for image_base64 in images:
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": image_base64
            }
        })
    
    message = HumanMessage(content=content)
    response = llm.invoke([message])
    
    return response.content






def summarise_chunks(chunks, llm):
    """
    Process all chunks with AI Summaries for mixed content
    
    Args:
        chunks: List of chunks from creating_chunks_by_title
        llm: The ChatOpenAI instance
    
    Returns:
        List of LangChain Documents with enhanced content
    """
    print("🧠 Processing chunks with AI Summaries...")
    
    langchain_documents = []
    total_chunks = len(chunks)
    
    for i, chunk in enumerate(chunks):
        current_chunk = i + 1
        print(f"   Processing chunk {current_chunk}/{total_chunks}")
        

        content_data = separate_content_types(chunk)
        
        print(f"     Types found: {content_data['types']}")
        print(f"     Tables: {len(content_data['tables'])}, Images: {len(content_data['images'])}")
        

        if content_data['tables'] or content_data['images']:
            print(f"     → Creating AI summary for mixed content...")
            try:
                enhanced_content = create_ai_summary(
                    content_data['text'],
                    content_data['tables'],
                    content_data['images'],
                    llm
                )
                print(f"     → AI summary created successfully")
            except Exception as e:
                print(f"     ❌ AI summary failed: {e}")
                enhanced_content = content_data['text']
        else:
            print(f"     → Using raw text (no tables/images)")
            enhanced_content = content_data['text']
        

        doc = Document(
            page_content=enhanced_content,
            metadata={
                "original_content": json.dumps({
                    "raw_text": content_data['text'],
                    "tables_html": content_data['tables'],
                    "images_base64": content_data['images']
                })
            }
        )
        
        langchain_documents.append(doc)
    
    print(f"Processed {len(langchain_documents)} chunks")
    return langchain_documents








def create_vector_store(documents, persist_directory="db/chroma_db"):
    """
    Create and persist ChromaDB vector store with OpenAI embeddings
    
    Args:
        documents: List of LangChain Documents
        persist_directory: Where to save the vector database
    
    Returns:
        Chroma vector store
    """
    print("Creating embeddings and storing in ChromaDB...")
    
    embedding_model = OllamaEmbeddings(model="nomic-embed-text")
    
    # Create ChromaDB vector store
    print("--- Creating vector store ---")
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )
    print("--- Finished creating vector store ---")
    
    print(f"Vector store created and saved to {persist_directory}")
    return vectorstore











def export_chunks_to_json(documents, filename="chunks_export.json"):
    """
    Export processed chunks to clean JSON format for inspection
    
    Args:
        documents: List of LangChain Documents
        filename: Output JSON filename
    
    Returns:
        List of exported data
    """
    print(f"📤 Exporting chunks to {filename}...")
    
    export_data = []
    
    for i, doc in enumerate(documents):
        chunk_data = {
            "chunk_id": i + 1,
            "enhanced_content": doc.page_content,
            "metadata": {
                "original_content": json.loads(doc.metadata.get("original_content", "{}"))
            }
        }
        export_data.append(chunk_data)
    
    # Save to file
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)
    
    print(f"Exported {len(export_data)} chunks to {filename}")
    return export_data







def run_pipeline(pdf_path: str, persist_directory="db/chroma_db"):
    """
    Run the complete multimodal RAG ingestion pipeline
    
    Args:
        pdf_path: Path to the PDF file
        persist_directory: Where to save the vector database
    
    Returns:
        Chroma vector store
    """
    print("\n" + "="*60)
    print("🚀 Starting Multimodal RAG Ingestion Pipeline")
    print("="*60)
    
    # Step 1: Partition
    print("\n Step 1: Partitioning PDF...")
    elements = partition_document(pdf_path)
    
    # Step 2: Chunk by title
    print("\n Step 2: Creating chunks by title...")
    chunks = creating_chunks_by_title(elements)
    
    # Step 3: AI summarization
    print("\n Step 3: Generating AI summaries for mixed content...")
    processed_docs = summarise_chunks(chunks, llm)
    
    # Step 4: Create vector store
    print("\n Step 4: Creating vector store...")
    vectorstore = create_vector_store(processed_docs, persist_directory)
    
    # Step 5: Export chunks (optional)
    export_chunks_to_json(processed_docs, "chunks_export.json")
    
    print("\n" + "="*60)
    print("Pipeline completed successfully!")
    print("="*60)
    
    return vectorstore