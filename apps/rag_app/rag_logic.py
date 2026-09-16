# rag_app/rag_logic.py
from langchain_community.document_loaders import JSONLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_core.documents import Document
from bs4 import BeautifulSoup
from trafilatura import extract
import aiohttp
import asyncio
import json
import os
import time
from tenacity import retry, stop_after_attempt, wait_random_exponential
from django.conf import settings # Import settings


@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
async def deepseek_api_call(prompt, stop=None):
    if hasattr(prompt, "to_string"):
        prompt = prompt.to_string()
    url = "https://api.deepseek.com/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {settings.DEEPSEEK_API_KEY}"
    }
    data = {
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": prompt}]
    }
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, headers=headers, json=data, timeout=aiohttp.ClientTimeout(total=60)) as response:
                response.raise_for_status()
                result = await response.json()
                return result["choices"][0]["message"]["content"]
    except aiohttp.ClientError as e:
        print(f"Request error: {e}")
        raise
    except (KeyError, json.JSONDecodeError) as e:
        print(f"API response error: {e}")
        raise


def sync_deepseek_api_call(prompt, stop=None):
    """Synchronous version of DeepSeek API call for use with LangChain."""
    import requests
    import json
    from django.conf import settings
    
    if hasattr(prompt, "to_string"):
        prompt = prompt.to_string()
    
    url = "https://api.deepseek.com/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {settings.DEEPSEEK_API_KEY}"
    }
    data = {
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": prompt}]
    }
    try:
        response = requests.post(url, headers=headers, json=data, timeout=60)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"]
    except requests.RequestException as e:
        print(f"Request error: {e}")
        raise
    except (KeyError, json.JSONDecodeError) as e:
        print(f"API response error: {e}")
        raise


async def fetch_tavily_results(query, max_results=5):
    """Fetch search results using Tavily Search API."""
    import logging
    logger = logging.getLogger(__name__)

    api_key = getattr(settings, 'TAVILY_API_KEY', None) or os.environ.get('TAVILY_API_KEY')
    if not api_key:
        logger.warning("TAVILY_API_KEY is not configured; cannot use Tavily search.")
        return []

    # 1. Try official tavily-python SDK if installed
    try:
        from tavily import AsyncTavilyClient
        client = AsyncTavilyClient(api_key=api_key)
        response = await client.search(
            query=query,
            max_results=max_results,
            search_depth="basic"
        )
        results = response.get('results', [])
        documents = []
        for r in results:
            content = r.get('content') or r.get('raw_content') or ''
            if content.strip():
                documents.append(Document(
                    page_content=content.strip(),
                    metadata={
                        'source': r.get('url', ''),
                        'title': r.get('title', '')
                    }
                ))
        if documents:
            logger.info(f"Tavily SDK returned {len(documents)} documents for query: '{query}'")
            return documents
    except ImportError:
        logger.debug("tavily-python SDK not installed; falling back to direct Tavily REST API.")
    except Exception as e:
        logger.warning(f"Tavily SDK search error: {e}; falling back to direct REST API.")

    # 2. Direct async HTTP request to Tavily REST API
    try:
        url = "https://api.tavily.com/search"
        payload = {
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
            "include_answer": False
        }
        headers = {
            "Content-Type": "application/json"
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=25)) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    documents = []
                    for r in data.get('results', []):
                        content = r.get('content') or r.get('raw_content') or ''
                        if content.strip():
                            documents.append(Document(
                                page_content=content.strip(),
                                metadata={
                                    'source': r.get('url', ''),
                                    'title': r.get('title', '')
                                }
                            ))
                    logger.info(f"Tavily REST API returned {len(documents)} documents for query: '{query}'")
                    return documents
                else:
                    err_text = await resp.text()
                    logger.error(f"Tavily REST API returned status {resp.status}: {err_text[:200]}")
                    return []
    except Exception as e:
        logger.error(f"Tavily search request exception: {e}")
        return []


async def fetch_searxng_results(query, max_results=10):
    """Fetch search results from self-hosted SearxNG instance."""
    import aiohttp
    import logging
    logger = logging.getLogger(__name__)
    
    try:
        # SearxNG API endpoint
        searxng_url = "http://searxng:8080/search"
        params = {
            'q': query,
            'format': 'json',
            'categories': 'general',
            'safesearch': '0',
            'pageno': '1'
        }
        
        # Add User-Agent header to avoid 403 errors
        headers = {
            'User-Agent': 'Mozilla/5.0 (compatible; RAG-System/1.0)'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.get(searxng_url, params=params, headers=headers, timeout=aiohttp.ClientTimeout(total=60)) as response:
                if response.status == 200:
                    data = await response.json()
                    results = []
                    
                    for result in data.get('results', [])[:max_results]:
                        results.append({
                            'link': result.get('url', ''),
                            'title': result.get('title', ''),
                            'snippet': result.get('content', '')
                        })
                    
                    logger.info(f"SearxNG returned {len(results)} results")
                    return results
                else:
                    response_text = await response.text()
                    logger.error(f"SearxNG returned status {response.status}: {response_text[:200]}")
                    return []
                    
    except Exception as e:
        logger.error(f"SearxNG search error: {str(e)}")
        return []


async def fetch_single_url(session, result):
    link = result["link"]
    try:
        async with session.get(link, timeout=aiohttp.ClientTimeout(total=20)) as response:
            response.raise_for_status()
            html_content = await response.text()
            
            extracted_text = extract(html_content, favor_recall=True)
            if extracted_text:
                return Document(page_content=extracted_text.strip(), metadata={"source": link, "title": result.get("title", "")})
            else:
                soup = BeautifulSoup(html_content, 'html.parser')
                body = soup.find('body')
                text_content = body.text.strip() if body else ''
                if text_content:
                    return Document(page_content=text_content, metadata={"source": link, "title": result.get("title", "")})
                else:
                    return None
    except Exception as e:
        return None


async def fetch_and_extract(query, max_results=5, delay=1):
    import logging
    logger = logging.getLogger(__name__)
    
    # Check cache first to avoid duplicate API calls
    cache_key = f"{query.lower().strip()}_{max_results}"
    if cache_key in _search_cache:
        logger.info(f"Using cached search results for '{query}'")
        return _search_cache[cache_key]
    
    documents = []

    # 1. Primary search engine: Tavily
    logger.info(f"Searching web using Tavily for '{query}' with max_results={max_results}")
    documents = await fetch_tavily_results(query, max_results=max_results)

    # 2. Fallback to SearxNG if Tavily returned no documents
    if not documents:
        logger.warning(f"Tavily returned no documents for '{query}'. Attempting SearxNG fallback...")
        try:
            searx_results = await fetch_searxng_results(query, max_results)
            if searx_results:
                async with aiohttp.ClientSession() as session:
                    for result in searx_results:
                        doc = await fetch_single_url(session, result)
                        if doc:
                            documents.append(doc)
        except Exception as e:
            logger.warning(f"SearxNG fallback error: {e}")

    # 3. Fallback to DuckDuckGo if still no documents
    if not documents:
        logger.warning(f"Attempting DuckDuckGo fallback for '{query}'...")
        try:
            search = DuckDuckGoSearchResults(
                output_format="list", 
                max_results=max_results,
                safesearch="moderate"
            )
            ddg_results = search.invoke(query)
            if ddg_results:
                async with aiohttp.ClientSession() as session:
                    for result in ddg_results:
                        doc = await fetch_single_url(session, result)
                        if doc:
                            documents.append(doc)
        except Exception as e:
            logger.warning(f"DuckDuckGo fallback error: {e}")
    
    if documents:
        _search_cache[cache_key] = documents
        logger.info(f"Cached search results for '{query}' ({len(documents)} documents)")
    else:
        logger.warning(f"No web search results found for '{query}' from any provider")
    
    return documents


# Global cache for FAISS index to avoid reloading
_faiss_cache = {}

# Simple cache for search results to avoid duplicate API calls
_search_cache = {}

async def perform_search(query, data_file_path, index_path="faiss_index", chain_type="stuff"):
    import logging
    import os
    logger = logging.getLogger(__name__)
    
    try:
        logger.info(f"Starting RAG search for query: {query}")
        
        # Use the synchronous version directly
        llm = RunnableLambda(sync_deepseek_api_call)
        logger.info("LLM wrapper created successfully")

        # Load or create FAISS index with caching - SAFE VERSION
        if index_path in _faiss_cache:
            db = _faiss_cache[index_path]
            print("Using cached FAISS index.")
        elif os.path.exists(index_path):
            embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
            try:
                db = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True) #Safe to set True
                _faiss_cache[index_path] = db  # Cache the loaded index
                print("Loaded existing FAISS index (with safe deserialization).")
                
                # Update metadata for existing documents to show just filename
                filename = os.path.basename(data_file_path)
                # Note: FAISS doesn't allow direct metadata updates, but new documents will have correct metadata
            except ValueError as e:
                if "allow_dangerous_deserialization" in str(e):
                    print("ERROR:  Could not load the index.  It may be from an untrusted source.")
                    print("       Delete the 'faiss_index' directory and re-run the script to rebuild it.")
                    return None  # Or raise an exception, or handle it appropriately
                else:
                    raise
        else:
            if not os.path.exists(data_file_path):
                print(f"Data file not found at {data_file_path}")
                return None
            loader = JSONLoader(file_path=data_file_path, jq_schema='.content', text_content=False, json_lines=True)
            documents = loader.load()
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            texts = text_splitter.split_documents(documents)
            
            # Update metadata to show just the filename
            filename = os.path.basename(data_file_path)
            for text in texts:
                text.metadata['source'] = filename
            embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
            db = FAISS.from_documents(texts, embeddings)
            db.save_local(index_path)
            _faiss_cache[index_path] = db  # Cache the created index
            print("Created and saved new FAISS index.")

        # Fetch web documents asynchronously via Tavily
        web_documents = await fetch_and_extract(query)
        if web_documents:
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            web_texts = text_splitter.split_documents(web_documents)
            db.add_documents(web_texts)
            logger.info(f"Added {len(web_texts)} web documents to the vector store")
        else:
            logger.warning("No web documents fetched; proceeding with existing knowledge base")

        template = """You are a helpful AI assistant.  Use the following pieces of context to answer the question at the end.
        If you don't know the answer, just say that you don't know, don't try to make up an answer.  Keep your answer concise.

        {context}

        Question: {question}

        Helpful Answer:"""
        prompt = PromptTemplate(template=template, input_variables=["context", "question"])

        qa = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type=chain_type,
            retriever=db.as_retriever(search_kwargs={"k": 5}),
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt}
        )

        result = qa(query)
        logger.info("RAG search completed successfully")
        
        # Debug: Log the source documents
        logger.info(f"Number of source documents from QA: {len(result['source_documents'])}")
        for i, doc in enumerate(result['source_documents']):
            logger.info(f"Source doc {i}: content length={len(doc.page_content)}, metadata={doc.metadata}")
            # Log first 100 characters of content for debugging
            content_preview = doc.page_content[:100] + "..." if len(doc.page_content) > 100 else doc.page_content
            logger.info(f"Source doc {i} content preview: {content_preview}")
        
        source_docs = []
        for doc in result['source_documents']:
            meta = dict(doc.metadata) if doc.metadata else {}
            raw_source = str(meta.get('source', '')).strip()

            if raw_source.startswith('http://') or raw_source.startswith('https://'):
                meta['is_local'] = False
                meta['source'] = raw_source
            else:
                meta['is_local'] = True
                # Format local file paths as relative, e.g. "rag_app/anime_corner_data.jsonl"
                if "rag_app/" in raw_source:
                    rel_path = "rag_app/" + raw_source.split("rag_app/")[-1]
                elif "apps/" in raw_source:
                    rel_path = raw_source.split("apps/")[-1]
                elif raw_source:
                    rel_path = f"rag_app/{os.path.basename(raw_source)}"
                else:
                    rel_path = "rag_app/anime_corner_data.jsonl"
                meta['source'] = rel_path

            source_docs.append({'content': doc.page_content, 'metadata': meta})
        logger.info(f"Processed source docs: {len(source_docs)}")
        
        return {
            'answer': result['result'],
            'source_documents': source_docs
        }
    except Exception as e:
        logger.error(f"Error in perform_search: {str(e)}", exc_info=True)
        return None