#!/usr/bin/env python3
"""
RAG Memory Agent Demo

Demonstrates a research assistant agent that uses semantic memory 
for Retrieval-Augmented Generation (RAG) with GPT-4:

1. Stores research papers and documents with proper citations
2. Uses GPT-4 to answer questions based on stored knowledge
3. Demonstrates citation tracking and knowledge retrieval
4. Shows content deduplication and knowledge graph features

This example showcases how LLMs can be enhanced with persistent memory
for domain-specific knowledge tasks.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from datetime import datetime
import hashlib

# Add parent directory to Python path
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

from lab_agent.agents.base_agent import BaseAgent
from lab_agent.memory import MemoryLayer, MemoryEntry
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


class RAGMemoryAgent(BaseAgent):
    """
    Research Assistant Agent with RAG capabilities
    
    Uses semantic memory to store and retrieve knowledge,
    then uses GPT-4 to generate contextual answers.
    """
    
    def __init__(self, config):
        super().__init__("RAGMemoryAgent", config)
        self.chat_model = None
    
    async def initialize(self):
        """Initialize the RAG agent with LLM"""
        
        # Initialize ChatOpenAI model  
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key not found")
        
        self.chat_model = ChatOpenAI(
            model="gpt-4o",
            temperature=0.2,
            max_tokens=1500,
            api_key=api_key
        )
        
        self.logger.info("RAG Memory Agent initialized with GPT-4")
    
    async def process_task(self, task):
        """Process different types of RAG tasks"""
        
        task_type = task.get("type", "")
        
        if task_type == "store_document":
            return await self._store_document(task)
        elif task_type == "ask_question":
            return await self._answer_question(task)
        elif task_type == "search_knowledge":
            return await self._search_knowledge(task)
        elif task_type == "get_related":
            return await self._get_related_documents(task)
        else:
            return {
                "success": False,
                "error": f"Unknown task type: {task_type}"
            }
    
    async def cleanup(self):
        """Cleanup resources"""
        self.logger.info("RAG Memory Agent cleanup complete")
    
    async def _store_document(self, task):
        """Store a document in semantic memory"""
        
        try:
            document = task.get("document", {})
            
            if not document:
                return {"success": False, "error": "No document provided"}
            
            # Extract document metadata
            title = document.get("title", "Untitled")
            authors = document.get("authors", [])
            content = document.get("content", "")
            doc_type = document.get("type", "paper")
            
            # Generate content hash for deduplication
            content_hash = hashlib.sha256(content.encode()).hexdigest()
            
            # Check for existing content
            existing = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
                "content_hash": content_hash
            })
            
            if existing:
                return {
                    "success": True,
                    "message": f"Document already exists: {existing[0].entry_id}",
                    "entry_id": existing[0].entry_id,
                    "duplicate": True
                }
            
            # Create citations
            citations = [{
                "id": document.get("id", f"doc_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
                "title": title,
                "authors": authors,
                "year": document.get("year", datetime.now().year),
                "type": doc_type,
                "url": document.get("url", "")
            }]
            
            # Store document
            entry_id = await self.store_memory(
                layer=MemoryLayer.SEMANTIC,
                namespace=f"knowledge/{doc_type}s",
                content_type="document",
                data={
                    "title": title,
                    "authors": authors,
                    "content": content,
                    "abstract": document.get("abstract", ""),
                    "keywords": document.get("keywords", []),
                    "full_text": content
                },
                metadata={
                    "citations": citations,
                    "content_hash": content_hash,
                    "document_type": doc_type,
                    "word_count": len(content.split()),
                    "storage_date": datetime.now().isoformat()
                },
                tags=["document", doc_type] + document.get("keywords", [])
            )
            
            if entry_id:
                return {
                    "success": True,
                    "message": f"Document stored successfully",
                    "entry_id": entry_id,
                    "title": title,
                    "word_count": len(content.split())
                }
            else:
                return {
                    "success": False,
                    "error": "Failed to store document"
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": f"Document storage failed: {e}"
            }
    
    async def _answer_question(self, task):
        """Answer a question using RAG with semantic memory"""
        
        try:
            question = task.get("question", "")
            if not question:
                return {"success": False, "error": "No question provided"}
            
            # Step 1: Retrieve relevant documents
            relevant_docs = await self._retrieve_relevant_knowledge(question)
            
            if not relevant_docs:
                # Use GPT-4 without context
                return await self._answer_without_context(question)
            
            # Step 2: Build context from retrieved documents
            context = self._build_context(relevant_docs)
            
            # Step 3: Generate answer using GPT-4 with context
            answer = await self._generate_rag_answer(question, context, relevant_docs)
            
            # Step 4: Store the Q&A interaction
            await self._store_qa_interaction(question, answer, relevant_docs)
            
            return {
                "success": True,
                "question": question,
                "answer": answer["response"],
                "sources": answer["sources"],
                "confidence": answer["confidence"],
                "retrieved_docs": len(relevant_docs)
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Question answering failed: {e}"
            }
    
    async def _retrieve_relevant_knowledge(self, question):
        """Retrieve relevant documents from semantic memory"""
        
        # Simple keyword-based retrieval (could be enhanced with embeddings)
        keywords = self._extract_keywords(question.lower())
        
        all_relevant = []
        
        # Search by text content
        text_results = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "namespace_prefix": "knowledge/",
            "content_type": "document",
            "text_search": question,
            "limit": 5
        })
        all_relevant.extend(text_results)
        
        # Search by tags/keywords
        if keywords:
            tag_results = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
                "namespace_prefix": "knowledge/",
                "content_type": "document", 
                "tags": keywords,
                "limit": 5
            })
            all_relevant.extend(tag_results)
        
        # Remove duplicates and limit results
        seen_ids = set()
        unique_docs = []
        for doc in all_relevant:
            if doc.entry_id not in seen_ids:
                unique_docs.append(doc)
                seen_ids.add(doc.entry_id)
        
        return unique_docs[:5]  # Top 5 most relevant
    
    def _extract_keywords(self, text):
        """Extract keywords from question text"""
        # Simple keyword extraction
        common_words = {"what", "how", "why", "when", "where", "is", "are", "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by"}
        words = [word.strip('.,!?') for word in text.split() if len(word) > 3 and word not in common_words]
        return words[:5]  # Top 5 keywords
    
    def _build_context(self, documents):
        """Build context string from retrieved documents"""
        
        context_parts = []
        
        for i, doc in enumerate(documents, 1):
            title = doc.data.get("title", f"Document {i}")
            content = doc.data.get("content", "")[:1000]  # First 1000 chars
            authors = ", ".join(doc.data.get("authors", []))
            
            context_part = f"""
Document {i}: {title}
Authors: {authors}
Content: {content}...
"""
            context_parts.append(context_part)
        
        return "\\n".join(context_parts)
    
    async def _generate_rag_answer(self, question, context, source_docs):
        """Generate answer using GPT-4 with retrieved context"""
        
        system_prompt = """You are a knowledgeable research assistant. Answer the question based on the provided context from research documents. 

Guidelines:
- Use only information from the provided context
- Cite specific documents when referencing information
- If the context doesn't contain enough information, say so
- Provide a confidence score (0-100) for your answer
- Be precise and factual
"""
        
        user_prompt = f"""Context from retrieved documents:
{context}

Question: {question}

Please provide:
1. A comprehensive answer based on the context
2. Citations to relevant documents  
3. A confidence score (0-100) for your answer
"""
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        response = await self.chat_model.ainvoke(messages)
        
        # Parse response for answer and confidence
        answer_text = response.content
        
        # Extract confidence score (simple regex)
        import re
        confidence_match = re.search(r'confidence.*?(\d+)', answer_text.lower())
        confidence = int(confidence_match.group(1)) if confidence_match else 75
        
        # Generate source information
        sources = []
        for doc in source_docs:
            citations = doc.metadata.get("citations", [{}])
            if citations:
                citation = citations[0]
                sources.append({
                    "title": citation.get("title", doc.data.get("title", "Untitled")),
                    "authors": citation.get("authors", []),
                    "entry_id": doc.entry_id
                })
        
        return {
            "response": answer_text,
            "confidence": confidence,
            "sources": sources
        }
    
    async def _answer_without_context(self, question):
        """Answer question using GPT-4 without retrieved context"""
        
        system_prompt = """You are a helpful research assistant. The user is asking a question, but no relevant documents were found in the knowledge base. Provide a general answer based on your training, but clearly indicate that this is not based on stored documents."""
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=question)
        ]
        
        response = await self.chat_model.ainvoke(messages)
        
        return {
            "success": True,
            "question": question,
            "answer": response.content,
            "sources": [],
            "confidence": 50,
            "retrieved_docs": 0,
            "note": "Answer provided without document context"
        }
    
    async def _store_qa_interaction(self, question, answer, source_docs):
        """Store Q&A interaction in episodic memory"""
        
        interaction_data = {
            "question": question,
            "answer": answer["response"],
            "confidence": answer["confidence"],
            "source_count": len(source_docs),
            "source_ids": [doc.entry_id for doc in source_docs],
            "timestamp": datetime.now().isoformat()
        }
        
        await self.store_memory(
            layer=MemoryLayer.EPISODIC,
            namespace=f"agents/{self.name}/qa_interactions",
            content_type="qa_interaction",
            data=interaction_data,
            tags=["qa", "interaction", "rag"]
        )
    
    async def _search_knowledge(self, task):
        """Search stored knowledge by query"""
        
        query = task.get("query", "")
        doc_type = task.get("doc_type", "")
        
        search_params = {
            "namespace_prefix": "knowledge/",
            "content_type": "document",
            "limit": task.get("limit", 10)
        }
        
        if query:
            search_params["text_search"] = query
        
        if doc_type:
            search_params["namespace"] = f"knowledge/{doc_type}s"
        
        results = await self.retrieve_memory(MemoryLayer.SEMANTIC, search_params)
        
        # Format results
        formatted_results = []
        for doc in results:
            formatted_results.append({
                "entry_id": doc.entry_id,
                "title": doc.data.get("title", "Untitled"),
                "authors": doc.data.get("authors", []),
                "type": doc.metadata.get("document_type", "unknown"),
                "word_count": doc.metadata.get("word_count", 0),
                "created": doc.created_at.isoformat(),
                "abstract": doc.data.get("abstract", "")[:200] + "..." if doc.data.get("abstract", "") else ""
            })
        
        return {
            "success": True,
            "query": query,
            "results": formatted_results,
            "total_found": len(results)
        }
    
    async def _get_related_documents(self, task):
        """Get documents related to a specific document"""
        
        entry_id = task.get("entry_id", "")
        
        if not entry_id:
            return {"success": False, "error": "No entry_id provided"}
        
        # This would use the semantic memory's get_related_entries method
        # For now, we'll do a simple implementation
        
        # Get the source document
        source_docs = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "entry_id": entry_id
        })
        
        if not source_docs:
            return {"success": False, "error": "Source document not found"}
        
        source_doc = source_docs[0]
        
        # Find related documents by shared keywords/tags
        related_docs = await self.retrieve_memory(MemoryLayer.SEMANTIC, {
            "namespace_prefix": "knowledge/",
            "content_type": "document",
            "tags": source_doc.tags[:3],  # Use first 3 tags
            "limit": 5
        })
        
        # Remove the source document from results
        related_docs = [doc for doc in related_docs if doc.entry_id != entry_id]
        
        formatted_results = []
        for doc in related_docs:
            formatted_results.append({
                "entry_id": doc.entry_id,
                "title": doc.data.get("title", "Untitled"),
                "authors": doc.data.get("authors", []),
                "similarity_reason": f"Shared tags: {', '.join(set(source_doc.tags) & set(doc.tags))}"
            })
        
        return {
            "success": True,
            "source_document": source_doc.data.get("title", "Untitled"),
            "related_documents": formatted_results,
            "total_found": len(formatted_results)
        }


async def demo_rag_memory_agent():
    """Demonstrate RAG memory agent capabilities"""
    
    print("=== RAG Memory Agent Demo ===\\n")
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not found in environment")
        print("Please set your OpenAI API key for this demo\\n")
        return
    
    # Load test configuration
    config_file = Path(__file__).parent / "config" / "memory_test_config.json"
    
    if not config_file.exists():
        print("❌ Test configuration not found")
        return
    
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    # Initialize RAG agent
    print("🤖 Initializing RAG Memory Agent...")
    agent = RAGMemoryAgent(config)
    
    try:
        await agent.start()
        
        print("✅ RAG Agent initialized with memory system\\n")
        
        # Sample documents to store
        sample_documents = [
            {
                "title": "Quantum Dots in Semiconductor Research",
                "authors": ["Dr. Alice Smith", "Prof. Bob Johnson"],
                "content": "Quantum dots are nanoscale semiconductor particles that exhibit quantum mechanical properties. These structures are of great interest in quantum computing and optoelectronics. The confinement of electrons and holes in all three spatial dimensions leads to discrete energy levels, making quantum dots behave like artificial atoms. Recent advances in fabrication techniques have enabled precise control over quantum dot size, composition, and arrangement, opening new possibilities for device applications.",
                "abstract": "This paper reviews recent advances in quantum dot research and their applications in semiconductor devices.",
                "keywords": ["quantum dots", "semiconductors", "nanotechnology", "quantum computing"],
                "type": "paper",
                "year": 2024,
                "id": "qd_2024_001"
            },
            {
                "title": "Topological Insulators: Theory and Applications", 
                "authors": ["Prof. Carol Lee", "Dr. David Chen"],
                "content": "Topological insulators represent a new state of quantum matter with insulating bulk and conducting surface states protected by time-reversal symmetry. The surface states are immune to disorder and exhibit exotic transport properties. These materials have potential applications in spintronics and quantum computing due to their unique electronic properties. Recent experimental work has demonstrated the existence of Majorana fermions in topological superconductor hybrids, which could be used for topological quantum computing.",
                "abstract": "A comprehensive review of topological insulators, their theoretical foundations, and potential applications.",
                "keywords": ["topological insulators", "quantum matter", "spintronics", "majorana fermions"],
                "type": "paper", 
                "year": 2023,
                "id": "ti_2023_002"
            },
            {
                "title": "Gate-Defined Quantum Dots in Silicon",
                "authors": ["Dr. Emily Wilson", "Prof. Frank Zhang"],
                "content": "Silicon quantum dots defined by electrostatic gates offer a promising platform for quantum computing due to silicon's compatibility with existing semiconductor technology and long coherence times. This study presents recent progress in fabricating and controlling gate-defined quantum dots in silicon/silicon-germanium heterostructures. We demonstrate precise control over quantum dot occupancy and inter-dot coupling, essential requirements for quantum bit implementation.",
                "abstract": "Experimental progress in silicon-based quantum dot fabrication for quantum computing applications.",
                "keywords": ["silicon", "quantum dots", "gate definition", "quantum computing"],
                "type": "paper",
                "year": 2024,
                "id": "si_qd_2024_003"
            }
        ]
        
        # Phase 1: Store documents
        print("📚 Phase 1: Storing Research Documents")
        print("-" * 40)
        
        stored_docs = []
        for i, doc in enumerate(sample_documents, 1):
            print(f"Storing document {i}: {doc['title'][:50]}...")
            
            result = await agent.safe_process_task({
                "type": "store_document",
                "document": doc
            })
            
            if result.get("success"):
                print(f"✅ Stored successfully (ID: {result['entry_id']})")
                if result.get("duplicate"):
                    print("   📋 Document was a duplicate")
                else:
                    print(f"   📄 Word count: {result['word_count']}")
                stored_docs.append(result['entry_id'])
            else:
                print(f"❌ Storage failed: {result.get('error')}")
            
            print()
        
        # Phase 2: Ask questions using RAG
        print("\\n🤔 Phase 2: Question Answering with RAG")
        print("-" * 40)
        
        test_questions = [
            "What are quantum dots and why are they important?",
            "How do topological insulators relate to quantum computing?", 
            "What advantages do silicon quantum dots have?",
            "What are Majorana fermions and where do they appear?",
            "How are gate-defined quantum dots different from other types?"
        ]
        
        for i, question in enumerate(test_questions, 1):
            print(f"Question {i}: {question}")
            
            result = await agent.safe_process_task({
                "type": "ask_question",
                "question": question
            })
            
            if result.get("success"):
                print(f"✅ Answer (confidence: {result['confidence']}%):")
                print(f"   {result['answer'][:200]}...")
                print(f"📖 Sources used: {result['retrieved_docs']} documents")
                
                if result.get("sources"):
                    print("   📚 Source documents:")
                    for source in result['sources'][:2]:  # Show first 2 sources
                        authors = ", ".join(source['authors'][:2])  # First 2 authors
                        print(f"     - {source['title']} ({authors})")
            else:
                print(f"❌ Question failed: {result.get('error')}")
            
            print()
        
        # Phase 3: Search stored knowledge
        print("\\n🔍 Phase 3: Knowledge Search")
        print("-" * 40)
        
        search_result = await agent.safe_process_task({
            "type": "search_knowledge",
            "query": "quantum computing",
            "limit": 5
        })
        
        if search_result.get("success"):
            print(f"Found {search_result['total_found']} documents for 'quantum computing':")
            for doc in search_result['results']:
                print(f"  • {doc['title']} ({', '.join(doc['authors'][:2])})")
                if doc['abstract']:
                    print(f"    {doc['abstract']}")
                print()
        
        # Phase 4: Get related documents
        if stored_docs:
            print("\\n🔗 Phase 4: Related Document Discovery")
            print("-" * 40)
            
            related_result = await agent.safe_process_task({
                "type": "get_related", 
                "entry_id": stored_docs[0]  # Use first stored document
            })
            
            if related_result.get("success"):
                print(f"Documents related to '{related_result['source_document']}':")
                for doc in related_result['related_documents']:
                    print(f"  • {doc['title']}")
                    print(f"    Reason: {doc['similarity_reason']}")
                print()
        
        # Show memory statistics
        status = agent.get_status()
        if "memory_stats" in status:
            print("\\n📊 Memory System Statistics:")
            print("-" * 40)
            memory_stats = status["memory_stats"]
            print(f"Memory layers initialized: {memory_stats['layers']}")
            print(f"System initialized: {memory_stats['initialized']}")
        
        print("\\n" + "=" * 60)
        print("🎉 RAG Memory Agent Demo Complete!")
        print("💡 The agent stored documents, answered questions using retrieved context,")
        print("   and demonstrated knowledge search and relationship discovery.")
        print("🔧 Check the semantic memory storage to see stored documents and citations")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        await agent.stop()


if __name__ == "__main__":
    # Run the demo
    asyncio.run(demo_rag_memory_agent())