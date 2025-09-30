#!/usr/bin/env python3
"""
Conversational Memory Demo

Demonstrates a conversational agent that maintains context across sessions using episodic memory:

1. Stores conversation history with TTL management
2. Maintains context across multiple interactions
3. Uses GPT-4 for context-aware responses
4. Demonstrates session management and memory retrieval
5. Shows how memory enhances conversational AI

This example illustrates how episodic memory enables stateful conversations
with persistent context and personalized interactions.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from datetime import datetime, timedelta
import uuid

# Add parent directory to Python path
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

from lab_agent.agents.base_agent import BaseAgent
from lab_agent.memory import MemoryLayer, MemoryEntry
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


class ConversationalAgent(BaseAgent):
    """
    Conversational Agent with Episodic Memory
    
    Maintains conversation history and context across sessions,
    providing personalized and contextually aware responses.
    """
    
    def __init__(self, config):
        super().__init__("ConversationalAgent", config)
        self.chat_model = None
        self.current_user = None
        self.conversation_session = None
    
    async def initialize(self):
        """Initialize the conversational agent"""
        
        # Initialize ChatOpenAI model
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key not found")
        
        self.chat_model = ChatOpenAI(
            model="gpt-4o",
            temperature=0.7,  # Higher temperature for more conversational responses
            max_tokens=800,
            api_key=api_key
        )
        
        self.logger.info("Conversational Agent initialized")
    
    async def process_task(self, task):
        """Process different types of conversational tasks"""
        
        task_type = task.get("type", "")
        
        if task_type == "start_conversation":
            return await self._start_conversation(task)
        elif task_type == "send_message":
            return await self._send_message(task)
        elif task_type == "get_conversation_history":
            return await self._get_conversation_history(task)
        elif task_type == "end_conversation":
            return await self._end_conversation(task)
        elif task_type == "get_user_profile":
            return await self._get_user_profile(task)
        else:
            return {
                "success": False,
                "error": f"Unknown task type: {task_type}"
            }
    
    async def cleanup(self):
        """Cleanup resources"""
        self.logger.info("Conversational Agent cleanup complete")
    
    async def _start_conversation(self, task):
        """Start a new conversation session"""
        
        try:
            user_id = task.get("user_id", "anonymous_user")
            self.current_user = user_id
            self.conversation_session = str(uuid.uuid4())
            
            # Retrieve user's conversation history for context
            user_context = await self._get_user_context(user_id)
            
            # Store conversation start event
            await self.store_memory(
                layer=MemoryLayer.EPISODIC,
                namespace=f"conversations/{user_id}/sessions/{self.conversation_session}",
                content_type="conversation_start",
                data={
                    "user_id": user_id,
                    "session_id": self.conversation_session,
                    "start_time": datetime.now().isoformat(),
                    "previous_conversations": len(user_context.get("recent_sessions", []))
                },
                tags=["conversation", "start", user_id],
                metadata={"user_id": user_id, "session_id": self.conversation_session}
            )
            
            # Generate welcome message based on user history
            welcome_message = await self._generate_welcome_message(user_id, user_context)
            
            return {
                "success": True,
                "session_id": self.conversation_session,
                "welcome_message": welcome_message,
                "user_context": user_context
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to start conversation: {e}"
            }
    
    async def _send_message(self, task):
        """Process a message in the current conversation"""
        
        try:
            message = task.get("message", "")
            user_id = task.get("user_id", self.current_user)
            session_id = task.get("session_id", self.conversation_session)
            
            if not message:
                return {"success": False, "error": "No message provided"}
            
            if not user_id or not session_id:
                return {"success": False, "error": "No active conversation session"}
            
            # Store user message
            user_message_id = await self.store_memory(
                layer=MemoryLayer.EPISODIC,
                namespace=f"conversations/{user_id}/sessions/{session_id}",
                content_type="user_message",
                data={
                    "message": message,
                    "timestamp": datetime.now().isoformat(),
                    "user_id": user_id,
                    "session_id": session_id
                },
                tags=["conversation", "user_message", user_id],
                metadata={"user_id": user_id, "session_id": session_id, "message_type": "user"}
            )
            
            # Get conversation context
            conversation_context = await self._get_conversation_context(user_id, session_id)
            
            # Generate response using GPT-4 with context
            response = await self._generate_contextual_response(message, conversation_context, user_id)
            
            # Store agent response
            agent_message_id = await self.store_memory(
                layer=MemoryLayer.EPISODIC,
                namespace=f"conversations/{user_id}/sessions/{session_id}",
                content_type="agent_message",
                data={
                    "message": response["message"],
                    "timestamp": datetime.now().isoformat(),
                    "user_id": user_id,
                    "session_id": session_id,
                    "context_used": len(conversation_context.get("recent_messages", [])),
                    "response_metadata": response.get("metadata", {})
                },
                tags=["conversation", "agent_message", user_id],
                metadata={"user_id": user_id, "session_id": session_id, "message_type": "agent"}
            )
            
            return {
                "success": True,
                "response": response["message"],
                "session_id": session_id,
                "context_used": len(conversation_context.get("recent_messages", [])),
                "message_ids": {
                    "user_message": user_message_id,
                    "agent_response": agent_message_id
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to process message: {e}"
            }
    
    async def _get_user_context(self, user_id):
        """Get user context from previous conversations"""
        
        # Get recent conversation sessions
        recent_sessions = await self.retrieve_memory(MemoryLayer.EPISODIC, {
            "namespace_prefix": f"conversations/{user_id}",
            "content_type": "conversation_start",
            "limit": 5
        })
        
        # Get user preferences and patterns
        user_messages = await self.retrieve_memory(MemoryLayer.EPISODIC, {
            "namespace_prefix": f"conversations/{user_id}",
            "content_type": "user_message",
            "limit": 20
        })
        
        # Analyze user patterns
        common_topics = self._analyze_user_topics(user_messages)
        conversation_style = self._analyze_conversation_style(user_messages)
        
        return {
            "user_id": user_id,
            "recent_sessions": [session.data for session in recent_sessions],
            "total_messages": len(user_messages),
            "common_topics": common_topics,
            "conversation_style": conversation_style,
            "last_active": recent_sessions[0].created_at.isoformat() if recent_sessions else None
        }
    
    async def _get_conversation_context(self, user_id, session_id):
        """Get current conversation context"""
        
        # Get recent messages from current session
        recent_messages = await self.retrieve_memory(MemoryLayer.EPISODIC, {
            "namespace": f"conversations/{user_id}/sessions/{session_id}",
            "content_type": ["user_message", "agent_message"],
            "limit": 10
        })
        
        # Sort by timestamp
        recent_messages.sort(key=lambda x: x.created_at)
        
        # Format for context
        formatted_messages = []
        for msg in recent_messages:
            msg_type = "User" if msg.content_type == "user_message" else "Assistant"
            formatted_messages.append({
                "type": msg_type,
                "message": msg.data["message"],
                "timestamp": msg.data["timestamp"]
            })
        
        return {
            "session_id": session_id,
            "recent_messages": formatted_messages,
            "message_count": len(formatted_messages)
        }
    
    def _analyze_user_topics(self, messages):
        """Analyze common topics from user messages"""
        
        topic_keywords = {
            "technical": ["code", "programming", "software", "algorithm", "data", "system"],
            "science": ["research", "experiment", "quantum", "physics", "chemistry", "biology"],
            "personal": ["feeling", "think", "believe", "personal", "family", "friend"],
            "work": ["project", "deadline", "meeting", "colleague", "task", "work"]
        }
        
        topic_scores = {topic: 0 for topic in topic_keywords}
        
        for message in messages:
            msg_text = message.data.get("message", "").lower()
            for topic, keywords in topic_keywords.items():
                for keyword in keywords:
                    if keyword in msg_text:
                        topic_scores[topic] += 1
        
        # Return topics sorted by frequency
        return sorted(topic_scores.items(), key=lambda x: x[1], reverse=True)[:3]
    
    def _analyze_conversation_style(self, messages):
        """Analyze user's conversation style"""
        
        if not messages:
            return "unknown"
        
        avg_length = sum(len(msg.data.get("message", "").split()) for msg in messages) / len(messages)
        question_count = sum(1 for msg in messages if "?" in msg.data.get("message", ""))
        
        if avg_length > 20:
            style = "detailed"
        elif avg_length < 5:
            style = "brief"
        else:
            style = "conversational"
        
        if question_count / len(messages) > 0.5:
            style += "_inquisitive"
        
        return style
    
    async def _generate_welcome_message(self, user_id, user_context):
        """Generate personalized welcome message"""
        
        if not user_context.get("recent_sessions"):
            return "Hello! I'm your lab assistant. How can I help you today?"
        
        last_active = user_context.get("last_active")
        common_topics = user_context.get("common_topics", [])
        
        context_prompt = f"""Generate a personalized welcome message for a returning user.

User context:
- Previous sessions: {len(user_context.get('recent_sessions', []))}
- Last active: {last_active}
- Common topics: {', '.join([topic[0] for topic in common_topics[:2]])}
- Total messages: {user_context.get('total_messages', 0)}

Keep it warm, brief, and acknowledge their return. Mention relevant topics if appropriate.
"""
        
        messages = [
            SystemMessage(content="You are a friendly and helpful lab assistant."),
            HumanMessage(content=context_prompt)
        ]
        
        response = await self.chat_model.ainvoke(messages)
        return response.content.strip()
    
    async def _generate_contextual_response(self, message, conversation_context, user_id):
        """Generate response using conversation context"""
        
        # Build context for GPT-4
        context_messages = []
        for msg in conversation_context.get("recent_messages", [])[-6:]:  # Last 6 messages
            context_messages.append(f"{msg['type']}: {msg['message']}")
        
        context_text = "\\n".join(context_messages) if context_messages else "No previous context"
        
        system_prompt = f"""You are a helpful and knowledgeable lab assistant having a conversation with user {user_id}.

Recent conversation context:
{context_text}

Guidelines:
- Maintain conversational flow and remember what was discussed
- Be helpful, friendly, and professional
- Reference previous messages when relevant
- Provide detailed answers for technical questions
- Ask follow-up questions when appropriate
- Keep responses concise but informative
"""
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=message)
        ]
        
        response = await self.chat_model.ainvoke(messages)
        
        return {
            "message": response.content.strip(),
            "metadata": {
                "context_messages_used": len(context_messages),
                "response_length": len(response.content.split()),
                "generated_at": datetime.now().isoformat()
            }
        }
    
    async def _get_conversation_history(self, task):
        """Get conversation history for a user"""
        
        user_id = task.get("user_id", self.current_user)
        session_id = task.get("session_id")
        limit = task.get("limit", 50)
        
        if not user_id:
            return {"success": False, "error": "No user_id provided"}
        
        # Build query
        if session_id:
            namespace = f"conversations/{user_id}/sessions/{session_id}"
        else:
            namespace = f"conversations/{user_id}"
        
        # Get messages
        messages = await self.retrieve_memory(MemoryLayer.EPISODIC, {
            "namespace_prefix": namespace,
            "content_type": ["user_message", "agent_message"],
            "limit": limit
        })
        
        # Sort by timestamp
        messages.sort(key=lambda x: x.created_at)
        
        # Format history
        history = []
        for msg in messages:
            msg_type = "user" if msg.content_type == "user_message" else "agent"
            history.append({
                "type": msg_type,
                "message": msg.data["message"],
                "timestamp": msg.data["timestamp"],
                "session_id": msg.data.get("session_id", "unknown")
            })
        
        return {
            "success": True,
            "user_id": user_id,
            "history": history,
            "total_messages": len(history)
        }
    
    async def _end_conversation(self, task):
        """End the current conversation session"""
        
        user_id = task.get("user_id", self.current_user)
        session_id = task.get("session_id", self.conversation_session)
        
        if not user_id or not session_id:
            return {"success": False, "error": "No active conversation to end"}
        
        # Store conversation end event
        await self.store_memory(
            layer=MemoryLayer.EPISODIC,
            namespace=f"conversations/{user_id}/sessions/{session_id}",
            content_type="conversation_end",
            data={
                "user_id": user_id,
                "session_id": session_id,
                "end_time": datetime.now().isoformat(),
                "duration": "calculated_by_processor"
            },
            tags=["conversation", "end", user_id],
            metadata={"user_id": user_id, "session_id": session_id}
        )
        
        # Clear current session
        self.current_user = None
        self.conversation_session = None
        
        return {
            "success": True,
            "message": "Conversation session ended",
            "session_id": session_id
        }
    
    async def _get_user_profile(self, task):
        """Get user profile based on conversation history"""
        
        user_id = task.get("user_id")
        if not user_id:
            return {"success": False, "error": "No user_id provided"}
        
        user_context = await self._get_user_context(user_id)
        
        return {
            "success": True,
            "user_profile": user_context
        }


async def demo_conversational_memory():
    """Demonstrate conversational memory capabilities"""
    
    print("=== Conversational Memory Demo ===\\n")
    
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
    
    # Initialize conversational agent
    print("💬 Initializing Conversational Agent...")
    agent = ConversationalAgent(config)
    
    try:
        await agent.start()
        
        print("✅ Conversational Agent initialized with episodic memory\\n")
        
        # Simulate conversations with different users
        users = ["alice", "bob"]
        
        for user in users:
            print(f"\\n👤 Starting conversation with user: {user}")
            print("=" * 50)
            
            # Start conversation
            start_result = await agent.safe_process_task({
                "type": "start_conversation",
                "user_id": user
            })
            
            if start_result.get("success"):
                session_id = start_result["session_id"]
                print(f"🚀 Session started: {session_id[:8]}...")
                print(f"🤖 Welcome: {start_result['welcome_message']}")
                
                user_context = start_result.get('user_context', {})
                if user_context.get('recent_sessions'):
                    print(f"📚 Found {len(user_context['recent_sessions'])} previous sessions")
                
                # Simulate conversation
                if user == "alice":
                    conversation = [
                        "Hi, I'm working on a quantum dot experiment",
                        "I need help setting up gate voltage measurements",
                        "What safety precautions should I consider?",
                        "Thanks, I'll start with dry-run mode first"
                    ]
                else:
                    conversation = [
                        "Hello, I'm analyzing some topological insulator data", 
                        "The transport measurements look unusual",
                        "Could this be related to surface state scattering?",
                        "I should check the sample quality"
                    ]
                
                for i, msg in enumerate(conversation, 1):
                    print(f"\\n{user}: {msg}")
                    
                    msg_result = await agent.safe_process_task({
                        "type": "send_message",
                        "message": msg,
                        "user_id": user,
                        "session_id": session_id
                    })
                    
                    if msg_result.get("success"):
                        response = msg_result["response"]
                        context_used = msg_result.get("context_used", 0)
                        print(f"🤖: {response}")
                        print(f"   (used context from {context_used} previous messages)")
                    else:
                        print(f"❌ Message failed: {msg_result.get('error')}")
                    
                    # Small delay between messages
                    await asyncio.sleep(0.5)
                
                # End conversation
                end_result = await agent.safe_process_task({
                    "type": "end_conversation",
                    "user_id": user,
                    "session_id": session_id
                })
                
                if end_result.get("success"):
                    print(f"\\n✅ Conversation ended: {end_result['message']}")
            
            else:
                print(f"❌ Failed to start conversation: {start_result.get('error')}")
        
        # Demonstrate memory persistence - start second conversation with alice
        print("\\n\\n🔄 Testing Memory Persistence - Second conversation with Alice")
        print("=" * 60)
        
        # Start new conversation with alice (should remember previous)
        start2_result = await agent.safe_process_task({
            "type": "start_conversation",
            "user_id": "alice"
        })
        
        if start2_result.get("success"):
            print(f"🤖 Welcome back: {start2_result['welcome_message']}")
            
            user_context = start2_result.get('user_context', {})
            print(f"📊 User context: {user_context.get('total_messages', 0)} previous messages")
            print(f"🏷️  Common topics: {user_context.get('common_topics', [])[:2]}")
            
            # Continue conversation
            follow_up_msg = "I'm back! Did the dry-run mode work well for gate measurements?"
            
            print(f"\\nalice: {follow_up_msg}")
            
            msg_result = await agent.safe_process_task({
                "type": "send_message",
                "message": follow_up_msg,
                "user_id": "alice",
                "session_id": start2_result["session_id"]
            })
            
            if msg_result.get("success"):
                print(f"🤖: {msg_result['response']}")
                print(f"   (Should reference previous conversation about dry-run mode)")
        
        # Show conversation history
        print("\\n\\n📜 Conversation History for Alice:")
        print("=" * 40)
        
        history_result = await agent.safe_process_task({
            "type": "get_conversation_history",
            "user_id": "alice",
            "limit": 10
        })
        
        if history_result.get("success"):
            history = history_result["history"]
            print(f"Total messages: {history_result['total_messages']}")
            
            for msg in history[-6:]:  # Show last 6 messages
                msg_type = "👤" if msg["type"] == "user" else "🤖"
                print(f"{msg_type} {msg['message'][:60]}...")
        
        # Show user profiles
        print("\\n\\n👥 User Profiles:")
        print("=" * 20)
        
        for user in users:
            profile_result = await agent.safe_process_task({
                "type": "get_user_profile", 
                "user_id": user
            })
            
            if profile_result.get("success"):
                profile = profile_result["user_profile"]
                print(f"\\nUser: {user}")
                print(f"  Messages: {profile.get('total_messages', 0)}")
                print(f"  Sessions: {len(profile.get('recent_sessions', []))}")
                print(f"  Style: {profile.get('conversation_style', 'unknown')}")
                if profile.get('common_topics'):
                    topics = [f"{topic[0]}({topic[1]})" for topic in profile['common_topics'][:2]]
                    print(f"  Topics: {', '.join(topics)}")
        
        print("\\n" + "=" * 60)
        print("🎉 Conversational Memory Demo Complete!")
        print("💡 The agent maintained context across sessions, remembered user preferences,")
        print("   and provided personalized interactions based on conversation history.")
        print("🔧 Check the episodic memory storage to see stored conversations")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        await agent.stop()


if __name__ == "__main__":
    # Run the demo
    asyncio.run(demo_conversational_memory())