# NovaQ — AI Powered Search & Chat

NovaQ is an **AI-powered search and conversational assistant** built with **Streamlit**, **Tavily API**, and **Ollama Llama models**.  
It lets you **ask questions in natural language** and receive concise answers or bullet-point summaries from real-time web search results.

---

## Features

- **Real-Time Web Search** — Integrates with Tavily API for up-to-date, relevant results.  
- **AI-Powered Summaries** — Uses a local Ollama Llama 3.2 model to generate concise answers.  
- **Dual Answer Modes** — Delivers either short summaries or structured bullet points depending on the query.  
- **Multi-Chat Support** — Create, switch, and manage multiple chat sessions with persistent history.    
- **Reliable Storage** — Maintains chat sessions and search history in JSON for easy retrieval.  

---

## Workflow

1. **User Input**  
   The user enters a natural language query through the Streamlit interface.  

2. **Search Phase**  
   The query is sent to the Tavily API, which fetches the most relevant real-time search results.  
   The top results are extracted and prepared for processing.  

3. **LLM Synthesis**  
   A local Llama 3.2 model (via Ollama) processes the retrieved content:  
   - If the query requests a list, the response is structured as numbered bullet points.  
   - Otherwise, a concise one–two sentence summary is generated.  
   If the model fails, a fallback summarizer ensures a usable answer.  

4. **Response Delivery**  
   The final answer is displayed in the chat window with a timestamp.  

5. **Session and History Management**  
   - Conversations are stored persistently to allow multi-chat support.  
   - All queries and answers are logged so users can revisit past interactions.  

6. **User Options**  
   Users can start new sessions, switch between existing ones, or delete old conversations.  
