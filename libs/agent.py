from langchain_groq import ChatGroq
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun,WikipediaQueryRun,DuckDuckGoSearchRun
from langchain_classic.agents import initialize_agent,AgentType
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.messages import SystemMessage, HumanMessage
from langchain_classic import hub
from langchain_classic.agents import create_openai_tools_agent
from langchain.agents import create_agent
from langchain_classic.agents import AgentExecutor
import ollama

import os
from dotenv import load_dotenv

load_dotenv()
## load the GROQ API Key
groq_api_key=os.getenv("GROQ_API_KEY")

#llm=ChatGroq(groq_api_key=groq_api_key,model_name="llama-3.3-70b-versatile")
o = os.getenv("OLLAMA_MODEL")

## Arxiv and wikipedia Tools
arxiv_wrapper=ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200)
arxiv=ArxivQueryRun(api_wrapper=arxiv_wrapper)

api_wrapper=WikipediaAPIWrapper(top_k_results=1,doc_content_chars_max=200)
wiki=WikipediaQueryRun(api_wrapper=api_wrapper)

search=DuckDuckGoSearchRun(name="Search")

def generate_answer_agent_tools(query):

    tools=[search,arxiv,wiki]

    system_prompt = (
        """You are a helpful assisstnat"""
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder("chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )

    agent = create_openai_tools_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose= True)
    response = agent_executor.invoke({"input": query})

    return response