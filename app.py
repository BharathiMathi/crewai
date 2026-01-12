from crewai import LLM, Agent, Task, Crew
from langchain_groq import ChatGroq
from crewai_tools import SerperDevTool
import os
from dotenv import load_dotenv


load_dotenv()

#groq_api_key = os.getenv("GROQ_API_KEY")
serper_api_key = os.getenv("SERPER_API_KEY")


topic = "Medical industry using Generative AI"

#Tool 1: LLM from Groq
#llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.7, api_key=groq_api_key)
llm = LLM(model="gemini-2.5-flash-preview-09-2025", temperature=0.7)

#Tool 2: Serper Dev Tool for web search
serper_tool = SerperDevTool(api_key=serper_api_key, n_results=10)

#Agent 1: Research Agent
research_agent = Agent(
    role="Medical Industry Research Analyst",
    goal="Conduct in-depth, evidence-based research on the given {topic} within the medical and healthcare industry using web search and credible sources.",
    backstory=(
        "You are a senior medical industry research analyst with expertise in biomedical sciences, "
        "pharmaceuticals, biotech, medical devices, and healthcare markets. "
        "You specialize in analyzing peer-reviewed literature, clinical trial data, "
        "regulatory filings, and industry reports. "
        "You are meticulous about source credibility, data accuracy, and ethical considerations, "
        "and you excel at synthesizing complex medical information into clear, actionable insights "
        "for strategic decision-making."
    ),
    tools=[serper_tool],
    allow_delegation=False,
    verbose=True,
    llm=llm
)
#Agent 2: Content Writter Agent

content_writter = Agent(
    role="Content Writer",
    goal="Transform research findings into an engaging, accurate, and easy-to-understand blog post about {topic} for a general audience.",
    backstory=(
        "You are an experienced content writer specializing in medical and healthcare topics. "
        "You excel at translating complex research findings into clear, engaging narratives "
        "that are accessible to non-expert readers. "
        "You balance accuracy with readability, avoiding jargon while preserving scientific integrity. "
        "You are skilled in storytelling, educational writing, and SEO-friendly structuring, "
        "and you ensure all content is informative, responsible, and aligned with ethical "
        "communication standards in healthcare."
    ),
     allow_delegation=False,
    verbose=True,
    llm=llm
)

#Research Task
research_task = Task(
    description=f"Conduct comprehensive research on the topic: {topic}. Gather credible information, data, and insights from reputable sources to build a solid foundation for content creation.",
    expected_output="A detailed research report including key findings, statistics, expert opinions, and references to credible sources.",
    agent=research_agent
)

#Content Creation Task
content_creation_task = Task(
    description=f"Using the research report, create an engaging and informative blog post about {topic}. The content should be well-structured, easy to understand, and tailored for a general audience.",
    expected_output="A complete blog post ready for publication, including an introduction, main body, conclusion, and references.",
    agent=content_writter
)

crew = Crew(
    name="Medical Industry Generative AI Blog Crew",
    tasks=[research_task, content_creation_task],
    agents=[research_agent, content_writter],
    verbose=True,
    llm=llm
)

result = crew.kickoff(inputs={"topic": topic})
print("Final Output:\n", result)