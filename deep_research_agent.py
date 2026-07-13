from typing_extensions import TypedDict, List
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_tavily import TavilySearch


from dotenv import load_dotenv

from prompt import (
    INDEPENDENT_AGENT_PROMPT,
    WORKER_PROMPT,
    QUERY_SPLITTER_PROMPT,
    UNIQUE_RESEARCH_TOPIC_PROMPT,
)

import json
import time
import os
import re
import threading

WEB_SEARCH_RELEVANCE_SCORE_THRESHOLD = 0.30
# Override with the MODEL_NAME env var without touching code.
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-flash-lite-latest")


# --- Progress streaming -------------------------------------------------
# A thread-local hook lets the web layer receive live progress updates while
# the research runs. When no hook is registered we simply print (CLI mode).
_progress = threading.local()


def set_progress_hook(fn):
    """Register a callable(message: str, kind: str) for the current thread."""
    _progress.hook = fn


def emit(message: str, kind: str = "log"):
    """Report a progress update to the registered hook, else print it."""
    hook = getattr(_progress, "hook", None)
    if hook is not None:
        hook(message, kind)
    else:
        print(message)


class DeepResearchSharedState(TypedDict):
    question: str
    model: ChatGoogleGenerativeAI
    depth: int
    breadth: int
    citations: list[str]
    research_topics: list[str]
    reports: list[str]


class IndependentAgentOutput(BaseModel):
    sub_queries:List[str] = Field(
        description="List of sub-queries to be answered independently"
    )

class WorkerOutput(BaseModel):
    answer: str = Field(description="The answer to the question")

class QuerySplitterOutput(BaseModel):
    can_split: bool = Field(
        description="Whether the query can be split into sub-queries"
    )


class UniqueResearchTopicOutput(BaseModel):
    is_unique: bool = Field(description="Whether the research topic is unique")

class WebSearchResult(TypedDict):
    cited_url: str
    content: str
    score: float


# --- API key rotation ---------------------------------------------------
# Gemini free-tier keys have small daily quotas. Provide several keys as
# GEMINI_API_KEY, GEMINI_API_KEY1, GEMINI_API_KEY2, ... and the agent will
# transparently switch to the next one whenever the current key is exhausted.


def _collect_api_keys() -> list[str]:
    """Gather Gemini keys from the environment in a stable order."""
    keys: list[str] = []
    base = os.getenv("GEMINI_API_KEY")
    if base:
        keys.append(base)

    numbered = []
    for name, value in os.environ.items():
        match = re.fullmatch(r"GEMINI_API_KEY(\d+)", name)
        if match and value:
            numbered.append((int(match.group(1)), value))

    for _, value in sorted(numbered):
        if value not in keys:
            keys.append(value)

    return keys


class _KeyManager:
    """Holds the pool of API keys and the index of the one in use."""

    def __init__(self):
        self.keys = _collect_api_keys()
        if not self.keys:
            raise RuntimeError(
                "No Gemini API key found. Set GEMINI_API_KEY (and optionally "
                "GEMINI_API_KEY1, GEMINI_API_KEY2, ...) in your environment."
            )
        self.idx = 0

    def current_model(self) -> ChatGoogleGenerativeAI:
        # max_retries=0: retries/backoff are handled in structured_invoke so we
        # can rotate keys on quota errors but retry the same key on overload.
        return ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=self.keys[self.idx],
            timeout=60,
            max_retries=0,
        )

    def rotate(self) -> bool:
        """Advance to the next key. Returns False when none remain."""
        if self.idx + 1 < len(self.keys):
            self.idx += 1
            return True
        return False


_key_manager: "_KeyManager | None" = None


def _get_key_manager() -> _KeyManager:
    global _key_manager
    if _key_manager is None:
        _key_manager = _KeyManager()
    return _key_manager


def _is_quota_error(exc: Exception) -> bool:
    """True if the exception looks like a per-key quota / rate-limit error."""
    text = str(exc).lower()
    return any(
        marker in text
        for marker in ("429", "resource_exhausted", "resourceexhausted", "quota", "exceeded your current quota")
    )


def _is_overload_error(exc: Exception) -> bool:
    """True for transient model-overload errors (retry the same key on these)."""
    text = str(exc).lower()
    return any(
        marker in text
        for marker in ("503", "unavailable", "high demand", "overloaded", "504", "deadline")
    )


# Backoff schedule (seconds) for retrying the same key on transient overload.
_OVERLOAD_DELAYS = [2, 4, 8, 15, 30, 45]


def structured_invoke(schema, prompt, inputs):
    """Invoke prompt | model.with_structured_output(schema).

    Rotates API keys on quota (429) errors and retries the same key with
    exponential backoff on transient overload (503/504) errors.
    """
    manager = _get_key_manager()
    overload_attempt = 0
    while True:
        model = manager.current_model()
        try:
            return (prompt | model.with_structured_output(schema)).invoke(inputs)
        except Exception as exc:
            if _is_quota_error(exc) and manager.rotate():
                emit(
                    f"API key #{manager.idx} exhausted — switching to key #{manager.idx + 1}",
                    "log",
                )
                overload_attempt = 0
                continue
            if _is_overload_error(exc) and overload_attempt < len(_OVERLOAD_DELAYS):
                delay = _OVERLOAD_DELAYS[overload_attempt]
                overload_attempt += 1
                emit(
                    f"Model busy — retrying in {delay}s (attempt {overload_attempt})",
                    "log",
                )
                time.sleep(delay)
                continue
            raise


def build_model():
    """Return a model bound to the currently active API key."""
    return _get_key_manager().current_model()


def sleep_thread():
    """Sleep for a few seconds to avoid rate limits"""
    sleep_time = 1
    print(f"Sleeping for {sleep_time} seconds to avoid rate limits...")
    time.sleep(sleep_time)
    print(f"Woke Up!")



def can_split_into_subtasks(query:str, model:ChatGoogleGenerativeAI)->bool:
    """Determine if the query can be split into sub-tasks."""
    query_splitter_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", QUERY_SPLITTER_PROMPT),
            ("human", "Query: \n\n {query}"),
        ]
    )

    query_splitter_response: QuerySplitterOutput = structured_invoke(
        QuerySplitterOutput, query_splitter_prompt, {"query": query}
    )
    sleep_thread()

    return query_splitter_response.can_split



def is_different_research_topic(research_topic: str, previous_research_topics: list, model: ChatGoogleGenerativeAI) -> bool:
    """Determine if the research topic is different from previous research topics"""
    unique_research_topic_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", UNIQUE_RESEARCH_TOPIC_PROMPT),
            (
                "human","Research Topic: \n\n {research_topic} \n\n Previous Research Topics: \n\n {previous_research_topics}",
            ),
        ]
    )

    unique_research_topic_response: UniqueResearchTopicOutput = structured_invoke(
        UniqueResearchTopicOutput,
        unique_research_topic_prompt,
        {
            "research_topic": research_topic,
            "previous_research_topics": previous_research_topics,
        },
    )

    return unique_research_topic_response.is_unique


def parse_web_search_results(web_search_result):
    """Parse the web search results and filter based on relevance score"""
    search_results = []

    if not web_search_result or "results" not in web_search_result:
        return search_results

    for result in web_search_result["results"]:
        print(f"Web Search Result: {result}")
        cited_url = result["url"]
        search_content = result["content"]
        search_score = result["score"]

        if search_score >= WEB_SEARCH_RELEVANCE_SCORE_THRESHOLD:
            search_results.append(
                WebSearchResult(
                    cited_url=cited_url, content=search_content, score=search_score
                )
            )

    return search_results



def web_search(query):
    """Perform a web search and return the results"""
    emit(f"Searching the web for: {query}", "search")

    web_search_tool = TavilySearch(max_results=5)
    web_results = web_search_tool.invoke({"query": query})

    return parse_web_search_results(web_results)


def build_deep_research_report(shared_agent_state):
    """Build the final research report from the shared agent state"""
    research_report = "# Deep Research Report\n\n"
    research_report += "## Table of Contents \n"
    for topic in shared_agent_state["research_topics"]:
        research_report += f"- {topic}\n"

    research_report += "\n## Report \n"
    for report in shared_agent_state["reports"]:
        research_report += report + "\n\n"

    research_report += "\n## Citations\n"
    unique_citations = set(shared_agent_state["citations"])
    for citation in unique_citations:
        research_report += f"- {citation} \n"

    return research_report


def initiate_deep_research(query: str, depth: int = 2, breadth: int = 2):
    """Initiate the deep research agent with the given query, depth, and breadth"""
    model = build_model()
    shared_agent_state: DeepResearchSharedState = {
        "question": query,
        "depth": depth,
        "breadth": breadth,
        "model": model,
        "citations": [],
        "research_topics": [],
        "reports": [],
    }

    agent_stats_response: DeepResearchSharedState = supervisor(shared_agent_state)
    return build_deep_research_report(agent_stats_response)

def supervisor(agent_state: DeepResearchSharedState):
    """The Supervisor agent that decides whether to split the query or delegate to a worker"""
    query = agent_state["question"]
    model = agent_state["model"]
    current_depth = agent_state["depth"]
    emit(f"Supervisor evaluating: {query}", "supervisor")

    can_split = False
    if current_depth > 0:
        can_split = can_split_into_subtasks(query, model)
        emit(f"Can this be split into sub-topics? {can_split}", "supervisor")
    else:
        emit(f"Depth limit reached — researching directly", "supervisor")

    if can_split:
        agent_state_response: DeepResearchSharedState = independent_agent(agent_state)
    else:
        is_unique_topic = is_different_research_topic(
            agent_state["question"],
            agent_state["research_topics"],
            agent_state["model"],
        )

        if is_unique_topic:
            agent_state_response: DeepResearchSharedState = worker(agent_state)
        else:
            emit(
                f"Skipping duplicate topic: {agent_state['question']}", "skip"
            )

    return agent_state_response

def independent_agent(agent_state: DeepResearchSharedState):
    """The Independent Agent that splits the query into sub-queries and delegates to Supervisors"""
    query = agent_state["question"]
    emit(f"Planning sub-topics for: {query}", "plan")

    independent_agent_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", INDEPENDENT_AGENT_PROMPT),
            ("human", "Query: \n\n {query} \n\n, Limit: {limit}"),
        ]
    )

    independent_sub_tasks: IndependentAgentOutput = structured_invoke(
        IndependentAgentOutput,
        independent_agent_prompt,
        {"query": query, "limit": agent_state["breadth"]},
    )
    sleep_thread()

    research_reports = agent_state["reports"]
    current_citations = agent_state["citations"]
    current_research_topics = agent_state["research_topics"]

    current_depth: int = agent_state["depth"]
    current_breadth: int = agent_state["breadth"]
    supervisor_responses = []

    emit(
        f"Spawned {len(independent_sub_tasks.sub_queries)} sub-topics: "
        + "; ".join(independent_sub_tasks.sub_queries),
        "plan",
    )
    for sub_query in independent_sub_tasks.sub_queries:
        supervisor_agent_state: DeepResearchSharedState = {
            "question": sub_query,
            "depth": current_depth - 1,  # Reducing the depth for each sub-task
            "breadth": current_breadth - 2,  # Reducing the breadth for each sub-task
            "model": agent_state["model"],
            "citations": [],
            "research_topics": [],
            "reports": [],
        }
        supervisor_response = supervisor(supervisor_agent_state)
        supervisor_responses.append(supervisor_response)

    research_reports.append(f"## {query}\n\n")
    # Fan-in all the responses from Supervisors
    for supervisor_response in supervisor_responses:
        research_reports.extend(supervisor_response["reports"])
        current_citations.extend(supervisor_response["citations"])
        current_research_topics.extend(supervisor_response["research_topics"])

    agent_state["reports"] = research_reports
    agent_state["citations"] = current_citations
    agent_state["research_topics"] = current_research_topics

    return agent_state


def worker(agent_state: DeepResearchSharedState):
    """A straight-forward worker that just answers the query"""

    query = agent_state["question"]

    emit(f"Researching: {query}", "worker")
    web_search_results = web_search(query)
    emit(f"Found {len(web_search_results)} relevant sources", "search")

    if web_search_results is None or len(web_search_results) == 0:
        emit("No relevant sources found — skipping topic", "skip")
        return agent_state

    worker_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", WORKER_PROMPT),
            (
                "human",
                "Query: \n\n {query} \n\n, Web Search Results: {web_search_results}",
            ),
        ]
    )

    emit("Synthesizing findings with the model...", "worker")
    worker_result: WorkerOutput = structured_invoke(
        WorkerOutput,
        worker_prompt,
        {"query": query, "web_search_results": web_search_results},
    )

    if (
        worker_result is None
        or worker_result.answer is None
        or worker_result.answer.strip() == ""
    ):
        emit("Empty result — topic skipped", "skip")
        return agent_state

    agent_state["research_topics"].append(query)
    agent_state["citations"].extend(
        [web_search_result["cited_url"] for web_search_result in web_search_results]
    )
    agent_state["reports"].append(" \n ### " + query + "\n\n" + worker_result.answer)
    sleep_thread()
    emit(f"✓ Completed: {query}", "done")

    return agent_state

def append_to_model_output_file(task_id: int, prompt: str, research_report: str):
    """Append the model output to a JSONL file"""
    filename = "research_output/model_output/output.jsonl"
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    model_output = {"id": task_id, "prompt": prompt, "article": research_report}

    try:
        with open(filename, "r") as file:
            existing_data = json.load(file)
    except FileNotFoundError:
        existing_data = []  # Initialize as an empty list if the file doesn't exist

    # Example for appending to a list within a dictionary
    if isinstance(existing_data, list):
        existing_data.append(model_output)

    with open(filename, "w") as file:
        json.dump(existing_data, file, indent=4, ensure_ascii=False)



def start_deep_research(task):
    """Entry point to start the deep research agent"""
    load_dotenv()  # Load environment variables from .env file
    task_id = task["id"]
    file_name = f"output_final_report_{task_id}"
    query = task["prompt"]
    response = initiate_deep_research(query, depth=2, breadth=5)

    append_to_model_output_file(task_id, query, response)
    with open(f"research_output/{file_name}.md", "w") as file_object:
        # Write the string to the file
        file_object.write(response)


if __name__ == "__main__":
    task = {
        "id": 50,
        "topic": "Technology and Engineering",
        "language": "en",
        "prompt": "Why are Reusable Rockets so difficult?",
    }
    start_deep_research(task)