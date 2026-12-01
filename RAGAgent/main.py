# Load environment variables from the .env file.
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from uuid import uuid4
import ast
import math
import re
import json


load_dotenv()

# Make your agent remember everything.
def get_recent_retrieval_history(agent, config):
    # Read the saved state for the current conversation thread.
    state = agent.get_state(config)

    # Keep only the most recent six messages to limit retrieval context.
    messages = state.values.get("messages", [])[-6:]

    # Store the cleaned conversation turns that will help resolve follow-up questions.
    history_lines = []

    for message in messages:
        # Get the message text and role without assuming every message has these attributes.
        content = getattr(message, "content", "")
        message_type = getattr(message, "type", "")

        # Ignore non-text message content.
        if not isinstance(content, str):
            continue

        if message_type == "human":
            # Extract the original question from the prompt previously sent to the agent.
            match = re.search(
                r"User question:\s*(.*?)(?:\n\nCitation instructions:|\Z)",
                content,
                flags=re.DOTALL
            )
            if match:
                history_lines.append(f"User: {match.group(1).strip()}")

        elif message_type == "ai" and content.strip():
            # Keep a shortened copy of the previous assistant answer for follow-up context.
            history_lines.append(f"Assistant: {content[:800]}")

    # Return the recent turns as a single text block.
    return "\n".join(history_lines)

# Models
# Create the embedding model used to search the book and the chat model used to answer.
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
llm = ChatOpenAI(model="gpt-5.4-mini", temperature=0)

# Open the existing Chroma Database that was created previously in ingest.py
# Reuse the persistent collection created during document ingestion.
vector_store = Chroma(
    collection_name="griffiths_book",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
    collection_metadata={"hnsw:space": "cosine"},
    relevance_score_fn=lambda distance: 1 - distance / 2,
)

# Adding a retriever
# Configure an MMR retriever to balance query relevance and passage diversity.
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 12,
        "lambda_mult": 0.5
    }
)

# Starting Value
# Set the minimum relevance score required for a passage to be considered.
MIN_RELEVANCE_SCORE = 0.35

# Add the tools for the Agent.
@tool
# Let Agent search through the document.
def search_griffiths(query: str, history: str = "") -> str:
    """Search the Griffiths textbook and return relevant passages."""

    # Rewrite the question in English, using recent conversation only to resolve follow-ups.
    rewrite = llm.invoke([
        (
            "system",
            "Rewrite the user's question as one concise English search query "
            "for an English electromagnetism textbook. Preserve named laws and "
            "technical terms. Return only the query. Do not answer the question."
        ),
        (
            "human",
            f"Recent conversation:\n{history or '(none)'}\n\n"
            f"Current question:\n{query}"
        )
    ])
    english_query = rewrite.content.strip()

    # Search in both the user's language and the English-rewritten version.
    search_queries = list(dict.fromkeys([query, english_query]))
    merged_results = {}

    for search_query in search_queries:
        # Retrieve the twenty closest passages for each search query.
        results = vector_store.similarity_search_with_relevance_scores(
            search_query,
            k=20
        )

        for doc, score in results:
            # Deduplicate repeated passages and keep their highest relevance score.
            key = doc.id or (doc.metadata.get("page"), doc.page_content)
            if key not in merged_results or score > merged_results[key][1]:
                merged_results[key] = (doc, score)

    # Sort the combined results from highest to lowest relevance.
    results = sorted(
        merged_results.values(),
        key=lambda item: item[1],
        reverse=True
    )

    # Keep only candidates that pass the page and relevance filters.
    candidate_results = []

    for doc, score in results:
        pdf_page = doc.metadata.get("page")

        # Skip the table of contents and index pages in this PDF.
        if pdf_page == 7 or (pdf_page is not None and pdf_page >= 587):
            continue

        if score >= MIN_RELEVANCE_SCORE:
            candidate_results.append((doc, score))

    # Keep a broader candidate pool for the reranker.
    candidate_results = candidate_results[:30]

    # Stop retrieval if no candidates pass the filters.
    if not candidate_results:
        return "NO_RELEVANT_PASSAGES_FOUND"

    # Assign temporary IDs so the reranker can refer to passages without inventing sources.
    candidate_map = {
        f"C{index}": result
        for index, result in enumerate(candidate_results, start=1)
    }

    # Format the candidate passages for the second-stage relevance ranking.
    candidate_text = "\n\n".join(
        f"[C{index}]\n{doc.page_content}"
        for index, (doc, score) in enumerate(candidate_results, start=1)
    )

    # Ask the model to rank only the passages that directly support the question.
    ranking_response = llm.invoke([
        (
            "system",
            "You rank retrieved passages for a book question. Select passages that "
            "directly contain evidence needed to answer the question. A passage that "
            "only mentions the topic is not enough. Ignore unrelated examples or "
            "problem statements. Select up to 4 passage IDs, most useful first. "
            "Use only IDs shown in the candidates. Return only a valid JSON array "
            'such as ["C2", "C5"]. If none directly support the question, return [].'
        ),
        (
            "human",
            f"Original user question: {query}\n\n"
            f"Context-resolved search query: {english_query}\n\n"
            "Rank the candidates using the context-resolved search query. "
            "Use the original question to preserve the user's intent.\n\n"
            f"Candidate passages:\n{candidate_text}"
        )
    ])

    # Parse the candidate IDs returned by the reranker.
    try:
        ranked_ids = json.loads(ranking_response.content)
    except (json.JSONDecodeError, TypeError):
        return "NO_RELEVANT_PASSAGES_FOUND"

    # Reject malformed reranker output.
    if not isinstance(ranked_ids, list):
        return "NO_RELEVANT_PASSAGES_FOUND"

    # Convert the ranked candidate IDs back into their document and score pairs.
    relevant_results = []
    seen_ids = set()

    for candidate_id in ranked_ids:
        # Ignore unknown or repeated IDs.
        if candidate_id in candidate_map and candidate_id not in seen_ids:
            relevant_results.append(candidate_map[candidate_id])
            seen_ids.add(candidate_id)

        # Use no more than four passages in the final answer context.
        if len(relevant_results) == 4:
            break

    # Stop if the reranker did not select any usable passages.
    if not relevant_results:
        return "NO_RELEVANT_PASSAGES_FOUND"

    # Attach temporary source IDs and printed book page numbers to the selected passages.
    return "\n\n".join(
        f"[Source S{index} | Book page {doc.metadata.get('page') - 17} "
        f"| relevance {score:.2f}]\n{doc.page_content}"
        for index, (doc, score) in enumerate(relevant_results, start=1)
    )

# Adding functionality for the calculations.
# Define the constants and mathematical functions allowed by the safe calculator.
PHYSICS_CONSTANTS = {
    "pi": math.pi,
    "epsilon_0": 8.8541878128e-12,
    "mu_0": 1.25663706127e-6,
    "k_e": 8.9875517923e9,
    "c": 299792458.0,
}

# Limit calculator function calls to this allowlist.
MATH_FUNCTIONS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "abs": abs,
}


# Recursively evaluate only the arithmetic operations and functions in the allowlists above.
def evaluate_math(node):
    # Evaluate the expression's root node.
    if isinstance(node, ast.Expression):
        return evaluate_math(node.body)

    # Accept numeric literals.
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = float(node.value)

    # Accept only named physical constants from PHYSICS_CONSTANTS.
    elif isinstance(node, ast.Name) and node.id in PHYSICS_CONSTANTS:
        value = PHYSICS_CONSTANTS[node.id]

    # Support positive and negative values.
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = evaluate_math(node.operand)
        value = operand if isinstance(node.op, ast.UAdd) else -operand

    # Evaluate supported binary arithmetic operations.
    elif isinstance(node, ast.BinOp):
        left = evaluate_math(node.left)
        right = evaluate_math(node.right)

        if isinstance(node.op, ast.Add):
            value = left + right
        elif isinstance(node.op, ast.Sub):
            value = left - right
        elif isinstance(node.op, ast.Mult):
            value = left * right
        elif isinstance(node.op, ast.Div):
            value = left / right
        elif isinstance(node.op, ast.Pow):
            # Limit the exponent to prevent excessively large calculations.
            if abs(right) > 100:
                raise ValueError("Exponent is outside the allowed range.")
            value = left ** right
        else:
            # Reject every arithmetic operator that is not explicitly supported.
            raise ValueError("That operator is not allowed.")

    # Evaluate only approved math functions and reject keyword arguments.
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in MATH_FUNCTIONS
        and not node.keywords
    ):
        arguments = [evaluate_math(arg) for arg in node.args]
        value = MATH_FUNCTIONS[node.func.id](*arguments)

    else:
        # Reject names, calls, or syntax that are not on the allowlists.
        raise ValueError("Expression contains an unsupported operation.")

    # Ensure that each intermediate result is a real number.
    if isinstance(value, complex) or not isinstance(value, (int, float)):
        raise ValueError("The result must be a real number.")

    # Reject infinite or NaN results.
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("The result is outside the supported numeric range.")

    return value


@tool
# Calculating tool
def calculate_expression(expression: str) -> str:
    """Evaluate a numeric expression using +, -, *, /, **, parentheses,
    sqrt, sin, cos, tan, log, log10, exp, abs, and constants:
    pi, epsilon_0, mu_0, k_e, c. Trigonometric inputs are in radians.
    Example: k_e * 2e-6 / 0.5**2
    """
    try:
        # Limit the expression length before parsing it.
        if len(expression) > 256:
            return "Calculation error: expression is too long."

        # Accept caret notation by converting it to Python's exponent operator.
        expression = expression.replace("^", "**")

        # Parse the expression into an AST instead of executing it with eval.
        parsed_expression = ast.parse(expression, mode="eval")
        result = evaluate_math(parsed_expression)

        # Return the normalized expression and calculated result.
        return f"{expression} = {result:.12g}"

    # Convert invalid syntax and arithmetic errors into a readable tool response.
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError) as error:
        return f"Calculation error: {error}"


# Bind the calculator tool and require the model to call it when requesting a calculation.
calculator_model = llm.bind_tools(
    [calculate_expression],
    tool_choice=calculate_expression.name
)

# Setting the System Prompt
# Define the assistant's subject boundaries, language, equation formatting, and calculator rules.
system_prompt = (
    "You are a helpful assistant for Griffiths Electrodynamics. "
    "For questions about the book, base your answer only on the retrieved passages. "
    "If the passages do not provide enough information, say so clearly; do not fill gaps "
    "with general knowledge. If the question is unrelated to Griffiths Electrodynamics, "
    "politely say that you can only help with topics related to this book. "
    "Reply in the same language as the user's question. Use Turkish terminology by "
    "default when answering in Turkish. "
    "Personal or conversational replies do not need book citations. "
    "Write equations in terminal-friendly plain text or Unicode. Do not use LaTeX commands, "
    "math delimiters, or Markdown math blocks. For example: div E = rho / epsilon_0 "
    "or ∇·E = ρ/ε₀. "
    "When using the calculator tool, use only ASCII syntax: explicit multiplication with *, "
    "exponents with **, and constants named pi, epsilon_0, mu_0, k_e, or c. "
    "Do not use implicit multiplication, Greek symbols, superscripts, or LaTeX in calculator "
    "expressions. "
    "Use headings and labels in the same language as your answer. "
)

# Creating an Agent
# Create the persistent conversation agent with its SQLite checkpoint store.
with SqliteSaver.from_conn_string("griffiths_memory.sqlite") as checkpointer:
    agent = create_agent(
        model=llm,
        tools=[],
        system_prompt=system_prompt,
        checkpointer=checkpointer
    )

    # Set the active conversation thread and the config used to load its saved state.
    thread_id = "griffiths-formula-test"
    config = {"configurable": {"thread_id": thread_id}}

    # Display the command-line welcome banner and basic instructions.
    print("Griffiths Electrodynamics Agent")
    print("Where should we start today?")
    print("Type 'exit' to quit.")

    # Add the loop to keep the conversation.
    while True:
        # Read a question or command from the terminal.
        question = input("\nYou: ").strip()

        # Exit the conversation
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        # Start a new conversation.
        if question.lower() == "/new":
            # Generate a unique ID so this conversation has separate memory.
            thread_id = str(uuid4())
            config = {"configurable": {"thread_id": thread_id}}
            print(f"New conversation started. Thread ID: {thread_id}")
            continue

        # Use the existed conversation with its thread_id
        if question.lower().startswith("/use "):
            # Read the requested thread ID and load its saved checkpoint.
            thread_id = question.split(maxsplit=1)[1].strip()
            config = {"configurable": {"thread_id": thread_id}}
            print(f"Switched to conversation: {thread_id}")
            continue

        # See the current conversation's id.
        if question.lower() == "/thread":
            print(f"Current conversation thread ID: {thread_id}")
            continue

        # See all the commands agent has.
        if question.lower() == "/help":
            print("List the available conversation commands.")
            print("  /new                 Start a new conversation")
            print("  /use <thread_id>     Resume a saved conversation")
            print("  exit                 Quit the assistant")
            continue

        # Ignore empty input rather than sending it to retrieval or the model.
        if not question:
            continue

        # Sending the recent chat history to the agent and forcing the agent to use search_griffiths tool through the code.
        retrieval_history = get_recent_retrieval_history(agent, config)

        # Retrieve and rerank relevant book passages before generating the answer.
        book_context = search_griffiths.invoke({
            "query": question,
            "history": retrieval_history
        })

        # Stop here if search returned no usable text.
        if not isinstance(book_context, str) or not book_context.strip():
            print("\nAssistant: Arama yeterli sonuç bulamadı.")
            continue

        # Stop here if the retriever and reranker found no supporting passages.
        if book_context == "NO_RELEVANT_PASSAGES_FOUND":
            print("\nAssistant: Griffiths kitabında yeterince ilgili bir bölüm bulamadım.")
            continue

        # Define common terms that signal the user is requesting a calculation.
        calculation_cues = (
            "calculate", "compute", "solve", "how much", "magnitude",
            "hesapla", "hesaplay", "kaç", "değerini bul"
        )

        # Initialize the result so non-calculation questions do not access an undefined value.
        calculation_result = None

        # Run the calculator model only when the question contains a calculation cue.
        if any(cue in question.lower() for cue in calculation_cues):
            calculator_request = calculator_model.invoke([
                (
                    "system",
                    "Use only the retrieved book passages and values in the question. "
                    "Create one supported arithmetic expression and call the calculator."
                ),
                (
                    "human",
                    f"Question: {question}\n\nBook passages:\n{book_context}"
                )
            ])

            # Verifying the Calculator
            print(
                "[Calculator expression]",
                calculator_request.tool_calls[0]["args"]["expression"]
            )

            # Execute the expression selected by the calculator model.
            calculation_result = calculate_expression.invoke(
                calculator_request.tool_calls[0]["args"]
            )

        # Provide the original question and retrieved passages to the answering agent.
        question_with_context = (
            f"User question: {question}\n\n"
            "Base your answer only on the retrieved passages. Do not write page numbers or "
            "source IDs; the application will append verified source pages after your answer. "
            "If the passages do not support the answer, say so clearly.\n\n"
            "Retrieved passages from Griffiths:\n"
            f"{book_context}"
        )

        # Add the verified arithmetic result when the question required a calculation.
        if calculation_result:
            question_with_context += (
                f"\n\nVerified calculator result:\n{calculation_result}"
            )

        # Do not ask the agent to answer if the calculator returned an error.
        if calculation_result is not None and calculation_result.startswith("Calculation error:"):
            print(f"\nAssistant: Calculator couldn't evaluate the expression. {calculation_result}")
            continue

        # Generate the response while preserving the current thread's saved conversation state.
        result = agent.invoke(
            {"messages": [{"role": "user", "content": question_with_context}]},
            config=config
        )
        answer_text = result["messages"][-1].content

        # Extract the printed book page numbers from the selected source passages.
        source_pages = list(dict.fromkeys(
            re.findall(
                r"\[Source S\d+ \| Book page (\d+)",
                book_context,
                flags=re.IGNORECASE
            )
        ))

        # Stop if the selected passages do not provide a page number to cite.
        if not source_pages:
            print("\nAssistant: Arama sonuçlarından kaynak sayfaları doğrulanamadı.")
            continue

        # Remove any page/source citations the model may still have generated.
        answer_text = re.sub(
            r"\s*\[(?:S\d+|Book page \d+|PDF page \d+)\]",
            "",
            answer_text,
            flags=re.IGNORECASE
        ).strip()

        # Append page references directly from the retrieved source metadata.
        sources = ", ".join(f"[Book page {page}]" for page in source_pages)
        answer_text += f"\n\nSources: {sources}"

        # Display the final answer and its automatically verified source pages.
        print(f"\nAssistant: {answer_text}")
