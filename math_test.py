import ast
import operator
import re
import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_groq import ChatGroq

load_dotenv()

st.title("Text to Math Problem Solver (Groq)")

groq_api = st.sidebar.text_input("Please enter your Groq API Key:", type="password")

if not groq_api:
    st.info("Please enter your Groq API Key in the sidebar.")
    st.stop()

model = ChatGroq(model="openai/gpt-oss-120b", groq_api_key=groq_api)
wiki_wrapper = WikipediaAPIWrapper()

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_ast(node.operand))
    
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    
    raise ValueError("Unsupported math expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression like '(17 * 23) + (144 / 12)' or '19 + 5'."""
    expr = expression.strip().replace("^", "**")
    expr = re.sub(r"[^0-9+\-*/().%\s]", "", expr)
    tree = ast.parse(expr, mode="eval")
    return str(_eval_ast(tree))


@tool
def wikipedia(query: str) -> str:
    """Search Wikipedia for background facts, constants, or definitions."""
    return wiki_wrapper.run(query)


agent = create_agent(
    model=model,
    tools=[calculator, wikipedia],
    system_prompt=(
        "You are a math and reasoning assistant. Solve problems step by step "
        "in clear bullet points. Use calculator for arithmetic and wikipedia "
        "for factual constants or definitions."
    ),
)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Ask me a math or word problem."}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

question = st.text_area("Please ask your question:")

if st.button("Find My Answer"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        st.chat_message("user").write(question)

        with st.spinner("Generating response..."):
            result = agent.invoke(
                {"messages": [{"role": "user", "content": question}]}
            )
            response = result["messages"][-1].content

        st.session_state.messages.append({"role": "assistant", "content": response})
        st.chat_message("assistant").write(response)