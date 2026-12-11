
import os

import httpx
import streamlit as st
from dotenv import load_dotenv


load_dotenv()

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


st.set_page_config(
    page_title="Documentation Assistant",
    layout="centered",
)

st.title("Documentation Assistant")

st.caption(
    "Ask questions and get documentation-grounded answers."
)


# Initialize conversation history

if "messages" not in st.session_state:
    st.session_state.messages = []


def display_answer(result: dict):
    """Display API response and source references."""

    if result.get("refused", False):

        st.warning("Question refused")
        st.write(result["answer"])

    else:

        st.markdown(result["answer"])

    sources = result.get("sources", [])

    if sources:

        with st.expander("Source References"):

            for index, source in enumerate(
                sources,
                start=1,
            ):

                url = source["url"]
                anchor = source.get("anchor", "")

                if anchor:

                    url = (
                        url.split("#")[0]
                        + "#"
                        + anchor.lstrip("#")
                    )

                st.markdown(
                    f"{index}. [{source['title']}]({url})"
                )

                st.caption(
                    f"Section: {source['heading']}"
                )


# Display previous conversation

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.markdown(message["content"])

        elif message.get("error"):

            st.error(message["content"])

        else:

            display_answer(message["content"])


# Chat input

question = st.chat_input(
    "Ask a question...",
    max_chars=2000,
)


if question and question.strip():

    question = question.strip()

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        error_message = None

        try:

            with st.spinner("Generating answer..."):

                response = httpx.post(
                    f"{API_URL}/ask",
                    json={"question": question},
                    timeout=300,
                )

                response.raise_for_status()

                result = response.json()

            display_answer(result)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result,
                }
            )

        except httpx.TimeoutException:

            error_message = (
                "Request timed out. Please try again."
            )

        except httpx.ConnectError:

            error_message = (
                "Unable to connect to the backend API."
            )

        except httpx.HTTPStatusError as exc:

            error_message = (
                f"API request failed: "
                f"HTTP {exc.response.status_code}."
            )

        except (httpx.HTTPError, ValueError, KeyError):

            error_message = (
                "Unable to process the API response."
            )

        if error_message:

            st.error(error_message)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_message,
                    "error": True,
                }
            )
