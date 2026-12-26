import pandas as pd
import pytest

from src.api import main as api_main
from src.api.schemas import QuestionRequest, UserPublic
from src.config.configuration import ConfigurationManager
from src.utils import get_db_connection

TEST_USERNAME = "test-question-integration-user"
TEST_TITLE = "test-question-contract"
TEST_QUESTION = ('Highlight the parts (if any) of this contract related to "Governing Law" '
                 'that should be reviewed by a lawyer. Details: Which state law governs the contract?')


def _postgres_reachable() -> bool:
    try:
        conn = get_db_connection(ConfigurationManager().get_api_config())
        conn.close()
        return True
    except Exception:
        return False


needs_postgres = pytest.mark.skipif(
    not _postgres_reachable(), reason="Postgres not reachable at configured host/port"
)


# fake agent, so no Qdrant, Ollama or Anthropic API is needed
class FakeRetriever:
    def __init__(self, titles: list[str]):
        self.chunks_df = pd.DataFrame({"title": titles})


class FakeAgent:
    def __init__(self, titles: list[str] | None = None):
        self.retriever = FakeRetriever(titles or [])
        self.calls = []

    def answer(self, question: str, title: str) -> dict:
        self.calls.append((question, title))
        return {"answer": "agent answer", "contexts": ["chunk A", "chunk B"], "fallback": False,
                "fallback_reason": None, "turns": 2, "searches": [{"category": "Governing Law"}], "cost_usd": 0.01}


@pytest.fixture
def api_config():
    return ConfigurationManager().get_api_config()


@pytest.fixture
def test_user(api_config):
    conn = get_db_connection(api_config)
    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id SERIAL PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS qa_history (
                    id SERIAL PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id),
                    timestamp TIMESTAMPTZ NOT NULL,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    contexts JSONB NOT NULL
                )
            """)
            cur.execute("INSERT INTO users (username, password_hash, role) VALUES (%s, 'irrelevant', 'user') RETURNING id",
                        (TEST_USERNAME,))
            user_id = cur.fetchone()[0]
        conn.commit()
    finally:
        conn.close()

    yield UserPublic(id=user_id, username=TEST_USERNAME, role="user")

    conn = get_db_connection(api_config)
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM qa_history WHERE user_id = %s", (user_id,))
            cur.execute("DELETE FROM users WHERE id = %s", (user_id,))
        conn.commit()
    finally:
        conn.close()


def test_contracts_are_listed_from_the_agent_retriever():
    api_main.app.state.agent = FakeAgent(titles=["b-contract", "a-contract", "b-contract"])

    assert api_main.list_contracts(user=UserPublic(id=1, username="any", role="user")) == ["a-contract", "b-contract"]


@needs_postgres
def test_question_is_answered_by_the_agent_and_saved_to_history(api_config, test_user):
    agent = FakeAgent()
    api_main.app.state.agent = agent
    api_main.app.state.api_config = api_config

    response = api_main.ask_question(TEST_TITLE, QuestionRequest(question=TEST_QUESTION), user=test_user)

    assert agent.calls == [(TEST_QUESTION, TEST_TITLE)]
    assert response.answer == "agent answer"
    assert response.contexts == ["chunk A", "chunk B"]

    conn = get_db_connection(api_config)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT title, category, answer, contexts FROM qa_history WHERE user_id = %s", (test_user.id,))
            rows = cur.fetchall()
    finally:
        conn.close()
    assert rows == [(TEST_TITLE, "Governing Law", "agent answer", ["chunk A", "chunk B"])]
