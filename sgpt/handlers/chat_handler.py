import json
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional

import tiktoken
import typer
from datetime import datetime
from click import BadParameter, UsageError
from rich.console import Console
from rich.markdown import Markdown

from ..config import cfg
from ..role import DefaultRoles, SystemRole
from ..utils import option_callback
from .handler import Handler

DEBUGING = True
CHAT_CACHE_LENGTH = int(cfg.get("CHAT_CACHE_LENGTH"))
CHAT_CACHE_PATH = Path(cfg.get("CHAT_CACHE_PATH"))


class ChatSession:
    """
    This class is used as a decorator for OpenAI chat API requests.
    The ChatSession class caches chat messages and keeps track of the
    conversation history. It is designed to store cached messages
    in a specified directory and in JSON format.
    """

    def __init__(self, length: int, storage_path: Path, token_limit: int):
        """
        Initialize the ChatSession decorator.

        :param length: Integer, maximum number of cached messages to keep.
        """
        self.length = length
        self.storage_path = storage_path
        self.token_limit = token_limit
        self.storage_path.mkdir(parents=True, exist_ok=True)

    def __call__(self, func: Callable[..., Any]) -> Callable[..., Any]:
        """
        The Cache decorator.

        :param func: The chat function to cache.
        :return: Wrapped function with chat caching.
        """

        def wrapper(*args: Any, **kwargs: Any) -> Generator[str, None, None]:
            chat_id = kwargs.pop("chat_id", None)
            if not kwargs.get("messages"):
                return
            if not chat_id:
                yield from func(*args, **kwargs)
                return
            # Limit it!
            self._limit_tokens(chat_id, self.token_limit)
            previous_messages = self._read(chat_id)
            for message in kwargs["messages"]:
                previous_messages.append(message)
            kwargs["messages"] = previous_messages
            response_text = ""
            for word in func(*args, **kwargs):
                response_text += word
                yield word
            previous_messages.append({"role": "assistant", "content": response_text})
            self._write(kwargs["messages"], chat_id)

        return wrapper

    def _read(self, chat_id: str) -> List[Dict[str, str]]:
        file_path = self.storage_path / chat_id
        if not file_path.exists():
            return []
        parsed_cache = json.loads(file_path.read_text())
        return parsed_cache if isinstance(parsed_cache, list) else []

    def _write(self, messages: List[Dict[str, str]], chat_id: str) -> None:
        file_path = self.storage_path / chat_id
        # NOTE: messages may include tool calls/responses.
        # Sanitize before persisting to avoid invalid tool-message sequences such as:
        #   - role="tool" without a preceding assistant message that contains tool_calls.
        # OpenAI rejects such histories with:
        #   "messages with role 'tool' must be a response to a preceding message with 'tool_calls'"
        messages = self._sanitize_tool_protocol(messages)
        with file_path.open("w") as f:
            json.dump(messages, f)

    def _sanitize_tool_protocol(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Drop orphan tool messages so cached history always remains OpenAI-tool-protocol-valid.

        A tool message (role=='tool') must directly follow an assistant message with tool_calls,
        and its tool_call_id must match one of those tool_calls.

        We only DROP invalid tool messages (and leave the rest untouched) to avoid corrupting
        long-lived chats.
        """
        sanitized: List[Dict[str, Any]] = []
        last_tool_call_ids: set[str] = set()

        for m in messages:
            role = m.get("role")

            if role == "assistant":
                sanitized.append(m)
                # Find all tool call IDs, and save for the "role" check below:
                last_tool_call_ids = set()
                tool_calls = m.get("tool_calls") or []
                if isinstance(tool_calls, list):
                    for tc in tool_calls:
                        if isinstance(tc, dict):
                            tc_id = tc.get("id")
                            if isinstance(tc_id, str) and tc_id:
                                last_tool_call_ids.add(tc_id)
                continue

            if role == "tool":
                tc_id = m.get("tool_call_id")
                if isinstance(tc_id, str) and tc_id and tc_id in last_tool_call_ids:
                    # all good, the id matches with previous search
                    sanitized.append(m)
                # else: drop orphan/invalid tool message
                continue

            # Default: keep message
            sanitized.append(m)

        return sanitized

    def _limit_tokens(self, chat_id, token_limit):
        # First: prune older tool outputs (developer role) to reduce context size.
        # Keep tool outputs only for the most recent N user questions.
        self._prune_old_tool_outputs(chat_id, keep_last_questions=10)
        while True:
            current_token_estimate = self._count_tokens(chat_id)
            if current_token_estimate > token_limit:
                messages = self._read(chat_id)
                if len(messages) < (1 + 2):
                    break
                # Remove 2nd and 3rd message (oldest question and answer)
                truncated_messages = messages[:1] + messages[3:]
                self._write(truncated_messages, chat_id)
            else:
                break

    def _prune_old_tool_outputs(self, chat_id: str, keep_last_questions: int = 30, max_tool_chars: int = 1200) -> None:
        """Reduce size of older tool outputs without breaking tool-call protocol.

        IMPORTANT:
          If we delete a tool message that answers an assistant `tool_calls`, the
          OpenAI API will reject the conversation history.

        Strategy:
          - Keep the tool message (including `tool_call_id`) to satisfy protocol.
          - Truncate its `content` for older parts of the chat.

        This does *not* delete user/assistant messages.
        """
        messages = self._read(chat_id)
        if not messages:
            return

        # Find indices of user messages (questions)
        user_indices = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        if len(user_indices) <= keep_last_questions:
            return

        # Determine cutoff index: keep tool outputs from this point onward
        cutoff_user_idx = user_indices[-keep_last_questions]
        cutoff = cutoff_user_idx

        changed = False
        new_messages = []
        for i, m in enumerate(messages):
            if i < cutoff and m.get("role") in ("tool", "developer"):
                # Keep the message, but truncate content to control token growth.
                if isinstance(m.get("content"), str) and len(m["content"]) > max_tool_chars:
                    mm = dict(m)
                    mm["content"] = (
                        mm["content"][:max_tool_chars]
                        + f"\n\n[truncated tool output: kept first {max_tool_chars} chars]\n"
                    )
                    new_messages.append(mm)
                    changed = True
                    continue
                # content already small or non-string
                new_messages.append(m)
                continue
            new_messages.append(m)

        if changed:
            self._write(new_messages, chat_id)

    def _count_tokens(self, chat_id: str) -> int:
        file_path = self.storage_path / chat_id
        if not file_path.exists():
            return 0
        parsed_cache = json.loads(file_path.read_text())
        messages = [
            m.get("content")
            for m in parsed_cache
            if isinstance(m.get("content"), str) and m.get("content")
        ]
        text_to_encode = " ".join(messages)

        # tokenizer = tiktoken.encoding_for_model("gpt-5")
        tokenizer = tiktoken.get_encoding("o200k_base")
        # tokenizer = tiktoken.get_encoding("gpt-5")

        token_count = len(tokenizer.encode(text_to_encode))

        # Log the details to a file
        if DEBUGING:
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            questions_cnt = sum(1 for m in parsed_cache if m.get("role") == "user")
            assistant_cnt = sum(1 for m in parsed_cache if m.get("role") == "assistant")
            # developer_cnt = sum(1 for m in parsed_cache if m.get("role") == "developer")
            tools_cnt = sum(1 for m in parsed_cache if m.get("role") in ("tool", "developer"))
            log_message = (
                f"{current_time}: "
                f"tokens {token_count} "
                f"questions {questions_cnt} | "
                f"answers {assistant_cnt} "
                f"tools {tools_cnt} "
                f"total {len(messages)} "
                "\n"
            )

            log_file_path = self.storage_path / f"{chat_id}_log.txt"
            with open(log_file_path, "a") as log_file:
                log_file.write(log_message)

        return token_count

    def invalidate(self, chat_id: str) -> None:
        file_path = self.storage_path / chat_id
        file_path.unlink(missing_ok=True)

    def get_messages(self, chat_id: str) -> List[str]:
        messages = self._read(chat_id)
        return [f"{message['role']}: {message['content']}" for message in messages]

    def exists(self, chat_id: Optional[str]) -> bool:
        return bool(chat_id and bool(self._read(chat_id)))

    def list(self) -> List[Path]:
        # Get all files in the folder.
        files = self.storage_path.glob("*")
        # Sort files by last modification time in ascending order.
        return sorted(files, key=lambda f: f.stat().st_mtime)


class ChatHandler(Handler):

    def __init__(
        self, chat_id: str, role: SystemRole, markdown: bool, token_limit: int
    ) -> None:
        super().__init__(role, markdown)
        self.chat_id = chat_id
        self.role = role
        self.chat_session = ChatSession(CHAT_CACHE_LENGTH, CHAT_CACHE_PATH, token_limit)

        # Apply the decorator to the instance method
        self.get_completion = self.chat_session(self.get_completion)

        if chat_id == "temp":
            # If the chat id is "temp", we don't want to save the chat session.
            self.chat_session.invalidate(chat_id)

        self.validate()

    @property
    def initiated(self) -> bool:
        return self.chat_session.exists(self.chat_id)

    @property
    def is_same_role(self) -> bool:
        # TODO: Should be optimized for REPL mode.
        return self.role.same_role(self.initial_message(self.chat_id))

    def initial_message(self, chat_id: str) -> str:
        chat_history = self.chat_session.get_messages(chat_id)
        return chat_history[0] if chat_history else ""

    def validate(self) -> None:
        if self.initiated:
            chat_role_name = self.role.get_role_name(self.initial_message(self.chat_id))
            if not chat_role_name:
                raise BadParameter(f'Could not determine chat role of "{self.chat_id}"')
            if self.role.name == DefaultRoles.DEFAULT.value:
                # If user didn't pass chat mode, we will use the one that was used to initiate the chat.
                self.role = SystemRole.get(chat_role_name)
            else:
                if not self.is_same_role:
                    raise UsageError(
                        f'Cant change chat role to "{self.role.name}" '
                        f'since it was initiated as "{chat_role_name}" chat.'
                    )

    def make_messages(self, prompt: str) -> List[Dict[str, str]]:
        messages = []
        if not self.initiated:
            messages.append({"role": "system", "content": self.role.role})
        messages.append({"role": "user", "content": prompt})
        return messages

    def get_completion(self, **kwargs: Any) -> Generator[str, None, None]:
        yield from super().get_completion(**kwargs)

    def handle(self, **kwargs: Any) -> str:  # type: ignore[override]
        return super().handle(**kwargs, chat_id=self.chat_id)


class ChatHistory:
    """
    Lightweight utilities for listing chats and showing their content.
    Fully static – no instance of ChatHandler required.
    """

    _session = ChatSession(
        CHAT_CACHE_LENGTH,
        CHAT_CACHE_PATH,
        token_limit=1000,  # irrelevant here
    )

    @classmethod
    def list_ids(cls) -> None:
        for chat_id in cls._session.list():
            typer.echo(chat_id)

    @classmethod
    def show_messages(
        cls,
        chat_id: str,
        markdown: bool,
        qa_pairs_number: int | None = None,
        questions_only: bool = False,
    ) -> None:
        """
        Show the chat history grouped as **Question / Answer-block**.

        • Every line that starts with ``user:`` is a *question*.
        • All subsequent lines (assistant / developer / …) until the next
        ``user:`` belong to the *answer* of that question.
        """

        color = cfg.get("DEFAULT_COLOR")
        theme = cfg.get("CODE_THEME")
        msgs: list[str] = cls._session.get_messages(chat_id)

        # ── build Question → Answer list ──────────────────────────
        groups: list[tuple[str, list[str]]] = []  # [(question, [answer lines]), …]
        current_q: str | None = None
        current_ans: list[str] = []

        for m in msgs:
            if m.startswith("user:"):
                # flush previous group
                if current_q is not None:
                    groups.append((current_q, current_ans))
                # start new group
                current_q = m
                current_ans = []
            else:
                # append to current answer block
                if current_q is not None:  # ignore stray system lines before first user
                    current_ans.append(m)

        # add last Q/A pair, if any
        if current_q is not None:
            groups.append((current_q, current_ans))

        total_questions = len(groups)

        # optional trimming to last N questions
        if qa_pairs_number is not None:
            groups = groups[-qa_pairs_number:]

        start_no = total_questions - len(groups) + 1

        # ── pretty-print ──────────────────────────────────────────
        for idx, (question, answer_lines) in enumerate(groups):
            q_no = start_no + idx
            typer.echo(f"\n────────── [ {q_no} ] ──────────")
            typer.secho(question, fg=color)

            if questions_only:
                continue   # <--- skip printing answers

            answer_text = "\n".join(answer_lines) or "<no answer yet>"

            if markdown:
                Console().print(Markdown(answer_text, code_theme=theme))
            else:
                typer.secho(answer_text, fg="green")

        typer.echo()  # final newline
