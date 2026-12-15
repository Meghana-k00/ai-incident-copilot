"""Reusable Ollama client for structured agent generation."""

import json
import logging
import time
import urllib.error
import urllib.request

from typing import Callable, TypeVar

from pydantic import BaseModel, ValidationError
from src.execution_budget import bounded_timeout, remaining_budget


logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMClientError(RuntimeError):
    """Base exception for LLM client failures."""


class LLMConnectionError(LLMClientError):
    """Ollama connection or availability failure."""


class LLMResponseError(LLMClientError):
    """Invalid or unexpected model response."""

class LLMContextBudgetError(LLMClientError):
    """Prompt exceeds the available context budget."""

class LLMAdmissionError(LLMClientError):
    """Inference rejected by the admission policy."""

    def __init__(
        self,
        message: str,
        *,
        reason: str | None = None,
        resource_failure: str | None = None,
    ) -> None:

        if reason is not None and (
            type(reason) is not str
            or not reason.strip()
        ):
            raise ValueError("Invalid admission reason.")

        if resource_failure is not None and (
            type(resource_failure) is not str
            or not resource_failure.strip()
        ):
            raise ValueError("Invalid resource failure reason.")

        if resource_failure is not None and reason not in {
            "resource_constraint",
            "model_identity_mismatch",
        }:
            raise ValueError(
                "Resource failure requires a compatible admission reason."
            )

        super().__init__(message)

        self._reason = reason
        self._resource_failure = resource_failure

    @property
    def reason(self) -> str | None:
        """Return the structured admission reason."""
        return self._reason

    @property
    def resource_failure(self) -> str | None:
        """Return the detailed resource failure classification."""
        return self._resource_failure

class OllamaClient:
    """Generate validated structured responses using Ollama."""

    def __init__(
        self,
        model: str = "qwen2.5:3b",
        base_url: str = "http://localhost:11434",
        timeout: int = 120,
        max_retries: int = 1,
        num_predict: int = 768,
        num_ctx: int = 8192,
        *,
        admission_guard: Callable[[str], None] | None = None,
    ):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Model name cannot be empty.")

        if type(timeout) is not int or timeout <= 0:
            raise ValueError(
                "Timeout must be a positive integer."
            )

        if (
            type(max_retries) is not int
            or not 0 <= max_retries <= 2
        ):
            raise ValueError(
                "max_retries must be between 0 and 2."
            )

        if (
            type(num_predict) is not int
            or num_predict <= 0
        ):
            raise ValueError(
                "num_predict must be a positive integer."
            )
        if (
            type(num_ctx) is not int
            or not 2048 <= num_ctx <= 32768
        ):
            raise ValueError(
                "num_ctx must be an integer between "
                "2048 and 32768."
            )

        if num_predict >= num_ctx:
            raise ValueError(
                "num_predict must be smaller than num_ctx."
            )
        if (
            admission_guard is not None
            and not callable(admission_guard)
        ):
            raise TypeError("Invalid inference admission guard.")

        self._admission_guard = admission_guard
        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.num_predict = num_predict
        self.num_ctx = num_ctx

    @property
    def admission_guard(self) -> Callable[[str], None] | None:
        """Expose the configured admission guard."""
        return self._admission_guard

    @staticmethod
    def estimate_input_tokens(prompt: str) -> int:
        """Return a conservative UTF-8 byte-based estimate.

        This is not an exact tokenizer count. It favors
        context safety over maximum context utilization.
        """

        if not isinstance(prompt, str):
            raise ValueError("Prompt must be a string.")

        return len(prompt.encode("utf-8"))

    def available_input_tokens(self) -> int:
        """Calculate the estimated input token allowance."""

        safety_margin = 512

        return max(
            0,
            self.num_ctx
            - self.num_predict
            - safety_margin,
        )

    def validate_context_budget(self, prompt: str) -> None:
        """Reject prompts exceeding the estimated input budget."""

        estimated_tokens = self.estimate_input_tokens(
            prompt
        )

        available_tokens = self.available_input_tokens()

        if estimated_tokens > available_tokens:
            raise LLMContextBudgetError(
                "Prompt exceeds the available context budget. "
                f"Estimated input tokens: {estimated_tokens}. "
                f"Available input tokens: {available_tokens}."
            )

    def _request(
        self,
        prompt: str,
        response_schema: type[T],
    ) -> dict:
        """Send a structured generation request to Ollama."""

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": response_schema.model_json_schema(),
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_predict": self.num_predict,
                "num_ctx": self.num_ctx,
            },
        }

        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json"
            },
            method="POST",
        )

        open_request = urllib.request.urlopen

        if self.admission_guard is not None:
            if self.base_url != "http://localhost:11434":
                raise LLMAdmissionError(
                    "Guarded inference requires the local endpoint."
                )

            class RejectRedirects(urllib.request.HTTPRedirectHandler):
                def redirect_request(
                    self, req, fp, code, msg, headers, newurl,
                ):
                    raise LLMAdmissionError(
                        "Guarded inference redirects are prohibited."
                    )

            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}),
                RejectRedirects(),
            )
            open_request = opener.open

            self.validate_context_budget(prompt)
            remaining_budget()
            self.admission_guard(prompt)
            remaining_budget()

            if (
                request.full_url
                != "http://localhost:11434/api/generate"
                or self.base_url != "http://localhost:11434"
                or payload["model"] != self.model
                or payload["options"]["num_ctx"] != self.num_ctx
                or payload["options"]["num_predict"]
                != self.num_predict
                or request.data
                != json.dumps(payload).encode("utf-8")
            ):
                logger.warning(
                    "Guarded inference rejected | "
                    "reason=request_configuration_changed"
                )

                raise LLMAdmissionError(
                    "Guarded request configuration changed."
                )

        try:
            with open_request(
                request,
                timeout=bounded_timeout(self.timeout),
            ) as response:
                result = json.loads(
                    response.read().decode("utf-8")
                )

            remaining_budget()

        except urllib.error.HTTPError as exc:
            raise LLMConnectionError(
                f"Ollama returned HTTP error {exc.code}."
            ) from exc

        except TimeoutError as exc:
            if remaining_budget() is not None:
                raise TimeoutError(
                    "Ollama generation timed out"
                ) from None

            raise LLMConnectionError(
                "Could not complete the Ollama request."
            ) from exc

        except urllib.error.URLError as exc:
            if (
                isinstance(exc.reason, TimeoutError)
                and remaining_budget() is not None
            ):
                raise TimeoutError(
                    "Ollama generation timed out"
                ) from None

            raise LLMConnectionError(
                "Could not complete the Ollama request."
            ) from exc

        except (
            json.JSONDecodeError,
            UnicodeDecodeError,
        ) as exc:
            raise LLMResponseError(
                "Ollama returned an invalid API response."
            ) from exc

        if not isinstance(result, dict):
            raise LLMResponseError(
                "Unexpected Ollama response format."
            )

        if result.get("error"):
            raise LLMResponseError(
                "Ollama reported a generation error."
            )

        if result.get("done") is not True:
            raise LLMResponseError(
                "Ollama generation did not complete."
            )

        if result.get("done_reason") == "length":
            error = LLMResponseError(
                "Ollama output reached the generation limit."
            )

            error.generation_metadata = {
                field: result.get(field)
                for field in (
                    "prompt_eval_count",
                    "eval_count",
                    "total_duration",
                    "load_duration",
                    "prompt_eval_duration",
                    "eval_duration",
                    "done_reason",
                )
            }

            raise error

        remaining_budget()

        return result



    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        agent_name: str = "unknown",
        request_id: str | None = None,
    ) -> T:
        """Generate and validate an agent response."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if (
            not isinstance(response_schema, type)
            or not issubclass(response_schema, BaseModel)
        ):
            raise ValueError(
                "Response schema must be a Pydantic model."
            )

        self.validate_context_budget(prompt)

        total_attempts = self.max_retries + 1

        for attempt in range(1, total_attempts + 1):

            remaining_budget()

            start_time = time.perf_counter()

            logger.info(
                "Agent generation started | "
                "agent=%s | request_id=%s | "
                "model=%s | attempt=%d",
                agent_name,
                request_id or "not_available",
                self.model,
                attempt,
            )

            try:
                result = self._request(
                    prompt,
                    response_schema,
                )

                remaining_budget()

                answer = result.get("response")

                if (
                    not isinstance(answer, str)
                    or not answer.strip()
                ):
                    raise LLMResponseError(
                        "Ollama returned an empty response."
                    )

                try:
                    validated = (
                        response_schema.model_validate_json(
                            answer
                        )
                    )

                except ValidationError as exc:
                    raise LLMResponseError(
                        "Agent output failed schema validation."
                    ) from exc

                duration = (
                    time.perf_counter() - start_time
                )

                logger.info(
                    "Agent generation completed | "
                    "agent=%s | request_id=%s | "
                    "model=%s | attempt=%d | "
                    "prompt_tokens=%s | "
                    "generation_tokens=%s | "
                    "duration_seconds=%.3f",
                    agent_name,
                    request_id or "not_available",
                    self.model,
                    attempt,
                    result.get("prompt_eval_count", 0),
                    result.get("eval_count", 0),
                    duration,
                )

                remaining_budget()

                return validated

            except TimeoutError:
                raise

            except LLMConnectionError:
                logger.error(
                    "Agent connection failure | "
                    "agent=%s | request_id=%s",
                    agent_name,
                    request_id or "not_available",
                )

                raise

            except LLMResponseError as exc:
                remaining_budget()

                logger.warning(
                    "Agent response validation failed | "
                    "agent=%s | request_id=%s | "
                    "attempt=%d | error=%s",
                    agent_name,
                    request_id or "not_available",
                    attempt,
                    str(exc),
                )

                if attempt == total_attempts:
                    raise

        raise LLMResponseError(
            "Agent generation attempts exhausted."
        )
