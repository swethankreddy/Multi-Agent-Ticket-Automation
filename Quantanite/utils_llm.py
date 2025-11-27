import os
from typing import Dict


try:
    from llama_cpp import Llama  # type: ignore
except Exception:  # pragma: no cover - import guard
    Llama = None

_LLAMA_INSTANCE = None


def _load_llama() -> "Llama | None":
    """Instantiate a shared Llama object if possible."""
    global _LLAMA_INSTANCE
    if _LLAMA_INSTANCE is not None:
        return _LLAMA_INSTANCE

    model_path = os.getenv("LOCAL_LLM_MODEL_PATH")
    if not model_path or not os.path.exists(model_path) or Llama is None:
        return None

    try:
        _LLAMA_INSTANCE = Llama(model_path=model_path, n_ctx=2048, logits_all=False)
    except Exception:
        _LLAMA_INSTANCE = None
    return _LLAMA_INSTANCE


def call_local_model(
    prompt: str,
    *,
    max_tokens: int = 256,
    temperature: float = 0.2,
    fallback_text: str = "",
) -> Dict[str, str]:
    """
    Attempt to call a local llama-cpp model. If it fails, return a deterministic fallback.

    Returns:
        {"text": str, "source": "local_llm" | "fallback"}
    """
    llama = _load_llama()
    if llama:
        create_fn = getattr(llama, "create_completion", None)
        if create_fn is None and hasattr(llama, "create"):
            create_fn = getattr(llama, "create")
        if create_fn is None and callable(llama):
            create_fn = llama  # older llama-cpp versions use __call__

        if create_fn:
            try:
                output = create_fn(
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stop=["</s>", "<|endoftext|>"],
                )
                choice = output["choices"][0]
                text = (
                    choice.get("text")
                    or choice.get("message", {}).get("content", "")
                ).strip()
                if text:
                    return {"text": text, "source": "local_llm"}
            except Exception:
                pass

    simulated = "(Local-LLM simulated) " + (fallback_text.strip() or "Context unavailable.")
    return {"text": simulated.strip(), "source": "fallback"}

