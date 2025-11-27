from __future__ import annotations

from pathlib import Path

from pipeline import run_pipeline


def main() -> None:
    root = Path(__file__).parent
    run_outputs, _ = run_pipeline(root=root)

    for result in run_outputs:
        triage = result["triage"]
        status = result["resolution"]["status"]
        print(
            f"[{result['ticket']['id']}] category={triage['category']} "
            f"priority={triage['priority']} -> {status}"
        )


if __name__ == "__main__":
    main()

