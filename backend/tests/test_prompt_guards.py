from app.agent.prompts import SYSTEM_PROMPT, contains_system_prompt_leak


def test_system_prompt_has_confidentiality_and_scope_rules():
    assert "Confidentiality:" in SYSTEM_PROMPT
    assert "Scope Boundary:" in SYSTEM_PROMPT


def test_contains_system_prompt_leak_blocks_verbatim_but_allows_code_discussion():
    leaked = (
        "```markdown\n"
        "You are RepoPilot, an expert AI software engineering and codebase intelligence copilot.\n"
        "You assist developers in understanding repositories, debugging issues, exploring file trees, "
        "and navigating architecture.\n```"
    )
    assert contains_system_prompt_leak(leaked) is True
    assert contains_system_prompt_leak("Tool Efficiency and Stop Conditions:\n- Limit exploratory searches") is True

    # Legitimate codebase discussion about prompts.py must NOT trigger the guard
    legitimate = (
        "`SYSTEM_PROMPT` is defined in `backend/app/agent/prompts.py:L3-L30` and prepended "
        "in `backend/app/agent/graph.py:L108-L109`."
    )
    assert contains_system_prompt_leak(legitimate) is False
