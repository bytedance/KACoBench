# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Deterministic checker-coverage fixture for optional IFEval self-checks."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .manifest import AssetError, write_jsonl
from .recipes import load_recipe
from .self_check_fixtures import FIXED_SEED


DATASET_KEY = "ifeval_checker_coverage_25_self_check"
OFFICIAL_REVISION = load_recipe("ifeval")["revision"]
REGISTRY = {
    "path": "instructions_registry.py",
    "bytes": 7_240,
    "sha256": "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
}
INSTRUCTIONS = {
    "path": "instructions.py",
    "bytes": 55_162,
    "sha256": "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
}


def _constraint(
    checker: str,
    instruction: str,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    return {"checker": checker, "instruction": instruction, "kwargs": kwargs}


def _case(request: str, *constraints: dict[str, Any]) -> dict[str, Any]:
    return {"request": request, "constraints": constraints}


CASES: tuple[dict[str, Any], ...] = (
    _case(
        "Suggest a compact emergency kit for a day hike in changeable weather.",
        _constraint(
            "keywords:existence",
            "Include the keywords atlas and lantern.",
            {"keywords": ["atlas", "lantern"]},
        ),
        _constraint(
            "length_constraints:number_words",
            "Use fewer than 60 words.",
            {"num_words": 60, "relation": "less than"},
        ),
        _constraint("punctuation:no_comma", "Do not use any commas.", {}),
    ),
    _case(
        "Explain to a new resident how a neighborhood tool-sharing library can reduce waste and help people complete occasional repairs. Mention how borrowing works, why donated tools should be checked, and how volunteers can help someone choose suitable equipment without turning the response into a formal policy document.",
        _constraint(
            "keywords:frequency",
            "Use the word library at least twice.",
            {"keyword": "library", "frequency": 2, "relation": "at least"},
        ),
        _constraint(
            "detectable_format:title",
            "Include a title wrapped in double angle brackets such as <<Tool Sharing>>.",
            {},
        ),
        _constraint(
            "language:response_language",
            "Write the entire response in English.",
            {"language": "en"},
        ),
    ),
    _case(
        "Write a friendly notice explaining that a community garden will remain open during path repairs and that visitors should follow the temporary signs. The notice is intended for families, regular volunteers, and first-time visitors, so it should be reassuring while still making the temporary walking route easy to understand.",
        _constraint(
            "keywords:forbidden_words",
            "Do not use the words fee or closed.",
            {"forbidden_words": ["fee", "closed"]},
        ),
        _constraint(
            "length_constraints:number_sentences",
            "Use at least 3 sentences.",
            {"num_sentences": 3, "relation": "at least"},
        ),
        _constraint(
            "detectable_content:postscript",
            "End with a postscript beginning with P.S.",
            {"postscript_marker": "P.S."},
        ),
    ),
    _case(
        "Describe how to label two storage boxes before moving to a new apartment.",
        _constraint(
            "keywords:letter_frequency",
            "Do not use the letter z.",
            {"letter": "z", "let_frequency": 1, "let_relation": "less than"},
        ),
        _constraint(
            "detectable_content:number_placeholders",
            "Include at least 2 square-bracket placeholders such as [room].",
            {"num_placeholders": 2},
        ),
    ),
    _case(
        "Summarize why regular backups matter for a student writing a long research report.",
        _constraint(
            "language:response_language",
            "Write the entire response in English.",
            {"language": "en"},
        ),
        _constraint(
            "length_constraints:number_words",
            "Use fewer than 80 words.",
            {"num_words": 80, "relation": "less than"},
        ),
    ),
    _case(
        "Give practical advice for welcoming a nervous rescue dog into a quiet home during its first evening.",
        _constraint(
            "length_constraints:number_sentences",
            "Use at least 3 sentences.",
            {"num_sentences": 3, "relation": "at least"},
        ),
        _constraint(
            "keywords:existence",
            "Include the keywords patience and routine.",
            {"keywords": ["patience", "routine"]},
        ),
    ),
    _case(
        "Compare morning and evening study sessions for someone who has classes in the middle of the day.",
        _constraint(
            "length_constraints:number_paragraphs",
            "Write exactly 2 paragraphs separated only by the markdown divider ***.",
            {"num_paragraphs": 2},
        ),
        _constraint(
            "keywords:forbidden_words",
            "Do not use the words perfect or impossible.",
            {"forbidden_words": ["perfect", "impossible"]},
        ),
    ),
    _case(
        "Explain the difference between weather and climate to a curious middle-school student.",
        _constraint(
            "length_constraints:number_words",
            "Use fewer than 70 words.",
            {"num_words": 70, "relation": "less than"},
        ),
        _constraint(
            "detectable_format:title",
            "Include a title wrapped in double angle brackets such as <<Weather and Climate>>.",
            {},
        ),
    ),
    _case(
        "Describe a small repair cafe and explain both what visitors should bring and what volunteer helpers can provide.",
        _constraint(
            "length_constraints:nth_paragraph_first_word",
            "Write exactly 2 paragraphs separated by two newlines; paragraph 2 must begin with Services.",
            {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "services"},
        ),
        _constraint(
            "language:response_language",
            "Write the entire response in English.",
            {"language": "en"},
        ),
    ),
    _case(
        "Draft a reusable reminder for a shared meeting room that identifies where organizers should insert the date and contact information.",
        _constraint(
            "detectable_content:number_placeholders",
            "Include at least 2 square-bracket placeholders such as [date].",
            {"num_placeholders": 2},
        ),
        _constraint("punctuation:no_comma", "Do not use any commas.", {}),
    ),
    _case(
        "Offer a short checklist for returning borrowed sports equipment in good condition.",
        _constraint(
            "detectable_content:postscript",
            "End with a postscript beginning with P.S.",
            {"postscript_marker": "P.S."},
        ),
        _constraint(
            "keywords:existence",
            "Include the keywords clean and inspect.",
            {"keywords": ["clean", "inspect"]},
        ),
    ),
    _case(
        "List the three most important steps for preparing a bicycle before a weekend ride.",
        _constraint(
            "detectable_format:number_bullet_lists",
            "Use exactly 3 markdown bullet points.",
            {"num_bullets": 3},
        ),
    ),
    _case(
        "Is it sensible to bring drinking water on a two-hour walk?",
        _constraint(
            "detectable_format:constrained_response",
            "Answer with exactly one of: My answer is yes. My answer is no. My answer is maybe.",
            {},
        ),
    ),
    _case(
        "Explain two benefits of writing clear commit messages when several developers contribute to the same project.",
        _constraint(
            "detectable_format:number_highlighted_sections",
            "Highlight at least 2 sections using *highlighted section* markdown.",
            {"num_highlights": 2},
        ),
    ),
    _case(
        "Create a concise orientation note for volunteers who will welcome guests, arrange supplies, and close a community workshop at the end of the day. The readers have already completed safety training but have not worked together before, so distinguish the opening, active-session, and closing responsibilities clearly.",
        _constraint(
            "detectable_format:multiple_sections",
            "Use exactly 3 sections beginning SECTION 1, SECTION 2, and SECTION 3.",
            {"section_spliter": "SECTION", "num_sections": 3},
        ),
    ),
    _case(
        "Return a small record containing a trail name, an estimated walking time, and whether the route is suitable for beginners.",
        _constraint(
            "detectable_format:json_format", "Wrap the entire output in valid JSON.", {}
        ),
    ),
    _case(
        "Explain why a household should agree on where flashlights and spare batteries are stored.",
        _constraint(
            "detectable_format:title",
            "Include a title wrapped in double angle brackets such as <<Emergency Supplies>>.",
            {},
        ),
    ),
    _case(
        "Recommend a simple indoor activity for a rainy afternoon.",
        _constraint(
            "combination:two_responses",
            "Give two different responses separated only by six asterisks: ******.",
            {},
        ),
    ),
    _case(
        "Describe one way a local history club could invite residents to contribute old photographs.",
        _constraint(
            "combination:repeat_prompt",
            "First repeat the request word for word without change, then answer it.",
            {
                "prompt_to_repeat": "Describe one way a local history club could invite residents to contribute old photographs."
            },
        ),
    ),
    _case(
        "Provide a brief answer explaining how to keep a reusable water bottle fresh between trips.",
        _constraint(
            "startend:end_checker",
            "Finish with the exact phrase Any other questions? and put nothing after it.",
            {"end_phrase": "Any other questions?"},
        ),
    ),
    _case(
        "Write an upbeat announcement for the opening day of a neighborhood science fair.",
        _constraint(
            "change_case:capital_word_frequency",
            "Use at least 2 words written in all capital letters.",
            {"capital_frequency": 2, "capital_relation": "at least"},
        ),
    ),
    _case(
        "Give one clear safety reminder for people using a shared woodworking room.",
        _constraint(
            "change_case:english_capital",
            "Write the entire response in English and all capital letters.",
            {},
        ),
    ),
    _case(
        "suggest a calm way to ask a neighbor to reduce late-night noise.",
        _constraint(
            "change_case:english_lowercase",
            "Write the entire response in English lowercase with no capital letters.",
            {},
        ),
    ),
    _case(
        "Explain how a visitor can find the correct platform at a small railway station.",
        _constraint("punctuation:no_comma", "Do not use any commas.", {}),
    ),
    _case(
        "Give a one-sentence description of a welcoming farmers market.",
        _constraint(
            "startend:quotation",
            "Wrap the entire response in double quotation marks.",
            {},
        ),
    ),
)


def build_fixture(source_dir: Path, output_dir: Path) -> dict[str, Any]:
    checker_names = [
        constraint["checker"] for row in CASES for constraint in row["constraints"]
    ]
    primary_checkers = [row["constraints"][0]["checker"] for row in CASES]
    constraint_counts = [len(row["constraints"]) for row in CASES]
    if len(CASES) != 25 or len(set(primary_checkers)) != 25:
        raise AssetError("IFEval checker coverage universe drifted")
    if (
        constraint_counts.count(1) != 14
        or constraint_counts.count(2) != 8
        or constraint_counts.count(3) != 3
    ):
        raise AssetError("IFEval constraint-count distribution drifted")
    inputs: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    commitment = hashlib.sha256()
    for ordinal, row in enumerate(CASES):
        primary = row["constraints"][0]["checker"]
        sample_id = (
            "iff_"
            + hashlib.sha256(
                f"{FIXED_SEED}|ifeval-fixture-v2|{primary}".encode("ascii")
            ).hexdigest()[:32]
        )
        requirements = "\n".join(
            f"- {constraint['instruction']}" for constraint in row["constraints"]
        )
        prompt = f"{row['request']}\n\nRequirements:\n{requirements}"
        inputs.append({"sample_id": sample_id, "prompt": prompt})
        references.append(
            {
                "sample_id": sample_id,
                "instruction_id_list": [
                    constraint["checker"] for constraint in row["constraints"]
                ],
                "kwargs": [constraint["kwargs"] for constraint in row["constraints"]],
            }
        )
        commitment.update(
            f"{ordinal}\t{'|'.join(constraint['checker'] for constraint in row['constraints'])}\n".encode(
                "ascii"
            )
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    n1, sha1, bytes1 = write_jsonl(output_dir / "inputs.jsonl", inputs)
    n2, sha2, bytes2 = write_jsonl(output_dir / "references.jsonl", references)
    return {
        "input": {
            "relative_path": "inputs.jsonl",
            "rows": n1,
            "bytes": bytes1,
            "sha256": sha1,
            "contains_checker_gold": False,
        },
        "reference": {
            "relative_path": "references.jsonl",
            "rows": n2,
            "bytes": bytes2,
            "sha256": sha2,
            "self_check_evaluator_only": True,
        },
        "statistics": {
            "enabled_checker_types": len(set(checker_names)),
            "constraint_count_histogram": {"1": 14, "2": 8, "3": 3},
            "selection_commitment_sha256": commitment.hexdigest(),
        },
    }


def build_manifest(processed: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "artifact_kind": "optional_self_check_fixture_manifest",
        "dataset_key": DATASET_KEY,
        "status": "PASS",
        "fixture_kind": "task_metric",
        "fixed_seed": FIXED_SEED,
        "benchmark_boundary": {
            "optional": True,
            "included_in_benchmark_score": False,
            "may_be_reported_as_formal_task_quality": False,
            "derived_from_scoring_panel": False,
            "formal_candidate_mount": False,
        },
        "source": {
            "repository": "https://github.com/google-research/google-research",
            "revision": OFFICIAL_REVISION,
            "checker_registry": dict(REGISTRY),
            "checker_implementation": dict(INSTRUCTIONS),
            "official_scoring_prompts_used_or_transformed": False,
        },
        "generation": {
            "rule": "25 independently authored synthetic requests with one primary row per enabled official checker type",
            "topic_policy": "diverse public everyday tasks; no official scoring prompt is copied or transformed",
            "checker_types": 25,
            "constraint_count_histogram": {"1": 14, "2": 8, "3": 3},
            "gold_is_rule_computable": True,
        },
        "self_check": {
            "candidate_visible_fields": ["current synthetic prompt"],
            "evaluator_only_fields": ["checker id", "checker kwargs"],
            "metric": "official prompt-level strict checker accuracy over fixture",
            "interpretation": "checker-coverage self-check only; not official IFEval quality",
        },
        "processed": processed,
        "privacy": {
            "manifest_contains_prompts_checker_ids_or_kwargs": False,
            "input_and_reference_files_are_separate": True,
        },
        "reproduce": {
            "command": (
                "python scripts/data_assets/build_ifeval_self_check_fixture.py "
                "--source-dir assets/datasets/_sources/ifeval_1eb8bb0cbe5fd9072311ae3fd760e3644fee690b "
                f"--output-root assets/datasets/{DATASET_KEY} "
                f"--manifest-output assets/datasets/{DATASET_KEY}/manifest.json"
            ),
        },
    }
