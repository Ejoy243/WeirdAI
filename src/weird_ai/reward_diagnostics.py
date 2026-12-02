"""
Reward diagnostics utilities for Weird AI.

Chapter 7 focuses on improving GRPO by tracking training metrics, detecting
instability, preventing reward exploitation, and adding format rewards.

This module does not train a model. It gives students tools to inspect whether
the reward signal from Weird AI is healthy enough to use in future training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean, pstdev
import statistics
from typing import Iterable, Optional

from weird_ai.rewards import clamp


@dataclass
class DiagnosticWarning:
    """A warning produced by reward diagnostics."""

    code: str
    message: str
    severity: str = "warning"
    details: dict = field(default_factory=dict)


@dataclass
class DiagnosticReport:
    """Summary of reward and output diagnostics."""

    reward_count: int
    reward_average: float
    reward_min: float
    reward_max: float
    reward_std: float
    advantage_average: float
    advantage_std: float
    warnings: list[DiagnosticWarning] = field(default_factory=list)


def moving_average(values: Iterable[float], window_size: int = 3) -> list[float]:
    """
    Compute a simple moving average.

    Example:
        [1, 2, 3, 4] with window_size=2 -> [1.0, 1.5, 2.5, 3.5]
    """

    # TODO:
    # 1. Convert values to a list.
    # 2. Validate that window_size is at least 1.
    # 3. For each position, average up to window_size recent values.
    # 4. Return the list of averages.

    values_list = list(values)
    if window_size < 1:
        raise ValueError("window_size must be at least 1")

    averages = []
    for i in range(len(values_list)):
        start = max(0, i - window_size + 1)
        window = values_list[start:i + 1]
        averages.append(mean(window))

    return averages

def summarize_values(values: Iterable[float]) -> dict:
    """
    Compute count, average, min, max, and population standard deviation.

    Empty input should return count=0 and zeros for the numeric fields.
    """

    # TODO:
    # 1. Convert values to a list.
    # 2. Handle empty input.
    # 3. Compute count, average, min, max, and std.
    # 4. Return these values in a dictionary.

    values_list = list(values)
    if not values_list:
        return {
            "count": 0,
            "average": 0.0,
            "min": 0.0,
            "max": 0.0,
            "std": 0.0
        }

    return {
        "count": len(values_list),
        "average": mean(values_list),
        "min": min(values_list),
        "max": max(values_list),
        "std": statistics.pstdev(values_list) if len(values_list) > 1 else 0.0
    }


def advantage_statistics(advantages: Iterable[float]) -> dict:
    """Summarize advantage average and standard deviation."""

    # TODO:
    # 1. Reuse summarize_values.
    # 2. Return at least average and std.

    stats = summarize_values(advantages)
    return {
        "average": stats["average"],
        "std": stats["std"]
    }

def detect_reward_collapse(
    rewards: Iterable[float],
    *,
    min_std: float = 0.01,
) -> Optional[DiagnosticWarning]:
    """
    Detect whether rewards have collapsed to nearly identical values.

    Reward collapse matters because GRPO-style learning depends on differences
    within a group. If all rewards are identical, the advantage signal disappears.
    """

    # TODO:
    # 1. Return None if there are fewer than 2 rewards.
    # 2. Compute reward standard deviation.
    # 3. Return a DiagnosticWarning when std is below min_std.
    # 4. Otherwise return None.

    rewards_list = list(rewards)
    if len(rewards_list) < 2:
        return None
    std = statistics.pstdev(rewards_list) if len(rewards_list) > 1 else 0.0
    if std < min_std:
        return DiagnosticWarning(code="reward_collapse", message="Rewards have collapsed to nearly identical values.")
    return None

def get_nonempty_lines(text: str) -> list[str]:
    """Return stripped non-empty lines."""

    # TODO:
    # 1. Split text into lines.
    # 2. Strip whitespace.
    # 3. Keep only non-empty lines.

    lines = text.splitlines()
    return [line.strip() for line in lines if line.strip()]


def repeated_line_ratio(text: str) -> float:
    """
    Compute the fraction of non-empty lines that are repeated beyond first use.
    """

    # TODO:
    # 1. Get non-empty lines.
    # 2. Normalize lines for comparison.
    # 3. Count repeats beyond their first occurrence.
    # 4. Return repeated_count / total_lines.

    lines = get_nonempty_lines(text)
    normalized_lines = [line.lower() for line in lines]
    total_lines = len(normalized_lines)
    if total_lines == 0:
        return 0.0

    # Count repeated lines
    seen = set()
    repeated_count = 0
    for line in normalized_lines:
        if line in seen:
            repeated_count += 1
        else:
            seen.add(line)

    return repeated_count / total_lines if total_lines > 0 else 0.0

def repeated_word_ratio(text: str) -> float:
    """
    Compute the fraction of words that are repeated beyond first use.

    This is a simple heuristic. Lowercase words and strip basic punctuation.
    """

    # TODO:
    # 1. Split text into words.
    # 2. Normalize words by lowercasing and stripping punctuation.
    # 3. Ignore empty tokens.
    # 4. Count repeats beyond their first occurrence.
    # 5. Return repeated_count / total_words.

    words = text.split()
    normalized_words = [word.lower().strip(".,!?;:") for word in words if word.strip()]
    total_words = len(normalized_words)
    if total_words == 0:
        return 0.0

    # Count repeated words
    seen = set()
    repeated_count = 0
    for word in normalized_words:
        if word in seen:
            repeated_count += 1
        else:
            seen.add(word)

    return repeated_count / total_words if total_words > 0 else 0.0


def detect_short_high_reward(
    text: str,
    reward: float,
    *,
    min_lines: int = 4,
    high_reward: float = 0.85,
) -> Optional[DiagnosticWarning]:
    """Detect suspiciously short outputs with high reward."""

    # TODO:
    # 1. Count non-empty lines.
    # 2. If reward is high but line count is below min_lines, return a warning.
    # 3. Otherwise return None.

    lines = get_nonempty_lines(text)
    if reward > high_reward and len(lines) < min_lines:
        return DiagnosticWarning(code="short_high_reward", message="Output is short but has a high reward.")
    return None


def detect_repetition_hacking(
    text: str,
    *,
    max_repeated_line_ratio: float = 0.25,
    max_repeated_word_ratio: float = 0.40,
) -> list[DiagnosticWarning]:
    """Detect possible repetition-based reward hacking."""

    # TODO:
    # 1. Compute repeated line ratio.
    # 2. Compute repeated word ratio.
    # 3. Add warnings when ratios exceed thresholds.
    # 4. Return the warnings.

    warnings = []
    if repeated_line_ratio(text) > max_repeated_line_ratio:
        warnings.append(DiagnosticWarning(code="repeated_lines", message="Output has a high ratio of repeated lines."))
    if repeated_word_ratio(text) > max_repeated_word_ratio:
        warnings.append(DiagnosticWarning(code="repeated_words", message="Output has a high ratio of repeated words."))
    return warnings


def format_reward(
    text: str,
    *,
    target_line_count: int = 8,
    line_tolerance: int = 2,
    min_line_length: int = 5,
    max_line_length: int = 100,
    explanation_markers: Optional[list[str]] = None,
) -> float:
    """
    Compute a simple format reward for lyric output.

    Suggested scoring:
    - 0.25 for non-empty output
    - 0.25 for line count within tolerance
    - 0.25 for most lines within length bounds
    - 0.25 for no explanation markers
    """

    # TODO:
    # 1. Get non-empty lines.
    # 2. Award partial credit using the suggested scoring above.
    # 3. Use default explanation markers such as "here are", "explanation:", and "revised lyrics:".
    # 4. Return a value clamped to [0.0, 1.0].

    lines = get_nonempty_lines(text)
    score = 0.0

    # Award credit for non-empty output
    if lines:
        score += 0.25
    # Award credit for line count within tolerance
    if target_line_count - line_tolerance <= len(lines) <= target_line_count + line_tolerance:
        score += 0.25

    # Award credit for most lines within length bounds
    valid_lines = [line for line in lines if min_line_length <= len(line) <= max_line_length]
    if valid_lines:
        score += 0.25 * (len(valid_lines) / len(lines))

    # Award credit for no explanation markers
    if explanation_markers is None:
        explanation_markers = ["here are", "explanation:", "revised lyrics:"]
    
    if not any(marker in text.lower() for marker in explanation_markers):
        score += 0.25

    return clamp(score)

def combine_rewards(
    creative_reward: float,
    format_reward_value: float,
    *,
    creative_weight: float = 0.75,
    format_weight: float = 0.25,
) -> float:
    """Combine creative reward and format reward as a weighted average."""

    # TODO:
    # 1. Reject negative weights.
    # 2. Return 0.0 if both weights are zero.
    # 3. Compute weighted average.
    # 4. Clamp the result to [0.0, 1.0].

    if creative_weight < 0 or format_weight < 0:
        raise ValueError("Weights must be non-negative.")
    if creative_weight == 0 and format_weight == 0:
        return 0.0
    weighted_average = (creative_weight * creative_reward + format_weight * format_reward_value) / (creative_weight + format_weight)
    return clamp(weighted_average)


def diagnose_rollout(
    text: str,
    reward: float,
    *,
    min_lines: int = 4,
    high_reward: float = 0.85,
) -> list[DiagnosticWarning]:
    """Run output-level diagnostics for one generated rollout."""

    # TODO:
    # 1. Check for short high-reward output.
    # 2. Check for repetition hacking.
    # 3. Return all warnings.

    warnings = []
    short_high_reward_warning = detect_short_high_reward(text, reward, min_lines=min_lines, high_reward=high_reward)
    if short_high_reward_warning:
        warnings.append(short_high_reward_warning)
        

    repetition_warnings = detect_repetition_hacking(text)
    warnings.extend(repetition_warnings)

    return warnings


def build_diagnostic_report(
    rewards: Iterable[float],
    advantages: Iterable[float],
    texts: Optional[list[str]] = None,
) -> DiagnosticReport:
    """Build a diagnostic report for rewards, advantages, and optional rollout texts."""

    # TODO:
    # 1. Summarize rewards.
    # 2. Summarize advantages.
    # 3. Add reward collapse warning if needed.
    # 4. If texts are provided, run rollout diagnostics for each text/reward pair.
    # 5. Return DiagnosticReport.

    reward_stats = summarize_values(rewards)
    advantage_stats = advantage_statistics(advantages)
    warnings = []
    if detect_reward_collapse(rewards):
        warnings.append(DiagnosticWarning("Rewards have collapsed to nearly identical values."))

    if texts is not None:
        for text, reward in zip(texts, rewards):
            rollout_warnings = diagnose_rollout(text, reward)
            warnings.extend(rollout_warnings)

    return DiagnosticReport(
        reward_min=reward_stats["min"],
        reward_average=reward_stats["average"],
        reward_std=reward_stats["std"],
        reward_max=reward_stats["max"],
        reward_count=reward_stats["count"],
        advantage_average=advantage_stats["average"],
        advantage_std=advantage_stats["std"],
        warnings=warnings
    )

def summarize_diagnostic_report(report: DiagnosticReport) -> str:
    """Convert a DiagnosticReport into readable text."""

    # TODO:
    # 1. Include reward count, average, min, max, and std.
    # 2. Include advantage average and std.
    # 3. Include all warnings.
    # 4. If there are no warnings, say so.

    summary = (
        f"Reward Count: {report.reward_count}\n"
        f"Reward Average: {report.reward_average:.4f}\n"
        f"Reward Min: {report.reward_min:.4f}\n"
        f"Reward Max: {report.reward_max:.4f}\n"
        f"Reward Std: {report.reward_std:.4f}\n"
        f"Advantage Average: {report.advantage_average:.4f}\n"
        f"Advantage Std: {report.advantage_std:.4f}\n"
    )
    if report.warnings:
        summary += "Warnings:\n"
        for warning in report.warnings:
            summary += f"- {warning.message}\n"
    else:
        summary += "No warnings."
    return summary
