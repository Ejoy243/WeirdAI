"""
Mini-GRPO utilities for Weird AI.

This advanced lesson adds the missing reinforcement learning step to the course.
It is educational, not production GRPO. It omits KL penalties, clipped ratios,
reference models, checkpointing, and distributed rollout collection.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Protocol
import torch

GenerationFunction = Callable[..., str]
EvaluationFunction = Callable[[str], dict]

class PolicyModelLike(Protocol):
    def parameters(self): ...

@dataclass
class Rollout:
    prompt: str
    text: str
    evaluation: dict
    reward: float
    advantage: float
    logprob: float
    index: int

@dataclass
class MiniGRPOResult:
    prompt: str
    rollouts: list[Rollout]
    loss: float
    reward_average: float
    advantage_average: float
    optimizer_step_completed: bool
    metadata: dict[str, Any] = field(default_factory=dict)

def extract_reward(evaluation: dict, score_key: str = "overall_score") -> float:
    """Extract a reward from an evaluation dictionary. Missing/invalid rewards become 0.0."""
    # TODO: read score_key, convert to float, return 0.0 on failure.
    score = evaluation.get(score_key, 0.0)
    try:
        return float(score)
    except (ValueError, TypeError):
        return 0.0
    
def compute_group_advantages(rewards: Iterable[float], *, normalize: bool=False, epsilon: float=1e-8) -> list[float]:
    """Compute group-relative advantages: reward - mean(rewards)."""
    # TODO: handle empty input, subtract group mean, optionally divide by population std + epsilon.
    rewards_list = list(rewards)
    if not rewards_list:
        return []
    mean_reward = sum(rewards_list) / len(rewards_list)
    advantages = [r - mean_reward for r in rewards_list]
    if normalize:
        variance = sum((a ** 2 for a in advantages)) / len(advantages)
        std_dev = (variance ** 0.5) + epsilon
        advantages = [a / std_dev for a in advantages]
    return advantages

def generate_rollouts(prompt: str, generation_func: GenerationFunction, *, num_rollouts: int=4,
                      temperature: float=1.0, top_p: Optional[float]=None, max_new_tokens: int=120,
                      **kwargs: Any) -> list[str]:
    """Generate multiple rollouts from the same prompt."""
    # TODO: validate num_rollouts >= 1, call generation_func repeatedly, forward sampling args.
    if num_rollouts < 1:
        raise ValueError("num_rollouts must be at least 1.")
    rollouts = []
    for _ in range(num_rollouts):
        generated_text = generation_func(prompt=prompt, temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens, **kwargs)
        rollouts.append(generated_text)
    return rollouts

def evaluate_rollouts(texts: list[str], evaluation_func: EvaluationFunction, *, score_key: str="overall_score") -> tuple[list[dict], list[float]]:
    """Evaluate rollout texts and extract rewards."""
    # TODO: evaluate each text and extract rewards.
    evaluations = []
    rewards = []
    for text in texts:
        evaluation = evaluation_func(text)
        evaluations.append(evaluation)
        reward = extract_reward(evaluation, score_key=score_key)
        rewards.append(reward)
    return evaluations, rewards

def sequence_logprob_from_token_logprobs(token_logprobs: torch.Tensor, *, reduction: str="mean") -> torch.Tensor:
    """Convert token log probabilities into a scalar sequence log probability."""
    # TODO: support reduction='sum' and reduction='mean'; reject others.
    if reduction not in {"mean", "sum"}:
        raise ValueError(f"Invalid reduction method: {reduction}. Use 'mean' or 'sum'.")
    if reduction == "mean":
        return token_logprobs.mean()
    else:
        return token_logprobs.sum()
    
def selected_token_logprobs(logits: torch.Tensor, target_token_ids: torch.Tensor) -> torch.Tensor:
    """Compute log probabilities of selected target tokens."""
    # TODO: validate shapes, log_softmax logits, gather selected token logprobs.
    if logits.shape[0] != target_token_ids.shape[0]:
        raise ValueError("Batch size of logits and target_token_ids must match.")
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    selected_logprobs = log_probs.gather(dim=-1, index=target_token_ids.unsqueeze(-1)).squeeze(-1)
    return selected_logprobs

def compute_policy_gradient_loss(logprobs: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    """Compute educational policy-gradient loss: -(advantages * logprobs).mean()."""
    # TODO: validate matching shapes, move advantages to logprobs dtype/device, compute loss.
    if logprobs.shape != advantages.shape:
        raise ValueError("Shapes of logprobs and advantages must match.")
    advantages = advantages.to(logprobs.dtype).to(logprobs.device)
    loss = -(advantages * logprobs).mean()
    return loss

def compute_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compute average entropy from logits."""
    # TODO: probs=softmax, log_probs=log_softmax, entropy=-(probs*log_probs).sum(dim=-1).mean().
    probs = torch.nn.functional.softmax(logits, dim=-1)
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1).mean()
    return entropy

def build_rollout_records(prompt: str, texts: list[str], evaluations: list[dict], rewards: list[float], advantages: list[float], logprobs: list[float]) -> list[Rollout]:
    """Package rollout information into Rollout dataclasses."""
    # TODO: validate list lengths, build Rollout objects indexed from 1.
    if not (len(texts) == len(evaluations) == len(rewards) == len(advantages) == len(logprobs)):
        raise ValueError("All input lists must have the same length.")
    rollouts = []
    for i, (text, evaluation, reward, advantage, logprob) in enumerate(zip(texts, evaluations, rewards, advantages, logprobs), start=1):
        rollout = Rollout(
            prompt=prompt,
            text=text,
            evaluation=evaluation,
            reward=reward,
            advantage=advantage,
            logprob=logprob,
            index=i
        )
        rollouts.append(rollout)
    return rollouts

def mini_grpo_update(*, prompt: str, model: PolicyModelLike, optimizer: torch.optim.Optimizer,
                     generation_func: GenerationFunction, evaluation_func: EvaluationFunction,
                     logprob_func: Callable[[str, str], torch.Tensor], num_rollouts: int=4,
                     score_key: str="overall_score", normalize_advantages: bool=False,
                     temperature: float=1.0, top_p: Optional[float]=None, max_new_tokens: int=120,
                     gradient_clip_norm: Optional[float]=None, **kwargs: Any) -> MiniGRPOResult:
    """Run one educational mini-GRPO update."""
    # TODO: generate, evaluate, compute advantages, compute differentiable logprobs, compute loss,
    # zero_grad/backward/optional clip/optimizer.step, return MiniGRPOResult.
    texts = generate_rollouts(prompt, generation_func, num_rollouts=num_rollouts,
                              temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens, **kwargs)
    evaluations, rewards = evaluate_rollouts(texts, evaluation_func, score_key=score_key)
    advantages = compute_group_advantages(rewards, normalize=normalize_advantages)
    logprob_tensors = [logprob_func(prompt, text) for text in texts]
    logprobs_t = torch.stack(logprob_tensors)               
    advantages_t = torch.tensor(advantages, dtype=logprobs_t.dtype, device=logprobs_t.device)
    loss = compute_policy_gradient_loss(logprobs_t, advantages_t)

    optimizer.zero_grad()
    loss.backward()                                          # compute gradients
    if gradient_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
    optimizer.step()

    logprob_floats = [lp.detach().item() for lp in logprob_tensors]  # plain floats for the records
    return MiniGRPOResult(
        prompt=prompt,
        rollouts=build_rollout_records(prompt, texts, evaluations, rewards, advantages, logprob_floats),
        loss=loss.item(),
        reward_average=sum(rewards) / len(rewards) if rewards else 0.0,
        advantage_average=sum(advantages) / len(advantages) if advantages else 0.0,
        optimizer_step_completed=True,
        metadata={}
    )

def summarize_mini_grpo_result(result: MiniGRPOResult) -> str:
    """Create a readable summary of one mini-GRPO update."""
    # TODO: include prompt, loss, avg reward/advantage, rollout details, optimizer status.
    summary_lines = [
        f"Mini-GRPO Update Summary:",
        f"Prompt: {result.prompt}",
        f"Loss: {result.loss:.4f}",
        f"Average Reward: {result.reward_average:.4f}",
        f"Average Advantage: {result.advantage_average:.4f}",
        f"Optimizer Step Completed: {result.optimizer_step_completed}",
        "Rollouts:"
    ]
    for rollout in result.rollouts:
        summary_lines.append(f"  - {rollout.text} (Reward: {rollout.reward:.4f}, Advantage: {rollout.advantage:.4f})")
    return "\n".join(summary_lines)