import argparse
import json
import random

import torch

from weird_ai.evaluate import evaluate_parody
from weird_ai.model import WeirdAIModel
from weird_ai.tokenizer import SimpleCharacterTokenizer
from weird_ai.config import PROJECT_ROOT, SAMPLE_LYRICS_FILE
from weird_ai.grpo import mini_grpo_update, summarize_mini_grpo_result

CONTEXT_LENGTH = 512   # must match train_model.py (the pretrained checkpoint)
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "lesson-05-pretrained" / "checkpoint.pt"
MAX_NEW_TOKENS = 100
PROMPTS = ["[Chorus]\n", "[Verse 1]\n", "[Verse 2]\n", "[Hook]\n"]
EVAL_SAMPLES_PER_PROMPT = 8
LEARNING_RATE = 5e-5
GRPO_STEPS = 40

OUTPUT_DIR = PROJECT_ROOT / "models" / "weird-ai-final"
NUM_LAYERS = 4
NUM_ROLLOUTS = 8              # group size: rollouts compared against each other

GRPO_STATE_PATH = PROJECT_ROOT / "models" / "grpo-checkpoint" / "grpo_state.pt"
METADATA_PATH = OUTPUT_DIR / "training_metadata.json"
MEASURE_SEED = 42      # never changes, so before/after is a fair comparison
TRAIN_SEED = 123       # base seed for rollouts; shifted every run (Part 5)

parser = argparse.ArgumentParser()
parser.add_argument("--fresh", action="store_true",
                    help="ignore saved GRPO progress and start from the Lesson 5 model")
args = parser.parse_args()
print("Starting training...")

text = SAMPLE_LYRICS_FILE.read_text(encoding="utf-8")
tokenizer = SimpleCharacterTokenizer(text)

vocab_size = len(tokenizer.stoi)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = WeirdAIModel(vocab_size=vocab_size, context_length=CONTEXT_LENGTH)

def check_context_length(state_dict, source):
    saved = state_dict["pos_emb.weight"].shape[0]
    if saved != CONTEXT_LENGTH:
        raise SystemExit(
            f"{source} was trained with context_length={saved}, but CONTEXT_LENGTH={CONTEXT_LENGTH}. "
            "Retrain with scripts/train_model.py at the same CONTEXT_LENGTH, then run this with --fresh."
        )

resume = GRPO_STATE_PATH.exists() and not args.fresh

if resume:
    grpo_state = torch.load(GRPO_STATE_PATH, map_location=device, weights_only=False)
    check_context_length(grpo_state["model_state_dict"], "grpo_state")
    model.load_state_dict(grpo_state["model_state_dict"])
    print(f"Resuming from {GRPO_STATE_PATH} ({grpo_state['total_steps']} GRPO steps so far)")
else:
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    check_context_length(checkpoint["model_state_dict"], "checkpoint")
    model.load_state_dict(checkpoint["model_state_dict"])
    print("Starting fresh from the Lesson 5 pretrained model")

model.to(device)
model.eval()


def generate(prompt, temperature=1.0, top_p=None, max_new_tokens=MAX_NEW_TOKENS):
    ids = torch.tensor(tokenizer.encode(prompt), dtype=torch.long).unsqueeze(0).to(device)
    new_ids= []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(ids[:, -CONTEXT_LENGTH:])
            logits = logits[:, -1, :] / temperature
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices[sorted_indices_to_remove]
                logits[0, indices_to_remove] = float('-inf')
            probs = torch.softmax(logits, dim=-1)
            next_token_id = torch.multinomial(probs, num_samples=1)
            new_ids.append(next_token_id.item())
            if tokenizer.decode(new_ids).count("\n") >= 4:
                break
            ids = torch.cat([ids, next_token_id], dim=1)
    text = tokenizer.decode(new_ids)
    if "\n" in text and not text.endswith("\n"):
        text = text[:text.rfind("\n")]      # cut the unfinished last line
    return text.strip()

def evaluate(completion):
    return evaluate_parody(completion, target_line_count=4)

def completion_logprob(prompt, completion):
    prompt_ids = tokenizer.encode(prompt)
    completion_ids = tokenizer.encode(completion)
    all_ids = (prompt_ids + completion_ids)[-(CONTEXT_LENGTH + 1):]
    n_completion = min(len(completion_ids), len(all_ids) - 1)

    ids = torch.tensor([all_ids], device=device)
    inputs, targets = ids[:,:-1], ids[:, 1:]
    logits = model(inputs)
    logprobs = torch.log_softmax(logits, dim=-1)
    token_lp = logprobs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return token_lp[:, -n_completion:].mean()


EVAL_TEMPERATURE = 0.7

#compare before and after gpro
def measure(label):
    torch.manual_seed(MEASURE_SEED)
    scores, examples = [], {}
    for prompt in PROMPTS:
        for i in range(EVAL_SAMPLES_PER_PROMPT):
            completion = generate(prompt, temperature=EVAL_TEMPERATURE)
            score = evaluate(completion)["overall_score"]
            scores.append(score)
            examples[(prompt, i)] = (completion, score)
    avg = sum(scores) / len(scores)
    print(f"{label} - Prompt: {prompt.strip()} | Average Score: {avg:.4f}")
    for prompt, completion in examples.items():
        print(f"Prompt: {prompt[0].strip()} | Completion: {completion[0]} | Score: {completion[1]:.4f}")
    return avg

metadata = {}
if METADATA_PATH.exists() and not args.fresh:
    metadata = json.loads(METADATA_PATH.read_text())

history = metadata.setdefault("history", [])
run_number = len(history) + 1
print(f"This is GRPO run #{run_number}")

before = measure("Before GRPO")

# only set the first time, so it always means "the original Lesson 5 model"
metadata.setdefault("baseline_reward", before)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
total_steps = 0

if resume:
    optimizer.load_state_dict(grpo_state["optimizer_state_dict"])
    total_steps = grpo_state["total_steps"]
    # load_state_dict also restores the OLD learning rate, so force the current one
    for group in optimizer.param_groups:
        group["lr"] = LEARNING_RATE

train_seed = TRAIN_SEED + run_number * 1000   # new rollouts every run
random.seed(train_seed)
torch.manual_seed(train_seed)

step_rewards = []
for step in range(1, GRPO_STEPS + 1):
    prompt = random.choice(PROMPTS)
    result = mini_grpo_update(
        prompt=prompt,
        model=model,
        optimizer=optimizer,
        generation_func=generate,
        evaluation_func=evaluate,
        logprob_func=completion_logprob,
        num_rollouts=8,
        temperature=1.0,
        max_new_tokens=MAX_NEW_TOKENS,
        normalize_advantages=True,
        gradient_clip_norm=1.0,
    )
    step_rewards.append(result.reward_average)
    print(f"step {step:3d} | prompt {prompt.strip():10s} | loss {result.loss:+.4f} "
          f"| avg reward {result.reward_average:.4f}")
    if step == GRPO_STEPS:
        print("\nLast update in detail:\n" + summarize_mini_grpo_result(result))

after = measure("AFTER GRPO")
print(f"\nAverage reward: before {before:.4f} -> after {after:.4f} ({after - before:+.4f})")

improved = after >= before
if improved:
    total_steps += GRPO_STEPS

history.append({
    "run": run_number,
    "train_seed": train_seed,
    "steps": GRPO_STEPS,
    "learning_rate": LEARNING_RATE,
    "reward_before": before,
    "reward_after": after,
    "saved": improved,
})

metadata.update({
    "model_name": "Weird AI",
    "training_stage": "Mini-GRPO",
    "developer": "Your Name",
    "course": "Artificial Intelligence Engineering",
    "total_grpo_steps": total_steps,
    "current_reward": after if improved else metadata.get("current_reward", metadata["baseline_reward"]),
})

print(f"Baseline (Lesson 5): {metadata['baseline_reward']:.4f} | "
      f"this run: {before:.4f} -> {after:.4f} | improved: {improved}")


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if improved:
    # 1) resume file: model + optimizer + step count
    GRPO_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "total_steps": total_steps,
    }, GRPO_STATE_PATH)

    # 2) deployment package for the Gradio app
    torch.save(model.state_dict(), OUTPUT_DIR / "model_state.pt")
    (OUTPUT_DIR / "model_config.json").write_text(json.dumps(
        {"vocab_size": vocab_size, "num_layers": NUM_LAYERS, "context_length": CONTEXT_LENGTH},
        indent=4))
    (OUTPUT_DIR / "character_tokenizer.json").write_text(
        json.dumps({"chars": tokenizer.chars}, ensure_ascii=False), encoding="utf-8")
    print(f"Improved: saved to {GRPO_STATE_PATH} and {OUTPUT_DIR}")
else:
    print("No improvement: kept the previous model, nothing overwritten")

# always save the metadata, so failed runs show up in the history too
METADATA_PATH.write_text(json.dumps(metadata, indent=4))