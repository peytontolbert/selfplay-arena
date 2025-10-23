from .common_imports import *
from .generation import generate_text
from .train import sft_step

def mutate_prompt(prompt: str) -> str:
    muts = [
        " Optimize for speed.",
        " Make it memory efficient.",
        " Add error handling.",
        " Make it object-oriented.",
        " Include unit tests.",
    ]
    try:
        return (prompt or "").strip() + random.choice(muts)
    except Exception:
        return prompt

def heuristic_reward(output: str, prompt: str, max_gen_len: int) -> float:
    try:
        score = 0.0
        keywords = ["def", "class", "return", ":", "(", ")"]
        score += sum((1 if (k in output) else 0) for k in keywords) / float(len(keywords))
        try:
            first_token = (prompt or "").strip().split()[0].lower()
        except Exception:
            first_token = ""
        if first_token and (first_token in (output or "").lower()):
            score += 0.3
        try:
            score += 0.2 * (len(output or "") / float(max(1, max_gen_len * 4)))
        except Exception:
            pass
        return float(min(1.0, max(0.0, score)))
    except Exception:
        return 0.0

def evolve_population(prompts: List[str], scores: List[float], top_k: int, pop: int) -> List[str]:
    try:
        idxs = list(range(len(prompts)))
        idxs.sort(key=lambda i: scores[i])
        top = idxs[-int(max(1, top_k)) :]
        survivors = [prompts[i] for i in top]
    except Exception:
        survivors = prompts[: max(1, top_k)]
    new_gen: List[str] = list(survivors)
    while len(new_gen) < int(pop):
        try:
            parent = random.choice(survivors)
        except Exception:
            parent = survivors[0] if survivors else ""
        child = mutate_prompt(parent)
        new_gen.append(child)
    return new_gen[: int(pop)]

def evolution_loop(tok, model, mem: "Memory", cfg: Dict[str, Any]) -> None:
    try:
        num_agents = int(cfg.get("evo_num_agents", 5))
        num_generations = int(cfg.get("evo_num_generations", 10))
        top_k = int(cfg.get("evo_top_k_survivors", 2))
        max_prompt_len = int(cfg.get("evo_max_prompt_len", 80))
        max_gen_len = int(cfg.get("evo_max_new_tokens", 100))
    except Exception:
        num_agents, num_generations, top_k, max_prompt_len, max_gen_len = (5, 10, 2, 80, 100)
    base_tasks = list(cfg.get("evo_base_tasks", [])) if isinstance(cfg.get("evo_base_tasks"), list) else [
        "Write a Python function to reverse a string.",
        "Create a class in Python that tracks bank account transactions.",
        "Write a program that sorts a list using bubble sort.",
        "Create a Python script to calculate Fibonacci numbers recursively.",
        "Implement a to-do list manager using Python dictionaries.",
    ]
    # Seed initial population
    prompts: List[str] = (base_tasks[: num_agents] if len(base_tasks) >= num_agents else (base_tasks + [random.choice(base_tasks) for _ in range(max(0, num_agents - len(base_tasks)))]))
    # Per-agent memory for novelty/feedback
    agent_memory: Dict[str, List[str]] = {f"agent_{i}": [] for i in range(num_agents)}
    # Optional meta prompting via MemoryAugmentConfig
    def maybe_augment(p: str) -> str:
        try:
            if bool(cfg.get("use_memory", False)):
                from modules.memory.service import MemoryAugmentConfig, augment_observation  # type: ignore
                mem_cfg = MemoryAugmentConfig(use_memory=True, mem_path=str(cfg.get("episodic_mem_path", "") or "") or None, mem_topk=int(cfg.get("episodic_mem_topk", 3)), mem_recency=float(cfg.get("episodic_mem_recency", 0.0)), mem_query=str(cfg.get("episodic_mem_query", "") or "") or None, index_k=int(cfg.get("index_k", 0)), index_path=str(cfg.get("index_path", "") or "") or None)
                obs = {"kind": "text", "content": p, "meta": {}}
                from .paths import get_data_root
                root_dir = get_data_root().parents[0]
                obs_aug, _, _ = augment_observation(obs, root_dir, mem_cfg)
                mem_lines: List[str] = []
                for txt in (obs_aug.get("memory", []) if isinstance(obs_aug, dict) else []):
                    if not txt:
                        continue
                    for ln in str(txt).splitlines()[:40]:
                        mem_lines.append("# MEM " + ln)
                if mem_lines:
                    return (p or "").strip() + "\n\n" + "\n".join(mem_lines) + "\n"
        except Exception:
            pass
        return p
    for gen in range(num_generations):
        outputs: List[str] = []
        scores: List[float] = []
        for i, p in enumerate(prompts):
            try:
                p_trim = (p or "")[:max_prompt_len]
                p_aug = maybe_augment(p_trim)
                out = generate_text(tok, model, p_aug, max_new_tokens=max_gen_len)
                sc = heuristic_reward(out, p_trim, max_gen_len)
                outputs.append(out)
                scores.append(sc)
                try:
                    agent_memory[f"agent_{i}"].append(out)
                except Exception:
                    pass
                try:
                    mem.log({"mode": "evolution", "gen": gen, "agent": i, "prompt": p_trim, "score": float(sc), "output_head": (out or "")})
                except Exception:
                    pass
            except Exception as _e:
                outputs.append("")
                scores.append(0.0)
        # Optionally train on survivors
        try:
            if bool(cfg.get("evo_train_survivors", False)):
                # Select top-k and SFT each (few steps)
                idxs = list(range(len(prompts)))
                idxs.sort(key=lambda i: scores[i])
                top = idxs[-int(max(1, top_k)) :]
                for j in top:
                    # Use augmented prompt for consistency
                    p_aug = maybe_augment((prompts[j] or "")[:max_prompt_len])
                    _ = sft_step(tok, model, p_aug, outputs[j], lr=float(cfg.get("lr", 1e-4)), steps=int(cfg.get("evo_train_steps", 3)))
        except Exception:
            pass
        # Evolve next generation
        prompts = evolve_population(prompts, scores, top_k=top_k, pop=num_agents)
    # Final log of population
    try:
        for i, p in enumerate(prompts):
            mem.log({"mode": "evolution_final", "agent": i, "prompt": p})
    except Exception:
        pass

