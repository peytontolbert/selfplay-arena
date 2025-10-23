from .common_imports import *


class EarlyExitHead(torch.nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.classifier = torch.nn.Linear(hidden_size, 1)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        # hidden_state: [B, H]
        return torch.sigmoid(self.classifier(hidden_state))


def generate_with_early_exit(
    tok,
    model,
    prompt: str,
    head: EarlyExitHead,
    *,
    layer_index: int = -1,
    threshold: float = 0.9,
    max_new_tokens: int = 128,
    temperature: float = 0.2,
    top_p: float = 0.9,
) -> str:
    device = next(model.parameters()).device
    enc = tok(prompt, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attn = enc.get("attention_mask", torch.ones_like(input_ids)).to(device)
    out_ids = [input_ids]
    steps = 0
    head = head.to(device).eval()
    while steps < int(max_new_tokens):
        with torch.inference_mode():
            out = model(input_ids=input_ids, attention_mask=attn, output_hidden_states=True)
            logits = out.logits[:, -1, :]
            # sample next token
            probs = torch.softmax(logits / max(1e-6, float(temperature)), dim=-1)
            if top_p is not None:
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumsum = torch.cumsum(sorted_probs, dim=-1)
                cutoff = (cumsum > float(top_p)).float().argmax(dim=-1)
                mask = torch.zeros_like(probs).scatter_(1, sorted_indices, 1.0)
                # retain tokens up to cutoff
                retain = torch.zeros_like(probs)
                for i in range(probs.size(0)):
                    k = int(cutoff[i].item())
                    retain[i, sorted_indices[i, : max(1, k + 1)]] = 1.0
                probs = probs * retain
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            next_id = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_id], dim=1)
            attn = torch.cat([attn, torch.ones_like(next_id)], dim=1)
            out_ids.append(next_id)
            steps += 1
            # early-exit check on chosen layer (pooled last token state)
            hs = out.hidden_states[layer_index][:, -1, :]
            p_halt = head(hs).squeeze(-1)
            if float(p_halt[0].item()) >= float(threshold):
                break
    gen = torch.cat(out_ids, dim=1)
    text = tok.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
    return text


