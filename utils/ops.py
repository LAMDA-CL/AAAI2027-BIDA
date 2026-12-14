import torch
import torch.nn.functional as F


def normalize_layers(layers, num_blocks):
    out = []
    for layer in layers:
        layer_id = int(layer)
        if layer_id < 1 or layer_id > num_blocks:
            raise ValueError(f"text_prompt_layers must be 1-based in [1, {num_blocks}], got {layer_id}")
        out.append(layer_id - 1)
    return tuple(sorted(set(out)))


class VisualEvidence:
    def __init__(self, visual, layers, num_tokens):
        self.visual = visual
        self.layers = tuple(int(i) for i in layers)
        self.num_tokens = int(num_tokens)
        self.token_dim = int(visual.ln_post.weight.shape[0])

    def _stem(self, x):
        visual = self.visual
        cast_dtype = x.dtype
        x = visual.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = visual.class_embedding.view(1, 1, -1).expand(x.shape[0], -1, -1).to(cast_dtype)
        x = torch.cat([cls, x], dim=1)
        x = x + visual.positional_embedding.to(cast_dtype)
        if getattr(visual, "patch_dropout", None) is not None:
            x = visual.patch_dropout(x)
        return visual.ln_pre(x)

    @torch.no_grad()
    def layer_tokens(self, x):
        visual = self.visual
        transformer = visual.transformer
        batch_first = getattr(transformer, "batch_first", True)
        wanted = set(self.layers)
        x = self._stem(x)
        if not batch_first:
            x = x.transpose(0, 1)
        last_idx = len(transformer.resblocks) - 1
        out = {}
        for block_idx, block in enumerate(transformer.resblocks):
            x = block(x)
            if block_idx in wanted:
                feats = x.transpose(0, 1) if not batch_first else x
                if block_idx == last_idx:
                    feats = visual.ln_post(feats)
                out[block_idx] = feats.float()
        return out

    @torch.no_grad()
    def cls_attention(self, x):
        visual = self.visual
        wanted = set(self.layers)
        x = self._stem(x)
        attn = {}
        for block_idx, block in enumerate(visual.transformer.resblocks):
            if block_idx in wanted:
                q_x = block.ln_1(x)
                _, weights = block.attn(
                    q_x, q_x, q_x, need_weights=True, average_attn_weights=True
                )
                attn[block_idx] = weights[:, 0, 1:]
            x = block(x)
        return attn

    def select(self, tokens, attention):
        cls = tokens[:, 0:1]
        top = min(self.num_tokens - 1, attention.shape[1])
        if top <= 0:
            return cls
        _, index = torch.topk(attention, k=top, largest=True, sorted=True)
        index = index.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
        patches = torch.gather(tokens[:, 1:], 1, index)
        return torch.cat([cls, patches], dim=1)

    @torch.no_grad()
    def class_means(self, loader, class_ids, device):
        visual = self.visual
        class_ids = [int(c) for c in class_ids]
        position = {cid: i for i, cid in enumerate(class_ids)}
        sums = torch.zeros(
            len(class_ids), len(self.layers), self.num_tokens, self.token_dim, device=device
        )
        counts = torch.zeros(len(class_ids), device=device)
        was_training = visual.training
        visual.eval()
        for _, inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            feats = self.layer_tokens(inputs)
            attn = self.cls_attention(inputs)
            selected = torch.stack(
                [self.select(feats[layer], attn[layer]) for layer in self.layers], dim=1
            )
            for sample_idx in range(targets.shape[0]):
                cid = int(targets[sample_idx].item())
                if cid not in position:
                    continue
                pos = position[cid]
                sums[pos] += selected[sample_idx]
                counts[pos] += 1.0
        if was_training:
            visual.train()
        if bool((counts <= 0).any()):
            missing = [class_ids[i] for i in range(len(class_ids)) if counts[i] <= 0]
            raise RuntimeError(f"No images found for classes when collecting visual evidence: {missing}")
        means = sums / counts.view(-1, 1, 1, 1)
        return means


def causal_mask(seq_len, device, dtype):
    future = torch.ones(seq_len, seq_len, device=device, dtype=torch.bool).triu(1)
    return torch.zeros(seq_len, seq_len, device=device, dtype=dtype).masked_fill(future, float("-inf"))


def eos_indices(tokens, text_eos_id=None):
    fallback = tokens.argmax(dim=-1)
    if text_eos_id is None:
        return fallback
    eos = tokens == text_eos_id
    return torch.where(eos.any(dim=-1), eos.int().argmax(dim=-1), fallback)


def prompt_slots(x, prompt, insert_idx, sequence_length):
    if prompt.dim() == 2:
        prompt = prompt.unsqueeze(0).expand(x.shape[0], -1, -1)
    positions = torch.arange(sequence_length, device=x.device).unsqueeze(0)
    offsets = positions - insert_idx.unsqueeze(1)
    slots = (offsets >= 0) & (offsets < prompt.shape[1])
    indices = offsets.clamp(0, prompt.shape[1] - 1)
    selected = prompt.gather(1, indices.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    return positions, offsets, slots.unsqueeze(-1), selected


def insert_rows(x, prompt, insert_idx):
    length = x.shape[1] + prompt.shape[-2]
    positions, offsets, slots, selected = prompt_slots(x, prompt, insert_idx, length)
    width = prompt.shape[-2]
    source = (positions - (offsets >= width) * width).clamp(max=x.shape[1] - 1)
    tokens = x.gather(1, source.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    return torch.where(slots, selected, tokens)


def replace_rows(x, prompt, insert_idx):
    _, _, slots, selected = prompt_slots(x, prompt, insert_idx, x.shape[1])
    return torch.where(slots, selected, x)


class TextPath:
    def __init__(self, clip, layers, num_tokens):
        self.clip = clip
        self.layers = tuple(int(i) for i in layers)
        self.num_tokens = int(num_tokens)

    def run(self, tokens, prompts):
        clip = self.clip
        transformer = clip.transformer
        batch_first = getattr(transformer, "batch_first", True)
        cast_dtype = transformer.get_cast_dtype()
        x = clip.token_embedding(tokens).to(cast_dtype)
        x = x + clip.positional_embedding.to(cast_dtype)
        eos_idx = eos_indices(tokens, getattr(clip, "text_eos_id", None))
        if not batch_first:
            x = x.transpose(0, 1)
        slot_of_block = {block: i for i, block in enumerate(self.layers)}
        mask = clip.attn_mask.to(device=x.device, dtype=x.dtype) if clip.attn_mask is not None else None
        inserted = False
        for block_idx, block in enumerate(transformer.resblocks):
            if block_idx in slot_of_block:
                prompt = prompts[slot_of_block[block_idx]].to(device=x.device, dtype=x.dtype)
                xb = x if batch_first else x.transpose(0, 1)
                if inserted:
                    xb = replace_rows(xb, prompt, eos_idx)
                else:
                    xb = insert_rows(xb, prompt, eos_idx)
                    mask = causal_mask(xb.shape[1], xb.device, xb.dtype)
                    inserted = True
                x = xb if batch_first else xb.transpose(0, 1)
            x = block(x, attn_mask=mask)
        if not batch_first:
            x = x.transpose(0, 1)
        return clip.ln_final(x), eos_idx

    def project(self, hidden):
        projection = getattr(self.clip, "text_projection", None)
        if projection is None:
            return hidden
        if isinstance(projection, torch.nn.Linear):
            return projection(hidden)
        return hidden @ projection

    def encode_rows(self, tokens, prompts, *, with_response=False):
        hidden, insert_idx = self.run(tokens, prompts)
        rows = torch.arange(tokens.shape[0], device=tokens.device)
        eos = insert_idx + self.num_tokens
        projected = self.project(hidden[rows, eos].float())
        features = F.normalize(projected, dim=-1)
        if with_response:
            return features, hidden[rows, insert_idx].float()
        return features
