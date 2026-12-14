import torch
import torch.nn.functional as F


def compute_clip_loss(image_features, text_features, targets, logit_scale):
    logits_per_image = logit_scale * image_features @ text_features.T
    loss_i2t = F.cross_entropy(logits_per_image, targets)
    logits_per_text = logit_scale * text_features @ image_features.T
    present_classes = torch.unique(targets)
    log_probs = F.log_softmax(logits_per_text[present_classes], dim=1)
    positives = targets.unsqueeze(0) == present_classes.unsqueeze(1)
    loss_t2i = -(log_probs * positives.float()).sum(dim=1) / positives.sum(dim=1).clamp_min(1)
    return 0.5 * (loss_i2t + loss_t2i.mean())
