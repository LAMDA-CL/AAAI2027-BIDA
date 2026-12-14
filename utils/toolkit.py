import torch


def one_hot(targets, num_classes):
    result = torch.zeros(len(targets), num_classes, device=targets.device)
    return result.scatter_(1, targets.long().view(-1, 1), 1.0)
